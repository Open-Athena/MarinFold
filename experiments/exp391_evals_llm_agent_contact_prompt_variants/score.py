"""Score every session in predictions/ with MarinFold's contact metric, on two ground truths.

The metric is a line-for-line port of experiments/exp89_evals_contacts_v1_model_on_eval_set/compute_metrics.py
(metric_rows, true_matrix, resolved_pairs): truth = ConFind contact degree >= 0.001 at |i-j| >= 6, candidates = pairs
of resolved residues, ranges all (>= 6) and long (>= 24), precision at the top L, L/2 and L/5 (L = full input length)
and R (the number of true contacts in range), plus AUC. A session's ranked list is turned into a score matrix (first
pair highest, unlisted pairs 0) and ranked with a stable mergesort, as the original does.

Truths:
  native - pyconfind with native_only=True, MarinFold's own setting. Test proteins: exp245's published
           gt_universe_foldbench_monomers.jsonl; orphans: data/truth_confind_native_orphans.jsonl (same settings).
  full   - pyconfind with native_only=False, ConFind's default: all 18 substitutable amino acids and their rotamers
           at every position. data/truth_confind_full.jsonl (confind_truth.py).

Writes data/sessions.csv (one row per session), data/per_protein.csv (mean single-session score per prompt, model and
protein), data/summary.csv (per prompt, model and protein type), data/vote_curves.csv (k-session votes within one
prompt and model) and data/merge_rules.csv (eight ways to merge five sessions of one prompt).

  uv run python score.py
"""
import csv
import itertools
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

D = os.path.dirname(os.path.abspath(__file__))
NATIVE_TEST = os.path.join(D, '..', 'exp245_evals_foldbench_held_out_monomers', 'data', 'gt_universe_foldbench_monomers.jsonl')
RANGES = {'all': (6, None), 'long': (24, None)}
CUTS = (('L', lambda L, c: L), ('L/2', lambda L, c: max(1, L // 2)), ('L/5', lambda L, c: max(1, L // 5)), ('R', lambda L, c: c))
MIN_DEG, MIN_SEP = 0.001, 6
METRICS = [(r, c) for r in RANGES for c in ('L/5', 'L/2', 'L', 'R', 'AUC')]


def load_truth() -> dict:
    """{'native': {stem: record}, 'full': {stem: record}} in MarinFold's gt_universe format (0-based)."""
    def read(path):
        return {json.loads(line)['stem']: json.loads(line) for line in open(path)}
    native = read(NATIVE_TEST)
    native.update(read(os.path.join(D, 'data', 'truth_confind_native_orphans.jsonl')))
    return {'native': native, 'full': read(os.path.join(D, 'data', 'truth_confind_full.jsonl'))}


def true_matrix(L: int, contacts: list) -> np.ndarray:
    m = np.zeros((L, L), bool)
    for i, j, d in contacts:
        i, j = int(i), int(j)
        if d >= MIN_DEG and (j - i) >= MIN_SEP and i < j < L:
            m[i, j] = True
    return m


def metric_rows(score: np.ndarray, tmat: np.ndarray, resolved: np.ndarray, L: int) -> dict:
    a, b = np.triu_indices(len(resolved), k=1)
    pi, pj = resolved[a], resolved[b]
    psep = pj - pi
    cs, cg = score[pi, pj], tmat[pi, pj].astype(int)
    out = {}
    for rng, (lo, hi) in RANGES.items():
        inr = psep >= lo if hi is None else (psep >= lo) & (psep <= hi)
        s, g = cs[inr], cg[inr]
        order = np.argsort(-s, kind='mergesort')
        gs = g[order]
        for cut, fn in CUTS:
            top = min(int(fn(L, int(g.sum()))), s.size)
            out[(rng, cut)] = float(gs[:top].sum()) / top if top > 0 else float('nan')
        out[(rng, 'AUC')] = float(roc_auc_score(g, s)) if 0 < g.sum() < g.size else float('nan')
    return out


def score_pairs(pairs: list, rec: dict) -> dict:
    """A ranked list of 1-based (i, j) pairs, first = most confident, scored against one truth record."""
    L = rec['L']
    score = np.zeros((L, L))
    seen = set()
    for r, (i, j) in enumerate(pairs):
        i, j = sorted((int(i) - 1, int(j) - 1))
        if 0 <= i < j < L and (i, j) not in seen:
            seen.add((i, j))
            score[i, j] = len(pairs) - r
    return metric_rows(score, true_matrix(L, rec['contacts']), np.asarray(rec['resolved'], int), L)


def read_contacts(path: str) -> list:
    """The session's contacts file: lines 'i j score', ranked; anything that is not two integers first is skipped."""
    pairs = []
    for line in open(path):
        f = line.split()
        if len(f) >= 2 and f[0].isdigit() and f[1].isdigit():
            pairs.append(tuple(sorted((int(f[0]), int(f[1])))))
    return pairs


def vote(lists: list) -> list:
    """Merge several ranked lists: by the number of lists naming a pair, ties broken by summed (n - rank) / n."""
    s = {}
    for pairs in lists:
        n = len(pairs)
        for k, p in enumerate(pairs):
            c, w = s.get(p, (0, 0.0))
            s[p] = (c + 1, w + (n - k) / n)
    return [p for p, _ in sorted(s.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))]


def key(rng: str, cut: str) -> str:
    return '%s_%s' % (rng, cut.replace('/', ''))


def main() -> None:
    if not os.path.isdir(os.path.join(D, 'predictions')):
        raise SystemExit('predictions/ is missing: run fetch_predictions.py first')
    truth = load_truth()
    index = json.load(open(os.path.join(D, 'data', 'session_index.json')))
    rows, lists = [], {}
    for s in index:
        row = {k: s.get(k) for k in ('prompt', 'model', 'type', 'target', 'run', 'L', 'pairs_asked', 'workdir_name', 'status', 'returned', 'cost_usd')}
        if s['status'] == 'ok':
            pairs = read_contacts(os.path.join(D, s['files'], 'contacts.txt'))
            lists.setdefault((s['prompt'], s['model'], s['target']), []).append(pairs)
            for mode in ('native', 'full'):
                m = score_pairs(pairs, truth[mode][s['target']])
                row.update({'%s_%s' % (mode, key(*rc)): round(m[rc], 4) for rc in METRICS})
        rows.append(row)
    write(os.path.join(D, 'data', 'sessions.csv'), rows)

    # per protein: the mean single-session score of each model
    ok = [r for r in rows if r['status'] == 'ok']
    cols = [c for c in ok[0] if c.startswith(('native_', 'full_'))]
    per = []
    for (prompt, model, target), _ in sorted(lists.items()):
        rs = [r for r in ok if r['prompt'] == prompt and r['model'] == model and r['target'] == target]
        per.append({'prompt': prompt, 'model': model, 'type': rs[0]['type'], 'target': target, 'sessions': len(rs), **{c: round(float(np.nanmean([r[c] for r in rs])), 4) for c in cols}})
    write(os.path.join(D, 'data', 'per_protein.csv'), per)

    # per model and type: proteins averaged with equal weight
    summ = []
    for prompt, model, typ in sorted({(p['prompt'], p['model'], p['type']) for p in per}):
        ps = [p for p in per if (p['prompt'], p['model'], p['type']) == (prompt, model, typ)]
        summ.append({'prompt': prompt, 'model': model, 'type': typ, 'proteins': len(ps), 'sessions': sum(p['sessions'] for p in ps),
                     **{c: round(float(np.nanmean([p[c] for p in ps])), 4) for c in cols}})
    write(os.path.join(D, 'data', 'summary.csv'), summ)

    # k-session votes, mean over every k-subset (at most 30, a fixed sample)
    rng = np.random.default_rng(0)
    curves = []
    for (prompt, model, target), ls in sorted(lists.items()):
        for k in range(1, len(ls) + 1):
            combos = list(itertools.combinations(range(len(ls)), k))
            combos = [combos[i] for i in rng.choice(len(combos), min(30, len(combos)), replace=False)]
            out = {'prompt': prompt, 'model': model, 'type': ok[[r['target'] for r in ok].index(target)]['type'], 'target': target, 'k': k, 'subsets': len(combos)}
            for mode in ('native', 'full'):
                ms = [score_pairs(vote([ls[i] for i in c]), truth[mode][target]) for c in combos]
                out.update({'%s_all_%s' % (mode, cut.replace('/', '')): round(float(np.mean([m[('all', cut)] for m in ms])), 4) for cut in ('L/5', 'L/2', 'L')})
            curves.append(out)
    write(os.path.join(D, 'data', 'vote_curves.csv'), curves)
    write(os.path.join(D, 'data', 'merge_rules.csv'), merge_rules(lists, truth, rng))
    print('scored', len(ok), 'sessions')


def merge_rules(lists: dict, truth: dict, rng: np.random.Generator, prompt: str = 'simple', model: str = 'claude-fable-5-2', k: int = 5) -> list:
    """Eight ways to merge k sessions of one prompt into one ranked list, on the test proteins (20 random k-subsets each)."""
    def ranked(s):
        return [p for p, _ in sorted(s.items(), key=lambda kv: -kv[1])]

    def acc(ls, f, top=None):
        s = {}
        for pairs in ls:
            pairs = pairs[:top] if top else pairs
            for r, p in enumerate(pairs):
                s[p] = s.get(p, 0) + f(r, len(pairs))
        return ranked(s)

    def weighted(ls, L):
        w = []
        for i, pairs in enumerate(ls):
            others = set(vote(ls[:i] + ls[i + 1:])[:L])
            w.append(len(set(pairs[:L]) & others) / L)
        s = {}
        for pairs, wi in zip(ls, w):
            for r, p in enumerate(pairs):
                s[p] = s.get(p, 0) + wi * (1 + (len(pairs) - r) / len(pairs))
        return ranked(s)

    rules = {
        'vote, rank tiebreak': lambda ls, L: vote(ls),
        'agreement-weighted sessions': weighted,
        'Borda (sum of 1 - rank/n)': lambda ls, L: acc(ls, lambda r, n: (n - r) / n),
        'Borda over top L': lambda ls, L: acc(ls, lambda r, n: (n - r) / n, top=L),
        'vote over top L': lambda ls, L: vote([p[:L] for p in ls]),
        'vote over top L/2': lambda ls, L: vote([p[:L // 2] for p in ls]),
        'reciprocal rank 1/(r+10)': lambda ls, L: acc(ls, lambda r, n: 1 / (r + 10)),
        'reciprocal rank 1/(r+L/5)': lambda ls, L: acc(ls, lambda r, n: 1 / (r + L / 5)),
    }
    out = {name: [] for name in rules}
    for (p, m, target), ls in sorted(lists.items()):
        if (p, m) != (prompt, model) or len(ls) < k:
            continue
        rec = truth['full'][target]
        L = rec['L']
        combos = list(itertools.combinations(range(len(ls)), k))
        combos = [combos[i] for i in rng.choice(len(combos), min(20, len(combos)), replace=False)]
        for name, f in rules.items():
            out[name].append(np.mean([[score_pairs(f([ls[i] for i in c], L), rec)[('all', cut)] for cut in ('L/5', 'L/2', 'L')] for c in combos], 0))
    return [{'rule': name, 'prompt': prompt, 'model': model, 'k': k, 'proteins': len(v),
             **{'full_all_%s' % cut: round(float(np.mean([x[i] for x in v])), 4) for i, cut in enumerate(('L5', 'L2', 'L'))}} for name, v in out.items()]


def write(path: str, rows: list) -> None:
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
