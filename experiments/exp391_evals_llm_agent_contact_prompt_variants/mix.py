"""Do sessions of DIFFERENT prompts merge better than the same number of sessions of one prompt?

On the 20 test proteins, Fable 5.2, full and native truth, all-range P@L/5 / L/2 / L:
  - 4 sessions, one each of var_core, var_alt, var_topo, var_3d (var_core's first session is exp389's)
    against 4 simple sessions (mean over 20 random 4-subsets of the 10)
  - 2 auto1 + 2 simple against 4 simple
  - how much the sessions agree: mean Jaccard overlap of the top-L lists between two sessions
Writes data/prompt_mix.csv.

  uv run python mix.py
"""
import csv
import itertools
import os

import numpy as np

from score import D, load_truth, read_contacts, score_pairs, vote

EXP389 = os.path.join(D, '..', 'exp389_evals_llm_agent_sequence_contacts', 'predictions', 'var_core', 'claude-fable-5-2', 'test')


def sessions(prompt: str, target: str) -> list:
    root = os.path.join(D, 'predictions', prompt, 'claude-fable-5-2', 'test')
    runs = sorted(d for d in os.listdir(root) if d.startswith(target + '_run'))
    return [read_contacts(os.path.join(root, r, 'contacts.txt')) for r in runs]


def jaccard(a: list, b: list, L: int) -> float:
    x, y = set(a[:L]), set(b[:L])
    return len(x & y) / len(x | y)


def main() -> None:
    truth = load_truth()
    targets = [r['target'] for r in csv.DictReader(open(os.path.join(D, 'data', 'targets.csv'))) if r['type'] == 'test']
    rng = np.random.default_rng(0)
    arms = {'4 simple': [], '4 prompts (var_core, var_alt, var_topo, var_3d)': [], '2 auto1 + 2 simple': []}
    agree = {'4 simple': [], '4 prompts (var_core, var_alt, var_topo, var_3d)': []}
    for t in targets:
        L = truth['full'][t]['L']
        simple = sessions('simple', t)
        variants = [read_contacts(os.path.join(EXP389, '%s_run0' % t, 'contacts.txt'))] + [sessions(p, t)[0] for p in ('var_alt', 'var_topo', 'var_3d')]
        auto1 = sessions('auto1', t)[:2]
        combos = list(itertools.combinations(range(len(simple)), 4))
        combos = [combos[i] for i in rng.choice(len(combos), 20, replace=False)]
        pairs2 = list(itertools.combinations(range(len(simple)), 2))
        for mode in ('full', 'native'):
            rec = truth[mode][t]
            cut = lambda ls: [score_pairs(vote(ls), rec)[('all', c)] for c in ('L/5', 'L/2', 'L')]
            arms['4 simple'].append((mode, np.mean([cut([simple[i] for i in c]) for c in combos], 0)))
            arms['4 prompts (var_core, var_alt, var_topo, var_3d)'].append((mode, cut(variants)))
            arms['2 auto1 + 2 simple'].append((mode, np.mean([cut(auto1 + [simple[i] for i in c[:2]]) for c in combos], 0)))
        agree['4 simple'].append(np.mean([jaccard(simple[i], simple[j], L) for i, j in pairs2]))
        agree['4 prompts (var_core, var_alt, var_topo, var_3d)'].append(np.mean([jaccard(a, b, L) for a, b in itertools.combinations(variants, 2)]))
    rows = []
    for arm, v in arms.items():
        row = {'arm': arm, 'proteins': len(targets)}
        for mode in ('full', 'native'):
            m = np.mean([x for md, x in v if md == mode], 0)
            row.update({'%s_all_%s' % (mode, c): round(float(m[i]), 4) for i, c in enumerate(('L5', 'L2', 'L'))})
        row['top_L_jaccard'] = round(float(np.mean(agree[arm])), 3) if arm in agree else ''
        rows.append(row)
    with open(os.path.join(D, 'data', 'prompt_mix.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
