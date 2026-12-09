# ARCHIVAL RECORD - NOT RUNNABLE FROM THIS DIRECTORY.
# This is the refinement-loop driver exactly as it was run (local paths replaced by <path>), kept so the loop's
# procedure - dev/held split, objective, brief contents, stopping rule - can be read rather than described. It calls
# the original working copies of the session runner and metric (run_marinfold.py, mf_metrics.py), the brief template
# BRIEF_FULL.md and per-protein target files, none of which are committed. Their committed equivalents are
# ../../run_sessions.py (sessions) and ../../score.py (metric); the briefs it wrote are loop_iter2_brief.md and
# loop_iter3_brief.md beside this file.

"""Automatic prompt refinement for Fable 5.2 contact calling on MarinFold's metric (2026-12-04, user: "run with new
prompt, collect results, pass to agent and tell it what worked and didn't, ask it to propose a new prompt").

Each iteration k:
  1. the current prompt (recipe/recipe_v3_loop<k>.txt) runs on the DEV proteins, 2 sessions each (run_marinfold.py);
  2. its results are scored (MarinFold's metric) and diagnosed automatically - per protein under anonymous labels,
     error categories (wrong under any definition / C-beta-close near miss / correct), precision by rank slice and by
     separation, small residues in the top picks, session spread, and each session's own summary (the family it
     claimed, how sure) beside its score;
  3. a fresh Fable 5.2 session gets every prompt so far with its scores and diagnostics and writes the next prompt
     (loop/iter<k+1>/recipe.txt, rationale.md). It never sees a sequence or a true contact.
The best prompt so far (DEV objective: full-mode ConFind, mean of all-range P@L/5, P@L/2, P@L) is kept; each revision starts from it. Every 2 iterations and at the end,
the best prompt runs on the HELD-OUT proteins, and the final choice is made there. Stops after MAX_ITERS iterations or
after 2 in a row that do not beat the best.
  python3 refine_loop.py            (resumable: an iteration's finished steps are not redone)
"""
import json, os, shutil, subprocess, sys
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); RECIPE = os.path.dirname(D) + '/recipe'; LOOP = D + '/loop'
sys.path.insert(0, D)
import mf_metrics as M
MODEL = 'claude-fable-5-2'; MAX_ITERS = 5
DEV = ['7y54_A', '7tlh_A', '8dez_A', '8cba_A', '8dhj_A', '8ak2_A', '7yug_A', '8axj_A', '8baq_A', '8b4u_A']
HELD = ['7y5j_A', '8dx0_A', '7xcd_A', '7tjb_A', '7xlz_A', '8eo5_A', '8b2e_A', '7uvg_A', '8gmy_A', '7x3h_A']
os.makedirs(LOOP, exist_ok=True)
STATE = LOOP + '/state.json'
state = json.load(open(STATE)) if os.path.exists(STATE) else {'iters': [], 'best': None, 'stale': 0, 'heldout': {}}
save = lambda: json.dump(state, open(STATE, 'w'), indent=1)
log = lambda *a: print(*a, flush=True)

def results(tag, targets):
    f = D + '/marinfold-%s-high.jsonl' % tag
    if not os.path.exists(f): return []
    return [x for x in map(json.loads, open(f)) if x['target'] in targets and 'error' not in x]

def run(tag, targets, n=2):
    have = {}
    for x in results(tag, targets): have[x['target']] = have.get(x['target'], 0) + 1
    need = [t for t in targets if have.get(t, 0) < n]
    if need:
        log('  running %s on %d proteins' % (tag, len(need)))
        subprocess.run(['python3', D + '/run_marinfold.py', MODEL, str(n), ','.join(need), '--high', '--prompt=' + tag, '--workers=10'],
                       check=True, capture_output=True)
    return results(tag, targets)

# (2026-12-05: scored on ConFind's FULL mode - all 18 amino acids at every position - not MarinFold's native_only
#  variant; the objective is the mean of all-range P@L/5, P@L/2 and P@L, so a prompt cannot win by reshuffling a few
#  safe pairs at the top. MarinFold's native-only numbers are still recorded beside it, never optimised.)
KEYS = ['obj', 'cf_all_L5', 'cf_all_L2', 'cf_all_L', 'cf_all_R', 'cf_long_L5', 'cf_long_L2', 'mf_all_L5']
def scores(x):
    out = {}
    for mode, pre in (('full', 'cf'), ('native', 'mf')):
        for r in M.rows_for_pairs(x['pairs'], M.gt(x['target'], mode)):
            if r['range'] in ('all', 'long'): out['%s_%s_%s' % (pre, r['range'], r['cut'].replace('/', ''))] = r['precision']
    out['obj'] = (out['cf_all_L5'] + out['cf_all_L2'] + out['cf_all_L']) / 3
    return out
def means(rs):
    if not rs: return {}
    S = [scores(x) for x in rs]
    return {k: round(float(np.mean([s[k] for s in S])), 3) for k in KEYS}

def diagnose(rs, targets):
    """the error breakdown, per-protein scores under anonymous labels, and the sessions' own summaries"""
    lab = {t: 'protein %d (L=%d)' % (k + 1, M.gt(t)['L']) for k, t in enumerate(targets)}
    cat = {'correct': 0, 'near miss (C-beta < 8 A, not a ConFind contact)': 0, 'wrong under any definition': 0}
    slices = {'top L/5': [0, 0], 'L/5-L/2': [0, 0], 'L/2-L': [0, 0]}; bands = {'6-11': [0, 0], '12-23': [0, 0], '24+': [0, 0]}
    small = [0, 0]; per = {}
    for x in rs:
        t = x['target']; rec = M.gt(t, 'full'); L = rec['L']; T = M.true_matrix(L, rec['contacts']); res = set(rec['resolved'])
        cb = np.load('%s/targets/%s.npz' % (D, t))['cb']; seq = str(np.load('%s/targets/%s.npz' % (D, t))['seq'])
        P = [(i - 1, j - 1) for i, j in x['pairs'] if j - i >= 6 and i - 1 in res and j - 1 in res]
        for k, (i, j) in enumerate(P[:L]):
            ok = bool(T[i, j]); d = np.linalg.norm(cb[i] - cb[j])
            if k < L // 2: cat['correct' if ok else 'near miss (C-beta < 8 A, not a ConFind contact)' if d < 8 else 'wrong under any definition'] += 1
            s = slices['top L/5' if k < L // 5 else 'L/5-L/2' if k < L // 2 else 'L/2-L']; s[0] += ok; s[1] += 1
            b = bands['6-11' if j - i < 12 else '12-23' if j - i < 24 else '24+']; b[0] += ok; b[1] += 1
            if k < L // 5: small[0] += (seq[i] in 'GAST') + (seq[j] in 'GAST'); small[1] += 2
        per.setdefault(lab[t], []).append(x)
    n = sum(cat.values()) or 1
    out = ['Error breakdown of the top-L/2 picks: ' + '; '.join('%s %.0f%%' % (k, 100 * v / n) for k, v in cat.items()),
           'Precision by rank slice: ' + '; '.join('%s %.2f' % (k, v[0] / max(1, v[1])) for k, v in slices.items()),
           'Precision of the top L by sequence separation: ' + '; '.join('%s %.2f (%d picks)' % (k, v[0] / max(1, v[1]), v[1]) for k, v in bands.items()),
           'Share of residues in the top-L/5 picks that are G, A, S or T: %.0f%%' % (100 * small[0] / max(1, small[1])), '', 'Per protein (each session):']
    for name, xs in per.items():
        S = [scores(x) for x in xs]
        out.append('- %s: objective %s; all-range P@L/5 %s; long-range P@L/5 %s' % (name, ' / '.join('%.2f' % s['obj'] for s in S),
                   ' / '.join('%.2f' % s['cf_all_L5'] for s in S), ' / '.join('%.2f' % s['cf_long_L5'] for s in S)))
        for x, sc in zip(xs, S):
            if x.get('summary'): out.append('  session summary (objective %.2f): %s' % (sc['obj'], ' '.join(x['summary'].split())[:900]))
    return '\n'.join(out)

def refine(k, history):
    """a fresh Fable 5.2 session writes loop/iter<k>/recipe.txt from the history"""
    d = '%s/iter%d' % (LOOP, k); os.makedirs(d, exist_ok=True)
    if os.path.exists(d + '/recipe.txt'): return d + '/recipe.txt'
    best = state['best']
    for h in history: shutil.copy(RECIPE + '/recipe_v3_%s.txt' % h['tag'], '%s/prompt_%s.txt' % (d, h['tag']))
    rows = '\n'.join('| %s | %s | %s |' % (h['tag'], ' | '.join('%.3f' % h['dev'][kk] for kk in KEYS), h.get('note', '')) for h in history)
    brief = open(D + '/BRIEF_FULL.md').read()
    brief += '''## The loop you are part of
You are iteration %d of an automatic refinement loop. Each prompt below was run on the same %d development proteins
(2 sessions each; you never see their sequences or structures), scored, and diagnosed. Session-to-session spread on one
protein is often 0.1-0.3, so mean differences under about 0.03 are noise - do not chase them. The best prompt so far is
%s; start from it unless the history shows a better direction. Change a few things at a time, keep what worked, and
undo what made things worse.

## Every prompt so far (files prompt_<tag>.txt in this directory), mean over the development sessions
| prompt | objective | P@L/5 all | P@L/2 all | P@L all | R all | P@L/5 long | P@L/2 long | MarinFold native-only P@L/5 (not optimised) | note |
|---|---|---|---|---|---|---|---|---|---|
%s

## Diagnostics of the best prompt so far (%s)
%s

## Diagnostics of the latest prompt (%s)
%s

## Constraints on the prompt you write
- Keep the placeholders {ID}, {SEQUENCE} and {N} (N = round(1.9 L)).
- Output stays {ID}/{ID}_contacts.txt with exactly N lines "i j score", ranked most to least confident, 1-based,
  i < j, j - i >= 6.
- Keep the honesty rules: sequence only; no web, databases, structure-prediction or alignment tools; say if the
  protein is recognised and how much comes from memory. Recalling families and folds from memory is allowed.
- Ask for a final summary that states the family recognised (or none) and how sure the model is - the loop reads it.

## Deliverables (in this directory)
1. recipe.txt - the next prompt.
2. rationale.md - at most 250 words: what you changed relative to the best prompt, and why.
''' % (k, len(DEV), best, rows, best, next(h['diag'] for h in history if h['tag'] == best), history[-1]['tag'], history[-1]['diag'])
    open(d + '/BRIEF.md', 'w').write(brief)
    log('  refining: iteration %d' % k)
    subprocess.run(['claude', '-p', 'Read BRIEF.md and the prompt files in this directory, then carry out the task it describes. Write recipe.txt and rationale.md in this directory.',
                    '--model', MODEL, '--effort', 'high', '--tools', 'Read', 'Write', '--allowedTools', 'Read', 'Write', '--max-budget-usd', '10',
                    '--no-session-persistence', '--output-format', 'json'], cwd=d, capture_output=True, text=True, timeout=3600)
    if not os.path.exists(d + '/recipe.txt'): raise SystemExit('iteration %d: the refining session wrote no recipe.txt' % k)
    return d + '/recipe.txt'

def heldout(tag):
    if tag in state['heldout']: return
    rs = run(tag, HELD); state['heldout'][tag] = means(rs); save()
    log('  held-out %s: %s' % (tag, state['heldout'][tag]))

if __name__ == '__main__':
    # iteration 0: the reference (sc, the best hand-written prompt) and auto1 (the first agent prompt) on DEV
    if not state['iters']:
        for tag, note in (('sc', 'hand-written: side-chain definition, ranking'), ('auto1', 'first agent prompt: fold recognition first')):
            rs = run(tag, DEV); state['iters'].append({'tag': tag, 'dev': means(rs), 'diag': diagnose(rs, DEV), 'note': note})
            log('%s dev %s' % (tag, state['iters'][-1]['dev']))
        state['best'] = max(state['iters'], key=lambda h: h['dev']['obj'])['tag']; save()
        heldout('sc'); heldout('auto1')
    while len(state['iters']) - 2 < MAX_ITERS and state['stale'] < 2:
        k = len(state['iters']) - 1      # (iteration numbers continue: auto1 was 1)
        tag = 'loop%d' % (k + 1)
        if not os.path.exists(RECIPE + '/recipe_v3_%s.txt' % tag):
            shutil.copy(refine(k + 1, state['iters']), RECIPE + '/recipe_v3_%s.txt' % tag)
        rs = run(tag, DEV)
        note = open('%s/iter%d/rationale.md' % (LOOP, k + 1)).read().split('\n')[0][:120] if os.path.exists('%s/iter%d/rationale.md' % (LOOP, k + 1)) else ''
        h = {'tag': tag, 'dev': means(rs), 'diag': diagnose(rs, DEV), 'note': 'agent iteration %d' % (k + 1)}
        state['iters'].append(h)
        bestv = next(x for x in state['iters'] if x['tag'] == state['best'])['dev']['obj']
        if h['dev']['obj'] > bestv: state['best'] = tag; state['stale'] = 0
        else: state['stale'] += 1
        save(); log('%s dev %s  (best %s, %d without improvement)' % (tag, h['dev'], state['best'], state['stale']))
        if (len(state['iters']) - 2) % 2 == 0: heldout(state['best'])
    heldout(state['best'])
    log('done: best on DEV %s; held-out: %s' % (state['best'], json.dumps(state['heldout'])))
