"""Run LLM agent sessions that predict contacts from sequence alone, one headless session per (target, run).

Each session gets prompts/<prompt>.txt with {ID}, {SEQUENCE} and {N} filled in, in its own working directory named
by an anonymous ID (protein_<sha1(target)[:6]>), so neither the prompt nor the directory reveals the PDB code. The
session writes <ID>/<ID>_contacts.txt ("i j score", ranked, 1-based) and <ID>/<ID>_script.py; its final message is
kept as final_message.md. Outputs land in predictions/<prompt>/<model>/<type>/<target>_run<k>/ and the session is
appended to data/session_index.json.

Every session appends a row to data/timings.csv (the root AGENTS.md schema): elapsed_seconds is the session's wall
time as the CLI reports it, total_seconds the wall time around the subprocess. The model runs behind an API, so there
is no model load and no local GPU: model_load_seconds is 0 and the gpu_* and torch_version columns are empty.

Backends:
  claude-*  Claude Code CLI: `claude -p <prompt> --model <m> --effort high --tools Bash Write Read`, $5 budget cap.
            Bash can reach the network; the prompt forbids it.
  gemini-*  Antigravity CLI: `agy -p <prompt> --model <m>` (the effort is part of the model name, e.g.
            gemini-4-neon-high). Its search_web tool is server-side and no setting disables it (a deny rule on
            read_url(*) and the terminal sandbox were both tried), so every transcript is audited: the session's
            conversation database is searched for grounded-search results and network calls, and any hit is recorded
            in web_audit. All sessions in this experiment audited clean.

  uv run python run_sessions.py --model claude-fable-5-2 --prompt simple --runs 3 --targets test
  uv run python run_sessions.py --model claude-fable-5-2 --prompt sc --nfrac 0.5 --name sc_half --targets dev
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor

D = os.path.dirname(os.path.abspath(__file__))
TIMINGS_LOCK = threading.Lock()
WEB_MARKERS = ('grounding-api-redirect', 'urlopen', 'requests.get', 'curl -', 'curl http', 'wget http', 'wget -',
               'rcsb.org', 'uniprot.org', 'ebi.ac.uk')


def anon(target: str) -> str:
    return 'protein_' + hashlib.sha1(target.encode()).hexdigest()[:6]


def run_one(model: str, prompt_name: str, row: dict, k: int, timeout: int, nfrac: float = 1.9, name: str = '') -> dict:
    pid = anon(row['target'])
    work = os.path.join(tempfile.mkdtemp(prefix='contacts-'), pid)
    os.makedirs(work)
    prompt = open(os.path.join(D, 'prompts', prompt_name + '.txt')).read()
    prompt = prompt.replace('{ID}', pid).replace('{SEQUENCE}', row['sequence']).replace('{N}', str(round(nfrac * len(row['sequence']))))
    rec = {'prompt': name or prompt_name, 'pairs_asked': round(nfrac * len(row['sequence'])), 'model': model, 'type': row['type'], 'target': row['target'], 'run': k, 'anon_id': pid,
           'L': len(row['sequence']), 'cost_usd': None, 'total_tokens': None, 'web_audit': 'n/a'}
    t0 = time.time()
    if model.startswith('gemini'):
        r = subprocess.run(['agy', '-p', prompt, '--model', model, '--output-format', 'json'], cwd=work,
                           capture_output=True, text=True, timeout=timeout)
        js = json.loads(r.stdout[r.stdout.index('{'):])
        elapsed = js.get('duration_seconds')
        message = js.get('response') or ''
        rec['total_tokens'] = (js.get('usage') or {}).get('total_tokens')
        db = os.path.expanduser('~/.gemini/antigravity-cli/conversations/%s.db' % js['conversation_id'])
        raw = open(db, 'rb').read().decode('latin-1')
        hits = {m: raw.count(m) for m in WEB_MARKERS if raw.count(m)}
        rec['web_audit'] = json.dumps(hits) if hits else 'clean'
    else:
        r = subprocess.run(['claude', '-p', prompt, '--model', model, '--effort', 'high', '--tools', 'Bash', 'Write', 'Read',
                            '--allowedTools', 'Bash', 'Write', 'Read', '--max-budget-usd', '5', '--no-session-persistence',
                            '--output-format', 'json'], cwd=work, capture_output=True, text=True, timeout=timeout)
        js = json.loads(r.stdout)
        elapsed = (js.get('duration_ms') or 0) / 1000 or None
        message = js.get('result') or ''
        rec['cost_usd'] = js.get('total_cost_usd')
    dst = os.path.join(D, 'predictions', name or prompt_name, model, row['type'], '%s_run%d' % (row['target'], k))
    os.makedirs(dst, exist_ok=True)
    open(os.path.join(dst, 'final_message.md'), 'w').write(message.replace(work + '/', '') + '\n')
    contacts = glob.glob(os.path.join(work, '**', '*_contacts.txt'), recursive=True)
    rec['status'] = 'ok' if contacts else 'failed'
    if contacts:
        shutil.copy(contacts[0], os.path.join(dst, 'contacts.txt'))
        for s in glob.glob(os.path.join(work, '**', '*_script.py'), recursive=True)[:1]:
            open(os.path.join(dst, 'script.py'), 'w').write(open(s).read().replace(work + '/', ''))
    rec['files'] = os.path.relpath(dst, D)
    total = time.time() - t0
    write_timing({'stem': row['target'], 'n_residues': len(row['sequence']), 'n_pairs': rec.get('pairs_asked', round(1.9 * len(row['sequence']))),
                  'mode': '%s/run%d' % (rec['prompt'], k), 'elapsed_seconds': round(elapsed if elapsed else total, 1), 'model_load_seconds': 0,
                  'total_seconds': round(total, 1), 'model_nickname': model, 'runner_tag': 'local-%s' % ('antigravity-cli' if model.startswith('gemini') else 'claude-code-cli'),
                  'gpu_name': '', 'gpu_total_memory_gb': '', 'gpu_compute_capability': '', 'hostname': socket.gethostname(),
                  'platform': platform.platform(), 'torch_version': '', 'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                  'status': rec['status']})
    return rec


def write_timing(row: dict) -> None:
    path = os.path.join(D, 'data', 'timings.csv')
    with TIMINGS_LOCK:      # (sessions run on worker threads)
        new = not os.path.exists(path)
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--prompt', default='var_core')
    p.add_argument('--targets', required=True, help="comma-separated target ids from data/targets.csv, or 'test' / 'orphan'")
    p.add_argument('--runs', type=int, default=1)
    p.add_argument('--start', type=int, default=0, help='first run index')
    p.add_argument('--nfrac', type=float, default=1.9, help='pairs asked for = round(nfrac * L)')
    p.add_argument('--name', default='', help='name the run differently from its prompt file (sc_half)')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--timeout', type=int, default=3600)
    a = p.parse_args()
    rows = list(csv.DictReader(open(os.path.join(D, 'data', 'targets.csv'))))
    want = a.targets.split(',')
    rows = [r for r in rows if r['target'] in want or r['type'] in want]
    jobs = [(r, k) for r in rows for k in range(a.start, a.start + a.runs)]
    index_path = os.path.join(D, 'data', 'session_index.json')
    index = json.load(open(index_path)) if os.path.exists(index_path) else []
    with ThreadPoolExecutor(a.workers) as ex:
        for rec in ex.map(lambda j: run_one(a.model, a.prompt, j[0], j[1], a.timeout, a.nfrac, a.name), jobs):
            index.append(rec)
            json.dump(index, open(index_path, 'w'), indent=0)
            print(rec['target'], rec['run'], rec['status'], flush=True)


if __name__ == '__main__':
    main()
