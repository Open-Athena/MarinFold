"""Download this experiment's raw session outputs into predictions/ (score.py reads them from there).

The outputs are kept out of git, as experiments/AGENTS.md asks for prediction dumps: they are a public Hugging Face
dataset, read anonymously at a pinned revision, so the files scored here are exactly the ones the README reports.
  https://huggingface.co/datasets/sokrypton/marinfold-llm-agent-contacts  (folder exp389_predictions/)

  uv run python fetch_predictions.py
"""
import os
import shutil
import tempfile

from huggingface_hub import snapshot_download

D = os.path.dirname(os.path.abspath(__file__))
REPO = 'sokrypton/marinfold-llm-agent-contacts'
REVISION = '96d028eef7a242973471fdf2a2db5497b7ff9f4c'
FOLDER = 'exp389_predictions'


def main() -> None:
    dst = os.path.join(D, 'predictions')
    if os.path.isdir(dst):
        print('predictions/ already present; delete it to fetch again')
        return
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(REPO, repo_type='dataset', revision=REVISION, allow_patterns=[FOLDER + '/**'], local_dir=tmp, token=False)
        shutil.move(os.path.join(tmp, FOLDER), dst)
    print('fetched', sum(len(f) for _, _, f in os.walk(dst)), 'files into predictions/')


if __name__ == '__main__':
    main()
