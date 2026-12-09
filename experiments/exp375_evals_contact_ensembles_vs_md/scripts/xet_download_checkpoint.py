# Copyright The MarinFold Authors
# SPDX-License-Identifier: Apache-2.0

"""Download the contacts-v1 checkpoint from the public open-athena/MarinFold bucket with hf_xet.

Use this script only when the upstream resolver stalls. With huggingface_hub 0.36.2,
`marinfold.registry.resolve_model` stopped at about 90 MB of the 5.9 GB checkpoint (docs/BENCHMARK.md).
This script gets the same files into the same cache paths, and the resolver then accepts them.
Verify the result against checkpoints/SHA256SUMS.txt.

Usage (from the experiment dir): uv run python scripts/xet_download_checkpoint.py
"""
import time
from pathlib import Path

import hf_xet
import requests

BUCKET_API = "https://huggingface.co/api/buckets/open-athena/MarinFold"
BASE = "checkpoints/contacts-v1-exp277-m2-p06-full-epoch-1.5B/hf/step-266344"
ROOT = Path(__file__).resolve().parents[1] / "checkpoints/hf_cache/buckets/open-athena/MarinFold"


def read_token():
    t = requests.get(f"{BUCKET_API}/xet-read-token").json()
    return t["accessToken"], t["exp"]


tree = requests.get(f"{BUCKET_API}/tree/" + BASE.replace("/", "%2F"), params={"recursive": "true"}).json()
downloads, parts = [], []
for e in tree:
    if e["type"] != "file":
        continue
    p = ROOT / e["path"]
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_file() and p.stat().st_size == e["size"]:
        continue
    part = p.with_name(p.name + ".xetpart")
    downloads.append(hf_xet.PyXetDownloadInfo(str(part), e["xetHash"], e["size"]))
    parts.append((part, p))
    print("download", e["path"], e["size"], flush=True)

t0 = time.time()
hf_xet.download_files(downloads, "https://cas-server.xethub.hf.co", read_token(), read_token, None)
for part, p in parts:
    part.rename(p)
print("done", round(time.time() - t0), "s")
