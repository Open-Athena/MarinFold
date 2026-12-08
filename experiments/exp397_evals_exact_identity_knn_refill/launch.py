"""Submit the CPU experiment beside its existing CoreWeave sequence cache."""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

import botocore.session
from fray.iris_backend import FrayIrisClient
from fray.types import Entrypoint, JobRequest, ResourceConfig, create_environment
from iris.cli.connect import open_iris_client
from rigging.secrets import SecretBehavior
import s3fs

HERE = Path(__file__).resolve().parent
OUTPUT = "s3://marin-us-east-02a/MarinFold/exp397_exact_identity_knn_refill"
PUBLIC = "https://huggingface.co/buckets/open-athena/MarinFold/resolve/data/exp397-exact-knn-refill"
BINARY_URL = "https://huggingface.co/buckets/open-athena/MarinFold/resolve/data/exp325-writeup-analysis/full-corpus-knn-2026-12-07/mmseqs"


def main() -> None:
    """Capture source hashes and submit without a workspace or GPU allocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--suffix", default="a01")
    parser.add_argument("--profile", default="cw")
    args = parser.parse_args()
    sources = {name: HERE / name for name in ["worker.py", "core.py", "prepare.py"]}
    setup = "\n".join(f"printf %s {shlex.quote(base64.b64encode(path.read_bytes()).decode())} | base64 -d > /work/{name}"
                       for name, path in sources.items())
    binary = Path.home() / ".cache/marinfold/mmseqs/mmseqs/bin/mmseqs"
    binary_digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    payload_digest = hashlib.sha256((HERE / "scratch/inputs.tar.gz").read_bytes()).hexdigest()
    mode = "smoke" if args.smoke else "full"
    run = f"{mode}-{args.suffix}"
    command = f"""set -euo pipefail
mkdir -p /work/inputs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install --quiet numpy==2.3.5 pyarrow==23.0.1 pandas==2.3.3 fsspec==2026.2.0 s3fs==2026.2.0
{setup}
python -c 'import urllib.request; urllib.request.urlretrieve("{BINARY_URL}", "/work/mmseqs"); urllib.request.urlretrieve("{PUBLIC}/inputs.tar.gz", "/work/inputs.tar.gz")'
echo '{binary_digest}  /work/mmseqs' | sha256sum -c -
echo '{payload_digest}  /work/inputs.tar.gz' | sha256sum -c -
tar -xzf /work/inputs.tar.gz -C /work/inputs
chmod +x /work/mmseqs
exec python /work/worker.py --work /work/results --inputs /work/inputs --mmseqs /work/mmseqs --output {OUTPUT}/{run} --threads {8 if args.smoke else 48} --workers {4 if args.smoke else 32} --memory {'12G' if args.smoke else '80G'} {'--smoke' if args.smoke else ''}
"""
    image = "python:3.12-slim"
    secrets = {}
    if not args.dry_run:
        credentials = botocore.session.Session(profile=args.profile).get_credentials().get_frozen_credentials()
        assert credentials.token is None, "CoreWeave requires its static object-storage credentials"
        secrets = {"CW_KEY_ID":credentials.access_key, "CW_KEY_SECRET":credentials.secret_key}
        fs = s3fs.S3FileSystem(profile=args.profile, endpoint_url="https://cwobject.com",
                              config_kwargs={"s3":{"addressing_style":"virtual"}})
        known = "marin-us-east-02a/MarinFold/exp325_evals_writeup_analysis/full-corpus-knn-2026-12-07/full-a03/timings.json"
        assert fs.info(known)["size"] > 0
    request = JobRequest(name=f"exp397-knn-{run}", entrypoint=Entrypoint.from_binary("bash", ["-lc", command]),
        resources=ResourceConfig(cpu=8 if args.smoke else 48, ram="24g" if args.smoke else "128g",
                                 disk="80g" if args.smoke else "900g", image=image, preemptible=False),
        environment=create_environment(docker_image=image, setup_scripts=[], secrets=secrets,
                                       secret_behavior=SecretBehavior.ISOLATE), replicas=1, processes_per_task=1,
        priority=3, max_retries_failure=0, max_retries_preemption=0)
    record = dict(name=request.name, cluster="cw-us-east-02a", output=OUTPUT + "/" + run,
                  cpu=request.resources.cpu, ram=request.resources.ram, disk=request.resources.disk,
                  image=image, priority=3, input_payload_sha256=payload_digest, mmseqs_binary_sha256=binary_digest,
                  source_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sources.items()},
                  revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
                  timestamp_utc=datetime.now(timezone.utc).isoformat())
    print(json.dumps(record, indent=2), flush=True)
    if args.dry_run:
        return
    with fs.open(OUTPUT.removeprefix("s3://") + "/" + run + "/launch.json", "w") as stream:
        json.dump(record, stream, indent=2)
    with open_iris_client(cluster_name="cw-us-east-02a", workspace=None) as client:
        job = FrayIrisClient.from_iris_client(client).submit(request)
        record["job"] = str(job.job_id)
    (HERE / "data" / f"launch-{run}.json").write_text(json.dumps(record, indent=2) + "\n")
    print("Submitted", record["job"], flush=True)


if __name__ == "__main__":
    main()
