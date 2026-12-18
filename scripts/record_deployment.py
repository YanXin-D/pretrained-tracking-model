"""Record a verified model deployment using that model's isolated interpreter."""
import argparse
import datetime
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024**2):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["sam2", "cutie", "medsam2", "xmem"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    repository = root / "third_party" / args.model
    output = root / "logs/deployment"
    report_path = output / "smoke" / args.model / "report.json"
    report = json.loads(report_path.read_text())
    assert report["status"] == "passed", "Smoke check has not passed"
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    commit = subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"], text=True).strip()
    origin = subprocess.check_output(["git", "-C", str(repository), "remote", "get-url", "origin"], text=True).strip()
    checkpoint = root / "checkpoints" / args.model / args.checkpoint
    record = {
        "model": args.model, "status": "synthetic_smoke_passed", "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version, "executable": sys.executable,
        "repository": {"url": origin, "commit": commit,
                       "working_tree_changes": subprocess.check_output(["git", "-C", str(repository), "status", "--porcelain"], text=True).strip(),
                       "license_files": [str(p.relative_to(root)) for p in repository.glob("LICENSE*")]},
        "checkpoint": {"filename": args.checkpoint, "source": args.source, "bytes": checkpoint.stat().st_size,
                       "sha256": sha256(checkpoint), "config": args.config},
        "dependency_lock": {"file": f"envs/locks/{args.model}.txt", "sha256": sha256(root / f"envs/locks/{args.model}.txt")},
        "packages": sorted([{"name": d.metadata["Name"], "version": d.version} for d in metadata.distributions()], key=lambda d: d["name"].lower()),
        "smoke_report": str(report_path.relative_to(root)), "real_ultrasound_validation": "not_run",
    }
    (output / f"{args.model}_deployment.json").write_text(json.dumps(record, indent=2))
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
    (output / f"{args.model}_installed.txt").write_text(freeze)
    print(f"Deployment recorded: {args.model} commit={commit}")
