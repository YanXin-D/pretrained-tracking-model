"""Run official trackers sequentially in their isolated environments."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
COORDINATOR = ROOT / ".envs/cutie/bin/python"
if Path(sys.prefix).resolve() != (ROOT / ".envs/cutie").resolve():
    os.execv(str(COORDINATOR), [str(COORDINATOR), str(Path(__file__).resolve()), *sys.argv[1:]])
sys.path.insert(0, str(ROOT))

import argparse
from datetime import datetime, timezone
import subprocess
from time import perf_counter
import uuid
import yaml

from src.data.video_data import prepare_input
from src.utils.files import sample_ids, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--video", nargs="+", help="Sample ID(s), without .mp4")
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--models", nargs="+", choices=["sam2", "cutie", "medsam2", "xmem"],
                        default=["sam2", "cutie", "medsam2", "xmem"])
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="Archive existing results and run again")
    parser.add_argument("--no-report", action="store_true")
    args = parser.parse_args()
    samples = sample_ids(ROOT) if args.all else args.video
    if not samples:
        parser.error("No input videos")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    directory = ROOT / "logs/inference" / run_id
    directory.mkdir(parents=True)
    start = perf_counter()
    record = {"run_id": run_id, "status": "running", "samples": samples, "models": args.models,
              "physical_gpu": args.gpu, "frame_cache": [], "model_sessions": []}
    write_json(directory / "run.json", record)
    preflight = perf_counter()
    for sample in samples:
        metadata = prepare_input(ROOT, sample)
        record["frame_cache"].append({"sample": sample, "frames": metadata["frame_count"],
                                      "cache_reused": metadata["cache_reused"],
                                      "prepare_s": metadata["cache_prepare_s"]})
        print(f"INPUT {sample}: {metadata['frame_count']} frames {metadata['width']}x{metadata['height']}", flush=True)
    record["preflight_and_cache_s"] = perf_counter() - preflight
    write_json(directory / "run.json", record)
    configuration = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["models"]
    write_json(directory / "models.json", configuration)
    failed = False
    # Fixed order even if --models is passed in a different order.
    for model in [m for m in ["sam2", "cutie", "medsam2", "xmem"] if m in args.models]:
        free = int(subprocess.check_output(["nvidia-smi", f"--id={args.gpu}",
                  "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
        if free < 8000:
            record.update(status="failed", error=f"GPU {args.gpu} has only {free} MiB free")
            write_json(directory / "run.json", record)
            raise RuntimeError(record["error"])
        environment = os.environ.copy()
        environment.update(CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONNOUSERSITE="1", OMP_NUM_THREADS="4")
        environment.pop("PYTHONPATH", None)
        command = [str(ROOT / configuration[model]["python"]), str(ROOT / "scripts/run_model.py"),
                   "--model", model, "--videos", *samples, "--run-id", run_id]
        if args.force:
            command.append("--force")
        begin = perf_counter()
        print(f"START {model} on GPU {args.gpu}", flush=True)
        with (directory / f"{model}.log").open("w") as log:
            process = subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        elapsed = perf_counter() - begin
        record["model_sessions"].append({"model": model, "exit_code": process.returncode,
                                          "process_wall_s": elapsed, "log": str(directory / f"{model}.log")})
        failed |= process.returncode != 0
        write_json(directory / "run.json", record)
        print(f"END {model} exit={process.returncode} process_wall={elapsed:.3f}s log={directory / (model + '.log')}", flush=True)
    record.update(status="failed" if failed else "complete", total_wall_s=perf_counter() - start)
    write_json(directory / "run.json", record)
    report = ROOT / "scripts/build_report.py"
    if report.exists() and not args.no_report:
        subprocess.run([str(COORDINATOR), str(report)], cwd=ROOT, check=True)
    print(f"RUN {run_id} status={record['status']} wall={record['total_wall_s']:.3f}s", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
