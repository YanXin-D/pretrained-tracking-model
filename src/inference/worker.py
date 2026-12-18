"""One model per process; new official inference/memory state for every video."""
import argparse
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter
import traceback
import uuid

import numpy as np
from PIL import Image
import torch

from src.data.video_data import cached_input, first_mask
from src.models.base import clock_start, clock_end
from src.utils.files import sha256, write_json

ADAPTERS = {"sam2": "SAM2Tracker", "cutie": "CutieTracker", "medsam2": "MedSAM2Tracker", "xmem": "XMemTracker"}


def provenance(root, sample, model, config):
    metadata = cached_input(root, sample)
    adapter = root / "src/models" / f"{model}_tracker.py"
    source_hashes = {str(p.relative_to(root)): sha256(p) for p in [adapter, root / "src/models/base.py",
                    root / "src/data/video_data.py", root / "src/inference/worker.py"]}
    return {"sample_id": sample, "video_sha256": metadata["video_sha256"],
            "first_mask_sha256": metadata["mask_sha256"], "checkpoint_sha256": config["checkpoint_sha256"],
            "commit": config["commit"], "configuration": config["configuration"],
            "source_hashes": source_hashes, "cache_encoding": metadata["cache_encoding"]}, metadata


def reusable(root, sample, model, expected):
    directory = root / "outputs" / sample / model
    report = directory / "result.json"
    if not report.exists():
        return False
    try:
        result = json.loads(report.read_text())
        if result["status"] != "complete" or result["provenance"] != expected:
            return False
        count = result["frame_count"]
        return (len(list((directory / "masks").glob("*.png"))) == count
                and len(list((directory / "overlays").glob("*.jpg"))) == count
                and (directory / "timings.json").exists()
                and sha256(directory / "result.mp4") == result["result_video_sha256"])
    except (OSError, ValueError, KeyError):
        return False


def run(root, model, samples, run_id, force=False):
    # Parse YAML only in the coordinator; XMem's official environment needs no PyYAML.
    config = json.loads((root / "logs/inference" / run_id / "models.json").read_text())[model]
    session_id = f"{run_id}-{model}-{uuid.uuid4().hex[:8]}"
    session_log = root / "logs/inference" / run_id
    session_log.mkdir(parents=True, exist_ok=True)
    session = {"status": "running", "session_id": session_id, "model": model,
               "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "samples": []}
    session_start = perf_counter()
    session_path = session_log / f"{model}_session.json"
    write_json(session_path, session)
    pending = []
    for sample in samples:
        expected, metadata = provenance(root, sample, model, config)
        if not force and reusable(root, sample, model, expected):
            session["samples"].append({"sample": sample, "status": "reused"})
            print(f"REUSED {model}/{sample}", flush=True)
        else:
            pending.append((sample, expected, metadata))
    if not pending:
        session.update(status="complete", model_load_s=0.0, session_wall_s=perf_counter() - session_start)
        write_json(session_path, session)
        return 0
    try:
        if sha256(root / config["checkpoint"]) != config["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint differs from the pinned official weight")
        commit = subprocess.check_output(["git", "-C", str(root / config["repository_dir"]), "rev-parse", "HEAD"], text=True).strip()
        if commit != config["commit"]:
            raise RuntimeError("Official repository is not at the pinned commit")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in the selected model environment")
        torch.set_num_threads(4)
        start = clock_start()
        module = importlib.import_module(f"src.models.{model}_tracker")
        tracker = getattr(module, ADAPTERS[model])(root, config)
        load_s = clock_end(start)
        session.update(model_load_s=load_s, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                       cuda=torch.version.cuda, checkpoint_sha256=config["checkpoint_sha256"])
        write_json(session_path, session)
        print(f"LOADED {model} {load_s:.3f}s", flush=True)
    except Exception:
        session.update(status="failed", error=traceback.format_exc(), session_wall_s=perf_counter() - session_start)
        write_json(session_path, session)
        raise
    failed = False
    for sample, expected, metadata in pending:
        directory = root / "outputs" / sample / model
        if directory.exists():
            archive = root / "outputs/.history" / session_id / sample / model
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(directory), str(archive))
        directory.mkdir(parents=True)
        log = directory / "inference.log"
        begin = perf_counter()
        report = {"status": "running", "run_id": run_id, "session_id": session_id, "model": model,
                  "sample_id": sample, "started_utc": datetime.now(timezone.utc).isoformat(), "provenance": expected}
        write_json(directory / "result.json", report)
        log.write_text(f"session={session_id}\nmodel={model}\nsample={sample}\ninitialization=first manual mask only\n")
        try:
            binary = first_mask(metadata["annotation"], (metadata["width"], metadata["height"]))
            result = tracker.track(Path(metadata["frame_dir"]), Path(metadata["annotation"]), binary, metadata)
            if len(result.masks) != metadata["frame_count"]:
                raise RuntimeError("Prediction frame count mismatch")
            start = perf_counter()
            (directory / "masks").mkdir()
            empty = []
            for index, mask in enumerate(result.masks):
                if mask.shape != binary.shape or mask.dtype != np.uint8 or not set(np.unique(mask)).issubset({0, 255}):
                    raise RuntimeError(f"Invalid binary output at frame {index}")
                if not np.any(mask):
                    empty.append(index)
                Image.fromarray(mask).save(directory / "masks" / f"{index:05d}.png")
            shutil.copyfile(metadata["annotation"], directory / "first_frame_gt.png")
            shutil.copyfile(directory / "masks/00000.png", directory / "first_frame_prediction.png")
            mask_save_s = perf_counter() - start
            start = perf_counter()
            with log.open("a") as stream:
                subprocess.run([str(root / ".envs/cutie/bin/python"), str(root / "scripts/export_result.py"),
                                "--video", sample, "--model", model], cwd=root, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
            visual_export_s = perf_counter() - start
            exported = json.loads((directory / "export.json").read_text())
            timing = {"session_id": session_id, "model_session_load_s": load_s,
                      "initialization_s": result.initialization_s, "propagation_s": result.propagation_s,
                      "tracking_s": result.initialization_s + result.propagation_s,
                      "mask_save_s": mask_save_s, "visual_export_s": visual_export_s,
                      "sample_total_s": perf_counter() - begin,
                      "cuda_synchronized": True, "loading_shared_with_other_samples_in_session": len(pending)}
            write_json(directory / "timings.json", timing)
            report.update(status="complete", frame_count=len(result.masks), width=metadata["width"],
                          height=metadata["height"], fps_numerator=metadata["fps_numerator"],
                          fps_denominator=metadata["fps_denominator"], empty_mask_frames=empty,
                          settings=result.settings, timings=timing, result_video_sha256=exported["result_sha256"],
                          gpu=session["gpu"], physical_gpu=session["physical_gpu"], torch=session["torch"])
            write_json(directory / "result.json", report)
            with log.open("a") as stream:
                stream.write(f"COMPLETE tracking_s={timing['tracking_s']:.6f}; empty_mask_frames={empty}\n")
            session["samples"].append({"sample": sample, "status": "complete", "tracking_s": timing["tracking_s"]})
            print(f"COMPLETE {model}/{sample} tracking={timing['tracking_s']:.3f}s export={visual_export_s:.3f}s empty={len(empty)}", flush=True)
        except Exception:
            failed = True
            error = traceback.format_exc()
            report.update(status="failed", error=error)
            write_json(directory / "result.json", report)
            with log.open("a") as stream:
                stream.write(error)
            session["samples"].append({"sample": sample, "status": "failed", "error": error})
            print(f"FAILED {model}/{sample}\n{error}", flush=True)
        write_json(session_path, session)
    session.update(status="failed" if failed else "complete", session_wall_s=perf_counter() - session_start)
    write_json(session_path, session)
    return 1 if failed else 0


def main(root):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(ADAPTERS), required=True)
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    return run(Path(root), args.model, args.videos, args.run_id, args.force)
