"""Independently validate saved masks, source binding, timing arithmetic and MP4s."""
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".envs/cutie/bin/python"
if Path(sys.prefix).resolve() != (ROOT / ".envs/cutie").resolve():
    os.execv(str(PYTHON), [str(PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])
sys.path.insert(0, str(ROOT))

import json
from fractions import Fraction
import subprocess
import av
import numpy as np
from PIL import Image
import yaml
from src.utils.files import sha256, sample_ids, write_json


def validate_video(path, count, width, height, rate):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        assert stream.average_rate == rate, f"Wrong rate: {path}"
        assert stream.codec_context.name == "h264", f"Expected browser-compatible H.264: {path}"
        indices = []
        for index, frame in enumerate(container.decode(stream)):
            assert (frame.width, frame.height) == (width, height), f"Wrong video dimensions: {path}"
            assert frame.pts is not None and frame.pts * frame.time_base == index / rate, f"Wrong timeline: {path}"
            indices.append(index)
        assert indices == list(range(count)), f"Wrong frame count: {path}"


def main():
    models = ["sam2", "cutie", "medsam2", "xmem"]
    configs = yaml.safe_load((ROOT / "configs/models.yaml").read_text())["models"]
    for model in models:
        config = configs[model]
        assert sha256(ROOT / config["checkpoint"]) == config["checkpoint_sha256"]
        commit = subprocess.check_output(["git", "-C", str(ROOT / config["repository_dir"]), "rev-parse", "HEAD"], text=True).strip()
        assert commit == config["commit"]
    checked, mask_count, empty = [], 0, []
    samples = sample_ids(ROOT)
    for sample in samples:
        for model in models:
            directory = ROOT / "outputs" / sample / model
            report = json.loads((directory / "result.json").read_text())
            assert report["status"] == "complete"
            n, w, h = report["frame_count"], report["width"], report["height"]
            assert sha256(ROOT / "data/videos" / f"{sample}.mp4") == report["provenance"]["video_sha256"]
            first = ROOT / "data/annotations" / sample / "00000.png"
            assert sha256(first) == report["provenance"]["first_mask_sha256"]
            assert sha256(directory / "first_frame_gt.png") == sha256(first)
            assert sha256(directory / "first_frame_prediction.png") == sha256(directory / "masks/00000.png")
            assert sha256(directory / "result.mp4") == report["result_video_sha256"]
            assert report["provenance"]["checkpoint_sha256"] == configs[model]["checkpoint_sha256"]
            for name, digest in report["provenance"]["source_hashes"].items():
                assert sha256(ROOT / name) == digest, f"Changed inference code: {name}"
            expected = [f"{i:05d}.png" for i in range(n)]
            assert sorted(p.name for p in (directory / "masks").glob("*.png")) == expected
            assert sorted(p.name for p in (directory / "overlays").glob("*.jpg")) == [f"{i:05d}.jpg" for i in range(n)]
            empty_indices = []
            for index in range(n):
                with Image.open(directory / "masks" / f"{index:05d}.png") as image:
                    array = np.array(image)
                    assert image.mode == "L" and image.size == (w, h)
                    assert set(np.unique(array)).issubset({0, 255})
                    if not np.any(array):
                        empty_indices.append(index)
                with Image.open(directory / "overlays" / f"{index:05d}.jpg") as image:
                    image.load()
                    assert image.size == (w, h)
            assert empty_indices == report["empty_mask_frames"]
            t = json.loads((directory / "timings.json").read_text())
            assert t["cuda_synchronized"]
            assert abs(t["tracking_s"] - t["initialization_s"] - t["propagation_s"]) < 1e-8
            assert t["sample_total_s"] >= t["tracking_s"]
            validate_video(directory / "result.mp4", n, w, h,
                           Fraction(report["fps_numerator"], report["fps_denominator"]))
            mask_count += n
            checked.append({"sample_id": sample, "model": model, "frames": n, "status": "passed"})
            if empty_indices:
                empty.append({"sample_id": sample, "model": model, "frames": empty_indices})
        comparison = json.loads((ROOT / "outputs" / sample / "comparison.json").read_text())
        path = ROOT / "outputs" / sample / "comparison.mp4"
        assert sha256(path) == comparison["sha256"]
        validate_video(path, n, w * 2, h * 2, Fraction(report["fps_numerator"], report["fps_denominator"]))
        print(f"VERIFIED {sample}: four models + synchronized comparison", flush=True)
    result = {"status": "passed", "samples": len(samples), "model_results": len(checked),
              "prediction_mask_pngs": mask_count, "overlay_jpgs": mask_count,
              "single_model_videos": len(checked), "comparison_videos": len(samples),
              "checks": checked, "empty_predictions_for_manual_review": empty,
              "scope": "Artifact integrity, timeline, dimensions, first-mask provenance and timing; no accuracy metrics"}
    write_json(ROOT / "outputs/verification.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ["checks", "empty_predictions_for_manual_review"]}, indent=2))


if __name__ == "__main__":
    main()
