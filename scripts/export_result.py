"""CPU-only export, using PyAV from the existing Cutie environment."""
import argparse
from pathlib import Path
from fractions import Fraction
import json
import sys
from time import perf_counter
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.video_data import cached_input
from src.utils.files import write_json, sha256
from src.visualization.render import overlay, encode_rgb_video


def export(sample, model):
    start = perf_counter()
    metadata = cached_input(ROOT, sample)
    directory = ROOT / "outputs" / sample / model
    frames = sorted(Path(metadata["frame_dir"]).glob("*.jpg"))
    masks = sorted((directory / "masks").glob("*.png"))
    if len(frames) != len(masks):
        raise RuntimeError("Export mask/frame count mismatch")
    (directory / "overlays").mkdir(exist_ok=True)

    def images():
        for index, (frame, mask) in enumerate(zip(frames, masks)):
            with Image.open(frame) as image:
                rgb = np.array(image.convert("RGB"))
            with Image.open(mask) as image:
                binary = np.array(image)
                if image.mode != "L" or binary.shape != rgb.shape[:2] or not set(np.unique(binary)).issubset({0, 255}):
                    raise RuntimeError(f"Invalid exported mask: {mask}")
            rendered = overlay(rgb, binary)
            Image.fromarray(rendered).save(directory / "overlays" / f"{index:05d}.jpg", quality=95, subsampling=0)
            yield rendered

    rate = Fraction(metadata["fps_numerator"], metadata["fps_denominator"])
    count = encode_rgb_video(directory / "result.mp4", images(), rate, (metadata["width"], metadata["height"]))
    if count != metadata["frame_count"]:
        raise RuntimeError("Incomplete visualization export")
    report = {"status": "complete", "frames": count, "fps": str(rate), "width": metadata["width"],
              "height": metadata["height"], "result_sha256": sha256(directory / "result.mp4"),
              "export_and_validation_s": perf_counter() - start}
    write_json(directory / "export.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--model", required=True, choices=["sam2", "cutie", "medsam2", "xmem"])
    args = parser.parse_args()
    export(args.video, args.model)
