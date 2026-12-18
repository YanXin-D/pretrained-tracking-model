"""Deterministic synthetic inputs for installation checks, never benchmark data."""
from pathlib import Path
import numpy as np
from PIL import Image


def prepare(root):
    root = Path(root)
    frames_dir = root / "synthetic_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    height, width = 255, 341
    y, x = np.mgrid[:height, :width]
    rng = np.random.default_rng(2026)
    frames = []
    for index in range(3):
        lesion = ((x - 165 - index * 3) / 38) ** 2 + ((y - 130) / 27) ** 2 < 1
        gray = np.clip(90 + rng.normal(0, 12, (height, width)) + lesion * 65, 0, 255).astype(np.uint8)
        filename = frames_dir / f"{index:05d}.jpg"
        Image.fromarray(np.repeat(gray[..., None], 3, axis=2)).save(filename, quality=95)
        frames.append(np.array(Image.open(filename).convert("RGB")))
    mask = (((x - 165) / 38) ** 2 + ((y - 130) / 27) ** 2 < 1)
    Image.fromarray(mask.astype(np.uint8) * 255).save(root / "synthetic_first_mask.png")
    return frames_dir, frames, mask


def save_mask(mask, destination, expected_shape):
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != expected_shape:
        raise RuntimeError(f"Output shape {mask.shape} does not match original {expected_shape}")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(destination)

