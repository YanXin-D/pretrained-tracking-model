"""Read saved predictions only; frame rendering never calls a tracker."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

from src.data.video_data import cached_input, input_paths
from src.utils.files import sample_ids
from src.visualization.render import MODEL_NAMES, overlay, labeled_panel


class ResultReader:
    def __init__(self, root):
        self.root = Path(root)

    def samples(self):
        return sample_ids(self.root)

    def clear(self):
        self.metadata.cache_clear()
        self.frame.cache_clear()

    @lru_cache(maxsize=64)
    def metadata(self, sample):
        try:
            return cached_input(self.root, sample)
        except FileNotFoundError:
            video, annotation = input_paths(self.root, sample)
            reader = cv2.VideoCapture(str(video))
            if not reader.isOpened():
                raise ValueError(f"无法读取视频：{sample}")
            metadata = {"sample_id": sample, "video": str(video), "annotation": str(annotation),
                        "width": int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)),
                        "height": int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                        "frame_count": int(reader.get(cv2.CAP_PROP_FRAME_COUNT)),
                        "fps_numerator": reader.get(cv2.CAP_PROP_FPS), "fps_denominator": 1}
            reader.release()
            return metadata

    @lru_cache(maxsize=96)
    def frame(self, sample, index):
        metadata = self.metadata(sample)
        if "frame_dir" in metadata:
            with Image.open(Path(metadata["frame_dir"]) / f"{index:05d}.jpg") as image:
                return np.array(image.convert("RGB"))
        reader = cv2.VideoCapture(metadata["video"])
        reader.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = reader.read()
        reader.release()
        if not ok:
            raise ValueError(f"无法读取第 {index} 帧")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def comparison(self, sample):
        path = self.root / "outputs" / sample / "comparison.mp4"
        return str(path) if path.exists() else None

    def render(self, sample, index, show_mask=True, alpha=0.45, show_gt=False, focus="sam2"):
        metadata = self.metadata(sample)
        index = max(0, min(metadata["frame_count"] - 1, int(index or 0)))
        original = self.frame(sample, index)
        panels, times, messages = {}, [], []
        for model, name in MODEL_NAMES.items():
            directory = self.root / "outputs" / sample / model
            path = directory / "result.json"
            record = json.loads(path.read_text()) if path.exists() else {}
            mask_path = directory / "masks" / f"{index:05d}.png"
            if record.get("status") != "complete" or not mask_path.exists():
                status = "推理失败" if record.get("status") == "failed" else "尚未推理 / 本帧结果缺失"
                panels[model] = labeled_panel(original, f"{name}: result unavailable")
                times.append([name, None, None, None, status])
                messages.append(f"{name}：{status}")
                continue
            with Image.open(mask_path) as image:
                mask = np.array(image)
            if mask.shape != original.shape[:2]:
                raise RuntimeError(f"{name} 的 Mask 与原始帧尺寸不一致")
            panels[model] = overlay(original, mask, float(alpha)) if show_mask else original.copy()
            timing = record["timings"]
            status = "本帧预测为空" if not np.any(mask) else "已完成"
            times.append([name, round(timing["tracking_s"], 3), round(timing["initialization_s"], 3),
                          round(timing["propagation_s"], 3), status])
            if not np.any(mask):
                messages.append(f"{name}：本帧预测为空")
        gt = None
        if show_gt:
            with Image.open(metadata["annotation"]) as image:
                mask = np.array(image)
            gt = overlay(self.frame(sample, 0), mask, float(alpha), color=(50, 255, 100))
        time_s = index * metadata["fps_denominator"] / metadata["fps_numerator"]
        info = f"**{sample} · 第 {index} / {metadata['frame_count'] - 1} 帧 · {time_s:.2f} 秒**"
        if messages:
            info += "\n\n" + "；".join(messages)
        return {"panels": panels, "zoom": panels[focus], "gt": gt, "times": times,
                "info": info, "index": index, "frame_count": metadata["frame_count"],
                "interval": metadata["fps_denominator"] / metadata["fps_numerator"]}
