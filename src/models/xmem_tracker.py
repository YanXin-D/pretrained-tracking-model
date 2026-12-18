"""XMem's official reader, label mapper, and Atkinson-Shiffrin memory inference."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import model.network as official_module
from model.network import XMem
from inference.inference_core import InferenceCore
from inference.data.video_reader import VideoReader
from inference.data.mask_mapper import MaskMapper

from src.models.base import TrackingResult, clock_start, clock_end, checked_binary


class XMemTracker:
    def __init__(self, root, config):
        root = Path(root)
        if not Path(official_module.__file__).resolve().is_relative_to(root / "third_party/xmem"):
            raise RuntimeError("Imported a different XMem installation")
        torch.hub.set_dir(str(root / "checkpoints/xmem/backbone_cache"))
        self.config = {"mem_every": 5, "deep_update_every": -1, "enable_long_term": True,
                       "enable_long_term_count_usage": False, "max_mid_term_frames": 10,
                       "min_mid_term_frames": 5, "max_long_term_elements": 10000,
                       "num_prototypes": 128, "top_k": 30}
        path = root / config["checkpoint"]
        self.network = XMem(self.config, str(path), map_location="cpu").cuda().eval()
        weights = torch.load(path, map_location="cpu", weights_only=True)
        for name, parameter in self.network.named_parameters():
            if name not in weights or weights[name].shape != parameter.shape:
                raise RuntimeError(f"Incomplete XMem pretrained parameter: {name}")

    def track(self, frame_dir, mask_path, first_mask, metadata):
        shape = (metadata["height"], metadata["width"])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            start = clock_start()
            processor = InferenceCore(self.network, config=dict(self.config))
            reader = VideoReader("input", str(frame_dir), str(mask_path.parent), size=480, use_all_mask=False)
            mapper = MaskMapper()

            def step(index):
                data = reader[index]
                mask, labels = None, None
                if index == 0:
                    if "mask" not in data or not np.array_equal(data["mask"] > 0, first_mask):
                        raise RuntimeError("XMem did not read the expected manual first mask")
                    mapped, labels = mapper.convert_mask(data["mask"])
                    mask = reader.resize_mask(torch.tensor(mapped, device="cuda").unsqueeze(0))[0]
                    processor.set_all_labels(list(mapper.remappings.values()))
                elif "mask" in data:
                    raise RuntimeError("XMem unexpectedly read a later annotation")
                probability = processor.step(data["rgb"].cuda(), mask, labels, end=index == len(reader) - 1)
                if data["info"]["need_resize"]:
                    probability = F.interpolate(probability.unsqueeze(1), tuple(data["info"]["shape"]),
                                                mode="bilinear", align_corners=False)[:, 0]
                if not torch.isfinite(probability).all():
                    raise RuntimeError(f"Non-finite XMem probability at {index}")
                indexed = torch.argmax(probability, dim=0).cpu().numpy().astype(np.uint8)
                return checked_binary(mapper.remap_index_mask(indexed) > 0, shape)

            masks = [step(0)]
            initialization_s = clock_end(start)
            start = clock_start()
            for index in range(1, len(reader)):
                masks.append(step(index))
            propagation_s = clock_end(start)
        return TrackingResult(masks, initialization_s, propagation_s,
                              {"precision": "float16", "reader_short_side": 480,
                               "long_term": True, "mem_every": 5, "deep_update_every": -1})
