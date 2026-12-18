"""Cutie's native object memory and per-frame InferenceCore, without GUI prompts."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision.transforms.functional import to_tensor
from hydra import compose, initialize_config_dir
import cutie.model.cutie as official_module
from cutie.model.cutie import CUTIE
from cutie.inference.inference_core import InferenceCore
from cutie.inference.utils.args_utils import get_dataset_cfg

from src.models.base import TrackingResult, clock_start, clock_end, checked_binary


class CutieTracker:
    def __init__(self, root, config):
        root = Path(root)
        if not Path(official_module.__file__).resolve().is_relative_to(root / "third_party/cutie"):
            raise RuntimeError("Imported a different Cutie installation")
        with initialize_config_dir(version_base="1.3.2", config_dir=str(root / "third_party/cutie/cutie/config")):
            self.cfg = compose(config_name="eval_config", overrides=["dataset=generic", "max_internal_size=480",
                "weights=" + str(root / config["checkpoint"]),
                "++model.resnet_model_path=" + str(root / "checkpoints/cutie/backbones")])
        get_dataset_cfg(self.cfg)
        self.model = CUTIE(self.cfg).cuda().eval()
        weights = torch.load(root / config["checkpoint"], map_location="cpu", weights_only=True)
        for name, parameter in self.model.named_parameters():
            if name not in weights or parameter.shape != weights[name].shape:
                raise RuntimeError(f"Incomplete Cutie pretrained parameter: {name}")
        missing = set(self.model.state_dict()) - set(weights)
        if any(not name.endswith("num_batches_tracked") for name in missing):
            raise RuntimeError(f"Missing Cutie checkpoint buffers: {missing}")
        self.model.load_weights(weights)

    def track(self, frame_dir, mask_path, first_mask, metadata):
        paths = sorted(Path(frame_dir).glob("*.jpg"))
        shape = (metadata["height"], metadata["width"])

        def step(processor, index):
            with Image.open(paths[index]) as image:
                frame = to_tensor(image.convert("RGB")).cuda().float()
            if index == 0:
                probability = processor.step(frame, torch.from_numpy(first_mask.astype(np.uint8)).cuda(), objects=[1])
            else:
                probability = processor.step(frame, end=index == len(paths) - 1)
            if not torch.isfinite(probability).all():
                raise RuntimeError(f"Non-finite Cutie probability at {index}")
            mask = processor.output_prob_to_mask(probability)
            return checked_binary((mask == 1).cpu().numpy(), shape)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            start = clock_start()
            processor = InferenceCore(self.model, cfg=self.cfg)
            masks = [step(processor, 0)]
            initialization_s = clock_end(start)
            start = clock_start()
            for index in range(1, len(paths)):
                masks.append(step(processor, index))
            propagation_s = clock_end(start)
        return TrackingResult(masks, initialization_s, propagation_s,
                              {"precision": "float16", "max_internal_size": 480,
                               "dataset_configuration": "generic", "long_term": True,
                               "mem_every": self.cfg.mem_every})
