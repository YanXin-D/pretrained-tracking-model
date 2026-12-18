"""MedSAM2's own checkpoint, 512 configuration and native video predictor."""
from pathlib import Path
import torch
import sam2
from sam2.build_sam import build_sam2_video_predictor

from src.models.base import TrackingResult, clock_start, clock_end, checked_binary


class MedSAM2Tracker:
    def __init__(self, root, config):
        root = Path(root)
        if not Path(sam2.__file__).resolve().is_relative_to(root / "third_party/medsam2"):
            raise RuntimeError("MedSAM2 imported Meta's sam2 package instead of its own fork")
        self.predictor = build_sam2_video_predictor(
            config["configuration"], str(root / config["checkpoint"]),
            device="cuda", apply_postprocessing=False,
        )

    def track(self, frame_dir, mask_path, first_mask, metadata):
        shape = (metadata["height"], metadata["width"])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            start = clock_start()
            state = self.predictor.init_state(str(frame_dir), offload_video_to_cpu=True,
                                              offload_state_to_cpu=False, async_loading_frames=False)
            _, objects, scores = self.predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=first_mask)
            if objects != [1] or not torch.isfinite(scores).all():
                raise RuntimeError("Invalid MedSAM2 first-mask initialization")
            initialization_s = clock_end(start)
            start = clock_start()
            masks, indices = [], []
            for index, objects, scores in self.predictor.propagate_in_video(state):
                if objects != [1] or not torch.isfinite(scores).all():
                    raise RuntimeError(f"Invalid MedSAM2 output at frame {index}")
                masks.append(checked_binary((scores[0, 0] > 0).cpu().numpy(), shape))
                indices.append(index)
            propagation_s = clock_end(start)
            if indices != list(range(metadata["frame_count"])):
                raise RuntimeError("MedSAM2 omitted or reordered frames")
        return TrackingResult(masks, initialization_s, propagation_s,
                              {"precision": "bfloat16", "image_size": 512,
                               "offload_video_to_cpu": True, "postprocessing": False})
