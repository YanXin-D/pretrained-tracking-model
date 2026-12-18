"""Check MedSAM2's own video predictor, weights, and mask initialization."""
import json
from pathlib import Path
import numpy as np
import torch
import sam2
from sam2.build_sam import build_sam2_video_predictor
from sam2.utils.misc import get_connected_components
from smoke_inputs import prepare, save_mask

root = Path(__file__).resolve().parents[1]
output = root / "logs/deployment/smoke/medsam2"
output.mkdir(parents=True, exist_ok=True)
frames_dir, frames, first_mask = prepare(output)
assert torch.cuda.is_available()
assert Path(sam2.__file__).resolve().is_relative_to(root / "third_party/medsam2"), "Imported the wrong sam2 package"
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    get_connected_components(torch.ones((1, 1, 16, 16), dtype=torch.uint8, device="cuda"))
    predictor = build_sam2_video_predictor(
        "configs/sam2.1_hiera_t512.yaml",
        str(root / "checkpoints/medsam2/MedSAM2_latest.pt"),
        device="cuda", apply_postprocessing=False,
    )
    state = predictor.init_state(str(frames_dir), offload_video_to_cpu=True)
    _, ids, logits = predictor.add_new_mask(state, frame_idx=0, obj_id=1, mask=first_mask)
    assert ids == [1] and torch.isfinite(logits).all()
    save_mask((logits[0, 0] > 0).cpu().numpy(), output / "initial_prediction.png", first_mask.shape)
    indices = []
    for index, ids, logits in predictor.propagate_in_video(state):
        assert ids == [1] and torch.isfinite(logits).all()
        save_mask((logits[0, 0] > 0).cpu().numpy(), output / "masks" / f"{index:05d}.png", first_mask.shape)
        indices.append(index)
assert indices == list(range(len(frames)))
report = {"status": "passed", "test": "synthetic installation smoke; not ultrasound validation",
          "torch": torch.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
          "gpu": torch.cuda.get_device_name(0), "sam2_import": sam2.__file__,
          "cuda_extension": "passed", "initialization": "frame 0 mask only", "frames": indices,
          "output_shape": list(first_mask.shape), "apply_postprocessing": False}
(output / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
