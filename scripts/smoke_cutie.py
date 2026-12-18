"""Check Cutie's official mask initialization and memory propagation independently."""
import json
from pathlib import Path
import torch
from torchvision.transforms.functional import to_tensor
from hydra import compose, initialize_config_dir
import cutie.model.cutie as cutie_module
from cutie.model.cutie import CUTIE
from cutie.inference.inference_core import InferenceCore
from cutie.inference.utils.args_utils import get_dataset_cfg
from smoke_inputs import prepare, save_mask

root = Path(__file__).resolve().parents[1]
output = root / "logs/deployment/smoke/cutie"
output.mkdir(parents=True, exist_ok=True)
_, frames, first_mask = prepare(output)
assert torch.cuda.is_available()
assert Path(cutie_module.__file__).resolve().is_relative_to(root / "third_party/cutie")
with initialize_config_dir(version_base="1.3.2", config_dir=str(root / "third_party/cutie/cutie/config")):
    cfg = compose(config_name="eval_config", overrides=["dataset=generic", "max_internal_size=128",
        "weights=" + str(root / "checkpoints/cutie/cutie-base-mega.pth"),
        "++model.resnet_model_path=" + str(root / "checkpoints/cutie/backbones")])
get_dataset_cfg(cfg)
model = CUTIE(cfg).cuda().eval()
weights = torch.load(cfg.weights, map_location="cpu", weights_only=True)
for name, parameter in model.named_parameters():
    assert name in weights and parameter.shape == weights[name].shape, f"Incomplete pretrained weight: {name}"
missing = set(model.state_dict()) - set(weights)
assert all(name.endswith("num_batches_tracked") for name in missing), f"Missing buffers: {missing}"
model.load_weights(weights)
processor = InferenceCore(model, cfg=cfg)
indices = []
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    for index, frame in enumerate(frames):
        image = to_tensor(frame).cuda().float()
        if index == 0:
            probability = processor.step(image, torch.from_numpy(first_mask.astype("uint8")).cuda(), objects=[1])
        else:
            probability = processor.step(image, end=index == len(frames) - 1)
        assert torch.isfinite(probability).all()
        prediction = processor.output_prob_to_mask(probability).cpu().numpy() == 1
        save_mask(prediction, output / "masks" / f"{index:05d}.png", first_mask.shape)
        indices.append(index)
assert indices == [0, 1, 2]
report = {"status": "passed", "test": "synthetic installation smoke; not ultrasound validation",
          "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
          "source": cutie_module.__file__, "initialization": "frame 0 mask only",
          "api": "InferenceCore.step", "frames": indices, "output_shape": list(first_mask.shape),
          "max_internal_size_for_smoke": 128, "pretrained_parameters_complete": True}
(output / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
