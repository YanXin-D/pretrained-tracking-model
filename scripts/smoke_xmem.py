"""Check XMem with its official reader, label mapper, and memory inference core."""
import json
from pathlib import Path
import shutil
import torch
import torch.nn.functional as F
import model.network as xmem_module
from model.network import XMem
from inference.inference_core import InferenceCore
from inference.data.video_reader import VideoReader
from inference.data.mask_mapper import MaskMapper
from smoke_inputs import prepare, save_mask

root = Path(__file__).resolve().parents[1]
output = root / "logs/deployment/smoke/xmem"
output.mkdir(parents=True, exist_ok=True)
frames_dir, frames, first_mask = prepare(output)
annotations = output / "annotations"
annotations.mkdir(exist_ok=True)
shutil.copyfile(output / "synthetic_first_mask.png", annotations / "00000.png")
assert torch.cuda.is_available()
assert Path(xmem_module.__file__).resolve().is_relative_to(root / "third_party/xmem")
torch.hub.set_dir(str(root / "checkpoints/xmem/backbone_cache"))
config = {"mem_every": 5, "deep_update_every": -1, "enable_long_term": True,
          "enable_long_term_count_usage": False, "max_mid_term_frames": 10,
          "min_mid_term_frames": 5, "max_long_term_elements": 10000,
          "num_prototypes": 128, "top_k": 30}
checkpoint = root / "checkpoints/xmem/XMem.pth"
network = XMem(config, str(checkpoint), map_location="cpu").cuda().eval()
weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
for name, parameter in network.named_parameters():
    assert name in weights and weights[name].shape == parameter.shape, f"Incomplete pretrained weight: {name}"
processor = InferenceCore(network, config=config)
reader = VideoReader("synthetic", str(frames_dir), str(annotations), size=128, use_all_mask=False)
mapper = MaskMapper()
indices = []
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
    for index in range(len(reader)):
        data = reader[index]
        mask = data.get("mask")
        labels = None
        if index == 0:
            assert mask is not None
            mapped_mask, labels = mapper.convert_mask(mask)
            mask = torch.tensor(mapped_mask, device="cuda")
            mask = reader.resize_mask(mask.unsqueeze(0))[0]
            processor.set_all_labels(list(mapper.remappings.values()))
        else:
            assert mask is None, "Later-frame annotation was unexpectedly read"
        probability = processor.step(data["rgb"].cuda(), mask, labels, end=index == len(reader) - 1)
        probability = F.interpolate(probability.unsqueeze(1), tuple(data["info"]["shape"]),
                                    mode="bilinear", align_corners=False)[:, 0]
        assert torch.isfinite(probability).all()
        indexed = torch.argmax(probability, dim=0).cpu().numpy().astype("uint8")
        prediction = mapper.remap_index_mask(indexed) > 0
        save_mask(prediction, output / "masks" / f"{index:05d}.png", first_mask.shape)
        indices.append(index)
assert indices == [0, 1, 2]
report = {"status": "passed", "test": "synthetic installation smoke; not ultrasound validation",
          "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
          "source": xmem_module.__file__, "initialization": "frame 0 mask only",
          "api": "InferenceCore.set_all_labels + step", "frames": indices,
          "output_shape": list(first_mask.shape), "reader_short_side_for_smoke": 128,
          "pretrained_parameters_complete": True}
(output / "report.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
