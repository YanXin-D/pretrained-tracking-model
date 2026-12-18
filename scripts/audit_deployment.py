"""Read-only audit of all four installations and the preserved base environment."""
import datetime
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import subprocess
import sys
from PIL import Image

root = Path(__file__).resolve().parents[1]
logs = root / "logs/deployment"
before = json.loads((logs / "base_environment_before.json").read_text())
after = {"timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "executable": sys.executable, "python": sys.version,
         "packages": sorted([{"name": d.metadata.get("Name", ""), "version": d.version}
                             for d in metadata.distributions()], key=lambda d: d["name"].lower())}
(logs / "base_environment_after.json").write_text(json.dumps(after, indent=2))
result = {"base_environment_unchanged": all(before[k] == after[k] for k in ["packages", "executable", "python"]),
          "core_source_unchanged": True, "official_working_tree_changes": {},
          "generated_artifact_changes": {}, "models": {}}
errors = []
if not result["base_environment_unchanged"]:
    errors.append("Base Python environment differs from its pre-installation snapshot")
for model in ["sam2", "cutie", "medsam2", "xmem"]:
    repo = root / "third_party" / model
    changes = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
    changed_names = subprocess.check_output(["git", "-C", str(repo), "diff", "--name-only", "HEAD"], text=True).splitlines()
    result["official_working_tree_changes"][model] = changes
    # MedSAM2 commits a prebuilt _C.so. Its official editable build recompiles this
    # tracked binary for local PyTorch/CUDA; do not mistake it for a source edit.
    allowed_artifacts = {"sam2/_C.so"} if model == "medsam2" else set()
    unexpected = set(changed_names) - allowed_artifacts
    if unexpected or any(line.startswith("??") for line in changes.splitlines()):
        result["core_source_unchanged"] = False
        errors.append(f"Unexpected upstream source changes in {model}: {changes}")
    for name in set(changed_names) & allowed_artifacts:
        result["generated_artifact_changes"][f"{model}/{name}"] = hashlib.sha256((repo / name).read_bytes()).hexdigest()
    record_path = logs / f"{model}_deployment.json"
    record = json.loads(record_path.read_text())
    record["repository"]["working_tree_changes"] = changes
    record_path.write_text(json.dumps(record, indent=2))
    report = json.loads((root / record["smoke_report"]).read_text())
    assert report["status"] == "passed" and report["frames"] == [0, 1, 2]
    for index in report["frames"]:
        path = logs / "smoke" / model / "masks" / f"{index:05d}.png"
        with Image.open(path) as mask:
            assert mask.mode == "L" and list(mask.size[::-1]) == report["output_shape"]
            assert set(mask.getdata()).issubset({0, 255})
    lock = root / record["dependency_lock"]["file"]
    assert hashlib.sha256(lock.read_bytes()).hexdigest() == record["dependency_lock"]["sha256"]
    current = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert current == record["repository"]["commit"]
    result["models"][model] = {"status": record["status"], "python": record["python"].split()[0],
                               "checkpoint": record["checkpoint"]["filename"], "commit": current,
                               "mask_files_valid": True}
result["errors"] = errors
(logs / "final_audit.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
raise SystemExit(1 if errors else 0)
