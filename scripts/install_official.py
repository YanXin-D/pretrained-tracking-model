"""Install reviewed official source after its environment has been locked and synced."""
import argparse
import datetime
import os
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", choices=["sam2", "cutie", "medsam2", "xmem"])
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
python = root / ".envs" / args.model / "bin/python"
assert (root / "envs/locks" / f"{args.model}.txt").exists(), "Resolve and lock dependencies first"
environment = os.environ.copy()
environment.pop("PYTHONPATH", None)
environment["PYTHONNOUSERSITE"] = "1"
environment["UV_CACHE_DIR"] = str(root / ".cache/uv")
environment["UV_NO_INDEX"] = "1"
if args.model in ("sam2", "medsam2"):
    environment.update(CUDA_HOME=str(root / ".tools/cuda-12.4"),
                       TORCH_CUDA_ARCH_LIST="8.9", MAX_JOBS="4", SAM2_BUILD_ALLOW_ERRORS="0")
    includes = sorted((root / ".envs" / args.model).glob("lib/python*/site-packages/nvidia/*/include"))
    environment["CPATH"] = ":".join(str(p) for p in includes)
if args.model == "xmem":
    # Upstream provides scripts and importable source, without setup.py/pyproject.toml.
    source = root / "third_party/xmem"
    assert not (source / "setup.py").exists() and not (source / "pyproject.toml").exists()
    site_packages = Path(subprocess.check_output(
        [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
    ).strip())
    assert site_packages.resolve().is_relative_to(root / ".envs/xmem")
    path_file = site_packages / "_lesion_xmem_official_source.pth"
    content = str(source) + "\n"
    if path_file.exists() and path_file.read_text() != content:
        raise RuntimeError("An existing XMem source registration points elsewhere")
    path_file.write_text(content)
    print(f"Registered pinned official XMem source only in {path_file}")
    raise SystemExit(0)
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
log = root / "logs/deployment" / f"{args.model}_official_install_{stamp}.log"
command = [str(root / ".tools/python/bin/uv"), "pip", "install", "--python", str(python),
           "--no-deps", "--no-build-isolation", "-e", str(root / "third_party" / args.model)]
with log.open("w") as stream:
    result = subprocess.run(command, cwd=root, env=environment, stdout=stream, stderr=subprocess.STDOUT)
print(f"exit={result.returncode} log={log}", flush=True)
raise SystemExit(result.returncode)
