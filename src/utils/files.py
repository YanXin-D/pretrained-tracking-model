import hashlib
import json
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024**2):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def sample_ids(root):
    import re
    result = [p.stem for p in (Path(root) / "data/videos").glob("*.mp4")]
    return sorted(result, key=lambda s: [int(p) if p.isdecimal() else p for p in re.split(r"(\d+)", s)])
