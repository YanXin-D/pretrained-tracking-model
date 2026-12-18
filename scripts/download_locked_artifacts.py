"""Materialize exact, hash-verified artifacts from a platform-specific pylock."""
import argparse
import concurrent.futures
import hashlib
from pathlib import Path
import shutil
import urllib.parse

try:
    import tomllib
except ImportError:
    from pip._vendor import tomli as tomllib

from download_checkpoint import download


def materialize(lock, destination):
    data = tomllib.loads(Path(lock).read_text())
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    def fetch(package):
        artifact = package.get("wheels", [package.get("sdist") or package.get("archive")])[0]
        if not artifact:
            raise RuntimeError(f"No distributable artifact for {package['name']}")
        local = (Path(lock).resolve().parent / artifact["path"]).resolve() if "path" in artifact else None
        url = artifact.get("url", local.as_uri() if local else None)
        filename = urllib.parse.unquote(urllib.parse.urlparse(url).path.rsplit("/", 1)[1])
        target = destination / filename
        expected = artifact["hashes"]["sha256"]
        if target.exists():
            hasher = hashlib.sha256()
            with target.open("rb") as stream:
                while block := stream.read(1024**2):
                    hasher.update(block)
            digest = hasher.hexdigest()
            if digest != expected:
                raise RuntimeError(f"Existing artifact has wrong hash: {target}")
            print(f"Cached: {filename}", flush=True)
            return
        if local:
            if hashlib.sha256(local.read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Local source artifact has wrong hash: {local}")
            shutil.copyfile(local, target)
            return
        print(f"Fetching: {filename}", flush=True)
        download(url, target, workers=16 if artifact.get("size", 10**9) > 100 * 1024**2 else 4,
                 expected_sha256=expected)

    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(fetch, p): p["name"] for p in data["packages"]}
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as error:
                errors.append(f"{futures[future]}: {error}")
                print(f"FAILED: {errors[-1]}", flush=True)
    if errors:
        raise RuntimeError("\n".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock")
    parser.add_argument("destination")
    args = parser.parse_args()
    materialize(args.lock, args.destination)
