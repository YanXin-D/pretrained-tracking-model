"""Download an official checkpoint with checked HTTP ranges and atomic completion."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request


def download(url, destination, workers=16, expected_sha256=None, expected_sha256_prefix=None):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    request = urllib.request.Request(
        url, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"}
    )
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                match = re.fullmatch(r"bytes 0-0/(\d+)", response.headers.get("Content-Range", ""))
                if response.status != 206 or not match:
                    raise RuntimeError("Server did not honor the byte-range probe")
                total = int(match.group(1))
                etag = response.headers.get("ETag")
                if len(response.read()) != 1:
                    raise RuntimeError("Invalid range probe body")
            break
        except (OSError, RuntimeError):
            if attempt == 7:
                raise
            time.sleep(min(2**attempt, 10))
    parts = destination.with_name(destination.name + ".parts")
    parts.mkdir(exist_ok=True)
    metadata = {"url": url, "size": total, "etag": etag, "chunk_size": 8 * 1024**2}
    manifest = parts / "source.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        keys = ["url", "size", "chunk_size"] if (expected_sha256 or expected_sha256_prefix) else list(metadata)
        if any(previous.get(key) != metadata[key] for key in keys):
            raise RuntimeError("Existing partial download belongs to a different source")
    manifest.write_text(json.dumps(metadata, indent=2))
    chunk_size = metadata["chunk_size"]

    def fetch(start):
        end = min(start + chunk_size, total) - 1
        target = parts / f"{start:012d}.part"
        count = end - start + 1
        if target.exists() and target.stat().st_size == count:
            return count
        temporary = target.with_suffix(".tmp")
        for attempt in range(8):
            try:
                offset = temporary.stat().st_size if temporary.exists() else 0
                if offset == count:
                    temporary.replace(target)
                    return count
                if offset > count:
                    raise RuntimeError("Partial range exceeds expected size")
                resumed_start = start + offset
                req = urllib.request.Request(url, headers={
                    "Range": f"bytes={resumed_start}-{end}", "Accept-Encoding": "identity"
                })
                with urllib.request.urlopen(req, timeout=90) as response:
                    wanted = f"bytes {resumed_start}-{end}/{total}"
                    if response.status != 206 or response.headers.get("Content-Range") != wanted:
                        raise RuntimeError(f"Incorrect Content-Range for offset {start}")
                    if not (expected_sha256 or expected_sha256_prefix) and etag and response.headers.get("ETag") != etag:
                        raise RuntimeError("Remote checkpoint changed during download")
                    received = offset
                    with temporary.open("ab") as stream:
                        while block := response.read(256 * 1024):
                            stream.write(block)
                            received += len(block)
                    if received != count:
                        raise RuntimeError(f"Incomplete chunk at {start}: {received}/{count}")
                    temporary.replace(target)
                return count
            except (OSError, RuntimeError) as error:
                if attempt == 7:
                    raise RuntimeError(f"Chunk {start} failed: {type(error).__name__}: {error}") from error
                time.sleep(min(2**attempt, 10))

    starts = range(0, total, chunk_size)
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, start) for start in starts]
        for future in concurrent.futures.as_completed(futures):
            completed += future.result()
            print(f"{destination.name}: {completed}/{total} bytes", flush=True)
    temporary = destination.with_name(destination.name + ".assembling")
    digest = hashlib.sha256()
    with temporary.open("wb") as output:
        for start in starts:
            with (parts / f"{start:012d}.part").open("rb") as stream:
                while block := stream.read(1024**2):
                    output.write(block)
                    digest.update(block)
    checksum = digest.hexdigest()
    if temporary.stat().st_size != total or (expected_sha256 and checksum != expected_sha256):
        raise RuntimeError("Checkpoint size or SHA256 verification failed")
    if expected_sha256_prefix and not checksum.startswith(expected_sha256_prefix):
        raise RuntimeError("Checkpoint SHA256 does not match the publisher's filename hash prefix")
    temporary.replace(destination)
    destination.with_name(destination.name + ".download.json").write_text(json.dumps({
        **metadata, "sha256": checksum, "sha256_verified_against_publisher": bool(expected_sha256),
        "publisher_sha256_prefix": expected_sha256_prefix
    }, indent=2))
    for start in starts:
        (parts / f"{start:012d}.part").unlink()
    manifest.unlink()
    parts.rmdir()
    print(f"Complete: {destination} sha256={checksum}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--sha256")
    parser.add_argument("--sha256-prefix")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.sha256_prefix and not re.fullmatch(r"[0-9a-f]{8,64}", args.sha256_prefix):
        parser.error("--sha256-prefix must contain 8 to 64 lowercase hexadecimal characters")
    download(args.url, args.destination, args.workers, args.sha256, args.sha256_prefix)
