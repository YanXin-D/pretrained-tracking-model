"""Import numeric frame groups as videos, with one first-mask sample per lesion."""
import argparse
from collections import defaultdict
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from zoneinfo import ZoneInfo

import av
import numpy as np
from PIL import Image


def checksum(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024**2):
            digest.update(block)
    return digest.hexdigest()


def numbered_files(directory):
    files = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".png"]
    if not files or any(not p.stem.isdecimal() for p in files):
        raise ValueError(f"Expected numbered PNG files: {directory}")
    files.sort(key=lambda p: int(p.stem))
    indices = [int(p.stem) for p in files]
    if indices != list(range(indices[0], indices[0] + len(indices))):
        raise ValueError(f"Duplicate or non-contiguous frame indices: {directory}")
    return files


def check_first_mask(path, size):
    with Image.open(path) as image:
        mask = np.asarray(image)
        if image.mode != "L" or image.size != size:
            raise ValueError(f"Mask mode/size mismatch: {path}")
        if not set(np.unique(mask)).issubset({0, 255}) or not np.any(mask == 255):
            raise ValueError(f"Expected nonempty binary 0/255 first mask: {path}")


def encode_and_check(frames, destination, fps):
    with Image.open(frames[0]) as image:
        width, height = image.size
    if width % 2 or height % 2:
        raise ValueError("H.264 yuv420p requires even dimensions; refusing to resize/crop")
    time_base = 1 / fps
    with av.open(str(destination), mode="w", format="mp4", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        stream.time_base = time_base
        stream.codec_context.thread_count = 2
        stream.options = {"crf": "12", "preset": "medium"}
        for index, path in enumerate(frames):
            with Image.open(path) as image:
                if image.size != (width, height):
                    raise ValueError(f"Frame dimensions changed: {path}")
                frame = av.VideoFrame.from_image(image.convert("RGB"))
            frame.pts, frame.time_base = index, time_base
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(destination)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != fps:
            raise RuntimeError(f"Encoded frame rate mismatch: {destination}")
        count = 0
        for index, frame in enumerate(container.decode(stream)):
            if (frame.width, frame.height) != (width, height):
                raise RuntimeError("Decoded frame dimensions do not match source")
            if frame.pts is None or frame.pts * frame.time_base != index / fps:
                raise RuntimeError(f"Unexpected timestamp at frame {index}")
            count += 1
        if count != len(frames):
            raise RuntimeError(f"Frame count mismatch: {count}/{len(frames)}")
    return {"width": width, "height": height, "frame_count": count,
            "fps": str(fps), "codec": "h264", "pixel_format": "yuv420p",
            "encoding": "libx264 CRF 12, medium; lossy RGB-to-YUV420 encoding",
            "decoded_frame_count_and_timestamps_verified": True}


def import_data(source, project, fps):
    image_root, mask_root = source / "images/FNH", source / "masks"
    images = {p.name: numbered_files(p) for p in image_root.iterdir() if p.is_dir() and p.name.isdecimal()}
    if not images:
        raise ValueError(f"No numeric frame groups in {image_root}")
    lesions, ignored = defaultdict(list), []
    for directory in sorted(mask_root.iterdir()):
        if not directory.is_dir():
            continue
        match = re.fullmatch(r"sysu-fnh-ceus-(\d+)__(lesion|vessel)(\d+)__.+", directory.name)
        if not match:
            raise ValueError(f"Unrecognized annotation group: {directory}")
        group, kind, number = match.groups()
        if kind != "lesion":
            ignored.append(str(directory))
            continue
        if group not in images:
            raise ValueError(f"No corresponding source images: {directory}")
        mask_files = numbered_files(directory)  # List filenames; read only mask_files[0].
        if len(mask_files) != len(images[group]) or int(mask_files[0].stem) != 0:
            raise ValueError(f"Annotation sequence does not match image sequence: {directory}")
        sample_id = f"{group}_lesion{int(number)}"
        with Image.open(images[group][0]) as image:
            check_first_mask(mask_files[0], image.size)
        lesions[group].append({"sample_id": sample_id, "source_first_mask": str(mask_files[0]),
                               "source_first_mask_sha256": checksum(mask_files[0])})
    for group in images:
        if not lesions[group]:
            raise ValueError(f"No lesion first mask for group {group}")
    samples = [sample for group in lesions.values() for sample in group]
    if len({s["sample_id"] for s in samples}) != len(samples):
        raise ValueError("Duplicate lesion sample IDs")
    for sample in samples:
        for path in [project / "data/videos" / f"{sample['sample_id']}.mp4",
                     project / "data/annotations" / sample["sample_id"] / "00000.png"]:
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite existing input: {path}")
    manifest_path = project / "data/import_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite prior import manifest: {manifest_path}")
    manifest = {"status": "running", "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                "source_root": str(source), "policy": "one sample per lesion; vessel excluded",
                "fps": str(fps), "fps_source": "user_selected_reconstruction_playback_rate",
                "original_acquisition_fps": None,
                "frame_mapping": "image ordinal 0 (000001.png) -> video frame 0 -> mask 0000000.png",
                "ignored_annotation_groups": ignored, "groups": [], "samples": []}

    def save_manifest():
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        temporary.replace(manifest_path)

    save_manifest()
    try:
        (project / "data/.staging").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="frame-import-", dir=project / "data/.staging") as temporary:
            temporary = Path(temporary)
            for group in sorted(images, key=int):
                frames = images[group]
                frame_records = [{"source_name": p.name, "sha256": checksum(p)} for p in frames]
                sequence_hash = hashlib.sha256(json.dumps(frame_records, sort_keys=True).encode()).hexdigest()
                staged_video = temporary / f"{group}.mp4"
                video_info = encode_and_check(frames, staged_video, fps)
                video_hash = checksum(staged_video)
                manifest["groups"].append({"numeric_id": group, "source_frames": frame_records,
                                           "sequence_sha256": sequence_hash, **video_info})
                for item in sorted(lesions[group], key=lambda s: int(s["sample_id"].split("lesion")[1])):
                    sample_id = item["sample_id"]
                    video = project / "data/videos" / f"{sample_id}.mp4"
                    annotation = project / "data/annotations" / sample_id / "00000.png"
                    video.parent.mkdir(parents=True, exist_ok=True)
                    annotation.parent.mkdir(parents=True, exist_ok=True)
                    staged_mask = temporary / f"{sample_id}.png"
                    shutil.copyfile(item["source_first_mask"], staged_mask)
                    if checksum(staged_mask) != item["source_first_mask_sha256"]:
                        raise RuntimeError("First-mask copy checksum mismatch")
                    # Atomic no-overwrite publication; lesions from one sequence share video bytes.
                    os.link(staged_video, video)
                    os.link(staged_mask, annotation)
                    manifest["samples"].append({**item, "source_numeric_id": group,
                        "video": str(video.relative_to(project)), "annotation": str(annotation.relative_to(project)),
                        "video_sha256": video_hash, **video_info})
                print(f"Imported group {group}: {len(frames)} frames, {len(lesions[group])} lesion sample(s)", flush=True)
                save_manifest()
            # Verify that original images and copied first masks stayed unchanged.
            for item in manifest["groups"]:
                for frame in item["source_frames"]:
                    if checksum(image_root / item["numeric_id"] / frame["source_name"]) != frame["sha256"]:
                        raise RuntimeError("Source frame changed during import")
            for sample in manifest["samples"]:
                if checksum(sample["source_first_mask"]) != sample["source_first_mask_sha256"]:
                    raise RuntimeError("Source first mask changed during import")
        duplicate_sequences = defaultdict(list)
        for group in manifest["groups"]:
            duplicate_sequences[group["sequence_sha256"]].append(group["numeric_id"])
        manifest.update(status="complete", source_group_count=len(images), sample_count=len(samples),
                        source_frame_count=sum(len(frames) for frames in images.values()),
                        duplicate_source_sequences=[ids for ids in duplicate_sequences.values() if len(ids) > 1],
                        source_files_unchanged=True)
        save_manifest()
        print(f"Completed: {len(images)} source groups -> {len(samples)} samples; manifest={manifest_path}")
    except Exception as error:
        manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
        save_manifest()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--fps", type=Fraction, required=True, help="User-selected playback rate, not inferred acquisition FPS")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")
    import_data(args.source_root.resolve(), Path(__file__).resolve().parents[1], args.fps)
