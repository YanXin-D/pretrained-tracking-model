from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont


MODEL_NAMES = {"sam2": "SAM 2.1 Large", "cutie": "Cutie", "medsam2": "MedSAM2", "xmem": "XMem"}


def overlay(image, mask, alpha=0.45, color=(255, 65, 65)):
    result = np.asarray(image, dtype=np.uint8).copy()
    selected = np.asarray(mask) > 0
    if selected.any():
        result[selected] = np.round((1 - alpha) * result[selected] + alpha * np.array(color)).astype(np.uint8)
        contours, _ = cv2.findContours(selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, color, 1)
    return result


def labeled_panel(image, text):
    image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    draw.rectangle((0, 0, image.width, 30), fill=(12, 16, 24))
    draw.text((8, 4), text, fill="white", font=font)
    return np.asarray(image)


def encode_rgb_video(path, images, fps, size):
    import av
    from fractions import Fraction
    rate = Fraction(fps)
    width, height = size
    if width % 2 or height % 2:
        raise ValueError("Refusing to crop odd-resolution video for yuv420p")
    count = 0
    with av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=rate)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        stream.codec_context.thread_count = 2
        for count, image in enumerate(images, start=1):
            if np.asarray(image).shape != (height, width, 3):
                raise ValueError("Export image dimensions differ from source")
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
            frame.pts, frame.time_base = count - 1, 1 / rate
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != rate:
            raise RuntimeError("Export frame rate changed")
        checked = 0
        for index, frame in enumerate(container.decode(stream)):
            if frame.width != width or frame.height != height or frame.pts * frame.time_base != index / rate:
                raise RuntimeError("Export resolution or timeline mismatch")
            checked += 1
    if not count or checked != count:
        raise RuntimeError("Export lost frames")
    return checked
