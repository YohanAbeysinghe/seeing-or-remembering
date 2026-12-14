from contextlib import contextmanager
from fractions import Fraction
from itertools import chain
from pathlib import Path

import cv2
import numpy as np


@contextmanager
def reader(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot decode {path}")
    try:
        yield cap
    finally:
        cap.release()


def decode(path):
    with reader(path) as cap:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
        if not frames or fps <= 0:
            raise ValueError(f"Empty video or invalid timebase: {path}")
        return frames, fps


def encode(path, frames, fps):
    path = Path(path)
    stream = iter(frames)
    first = next(stream)
    height, width = first.shape[:2]
    if height % 2 or width % 2:
        raise ValueError("MP4 requires even frame dimensions")
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise OSError(f"Cannot encode {path}")
    try:
        writer.write(first)
        for frame in stream:
            if frame.shape != first.shape:
                raise ValueError("Video frame dimensions changed")
            writer.write(frame)
    finally:
        writer.release()


def encode_lossless(path, frames, rate, time_base=None):
    import av

    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        raise ValueError(f"Cannot encode an empty video: {path}")
    rate = Fraction(rate).limit_denominator(1000000)
    time_base = time_base or 1 / rate
    with av.open(str(path), "w") as video:
        stream = video.add_stream("libx264rgb", rate=rate)
        stream.height, stream.width = first[1].shape[:2]
        stream.pix_fmt = "bgr24"
        stream.time_base = stream.codec_context.time_base = time_base
        stream.options = {"crf": "0", "preset": "veryfast", "bf": "0"}
        for pts, pixels in chain([first], frames):
            frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
            frame.pts = pts
            frame.time_base = time_base
            for packet in stream.encode(frame):
                video.mux(packet)
        for packet in stream.encode():
            video.mux(packet)


def render_native(source, destination, edit):
    import av

    with av.open(str(source)) as video:
        stream = video.streams.video[0]

        def frames():
            start = None
            for frame in video.decode(stream):
                if frame.pts is None or frame.time_base is None:
                    raise ValueError(f"Missing frame timestamp in {source}")
                position = frame.pts * frame.time_base
                start = position if start is None else start
                elapsed = position - start
                pixels = frame.to_ndarray(format="bgr24")
                yield round(elapsed / stream.time_base), edit(pixels, float(elapsed))

        encode_lossless(
            destination,
            frames(),
            stream.average_rate or stream.guessed_rate,
            stream.time_base,
        )


def sample(path, count, pixel_cap):
    with reader(path) as cap:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if total < 1 or fps <= 0:
            raise ValueError(f"Invalid video {path}")
        indices = np.rint(np.linspace(0, total - 1, count)).astype(int)
        frames = []
        previous = -1
        for index in indices:
            if index == previous:
                frames.append(frames[-1])
                continue
            if index != previous + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            previous = index
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Cannot read frame {index} of {path}")
            h, w = bgr.shape[:2]
            scale = min(1.0, (pixel_cap / (h * w)) ** 0.5)
            frame = cv2.resize(
                bgr,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return np.stack(frames), {
            "fps": fps,
            "total_num_frames": total,
            "frames_indices": indices.tolist(),
            "duration": total / fps,
        }
