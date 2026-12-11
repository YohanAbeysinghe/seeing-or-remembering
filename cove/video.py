from contextlib import contextmanager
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


def sample(path, count, pixel_cap):
    with reader(path) as cap:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if total < 1 or fps <= 0:
            raise ValueError(f"Invalid video {path}")
        indices = np.rint(np.linspace(0, total - 1, count)).astype(int)
        frames = []
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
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
