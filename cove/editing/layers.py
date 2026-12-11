"""Foreground compositing follows Video-Contamination/qwen_batch_edit.py."""

from pathlib import Path

import cv2

from cove.editing.add_object import composite


def read_frame(path, flag):
    frame = cv2.imread(str(path), flag)
    if frame is None:
        raise ValueError(f"Cannot read layer {path}")
    return frame


def render_layers(background, foreground=None, edited=None):
    paths = sorted(Path(background).glob("*.png"))
    if not paths:
        raise ValueError(f"No recovered background frames in {background}")
    if foreground is not None:
        for folder in (foreground, edited):
            if [p.name for p in sorted(Path(folder).glob("*.png"))] != [
                p.name for p in paths
            ]:
                raise ValueError(f"Layer frame IDs differ in {folder}")
    for path in paths:
        bg = read_frame(path, cv2.IMREAD_COLOR)
        if foreground is None:
            yield bg
        else:
            fg = read_frame(Path(foreground) / path.name, cv2.IMREAD_UNCHANGED)
            if fg.shape[-1] != 4:
                raise ValueError(f"Expected original foreground RGBA in {foreground}")
            rgb = read_frame(Path(edited) / path.name, cv2.IMREAD_COLOR)
            yield composite(bg, rgb, fg[:, :, 3].astype("float32") / 255)
