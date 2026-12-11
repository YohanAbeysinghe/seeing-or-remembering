"""Mask and contrast localization adapted from the ViTeX batch editor."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

PREPARED_FILES = (
    "edit_plan.json",
    "anchor_original.png",
    "anchor_mask.png",
    "anchor_tracking_mask.png",
    "anchor_context_crop.png",
    "anchor_context_mask.png",
)


def atomic_write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def stage_complete(directory: Path, filenames: Sequence[str]) -> bool:
    return directory.is_dir() and all(
        (directory / name).is_file() for name in filenames
    )


def threshold_mask(mask_frame: Any) -> Any:
    import cv2
    import numpy as np

    gray = cv2.cvtColor(mask_frame, cv2.COLOR_BGR2GRAY)
    return np.where(gray >= 128, 255, 0).astype(np.uint8)


def mask_bbox(mask: Any) -> tuple[int, int, int, int]:
    import cv2

    coordinates = cv2.findNonZero(mask)
    if coordinates is None:
        raise ValueError("Mask frame is empty")
    x, y, width, height = cv2.boundingRect(coordinates)
    return x, y, x + width, y + height


def expand_bbox(
    box: Sequence[int], horizontal: int, vertical: int, width: int, height: int
) -> tuple[int, int, int, int]:
    return (
        max(0, int(box[0]) - horizontal),
        max(0, int(box[1]) - vertical),
        min(width, int(box[2]) + horizontal),
        min(height, int(box[3]) + vertical),
    )


def contextual_crop(
    box: Sequence[int], width: int, height: int
) -> tuple[int, int, int, int]:
    box_width = int(box[2]) - int(box[0])
    box_height = int(box[3]) - int(box[1])
    desired_width = min(width, max(512, round(box_width * 1.6)))
    desired_height = min(height, max(256, round(box_height * 4.0)))
    center_x = (int(box[0]) + int(box[2])) / 2
    center_y = (int(box[1]) + int(box[3])) / 2
    left = min(max(0, round(center_x - desired_width / 2)), width - desired_width)
    top = min(max(0, round(center_y - desired_height / 2)), height - desired_height)
    return left, top, left + desired_width, top + desired_height


def refine_text_bbox(frame: Any, tracking_mask: Any) -> tuple[int, int, int, int]:
    """Find the central high-contrast text line inside a generously dilated mask."""
    import cv2
    import numpy as np

    height, width = tracking_mask.shape
    raw_box = mask_bbox(tracking_mask)
    raw_width = raw_box[2] - raw_box[0]
    raw_height = raw_box[3] - raw_box[1]
    ring_box = expand_bbox(
        raw_box,
        max(8, round(raw_width * 0.08)),
        max(8, round(raw_height * 0.18)),
        width,
        height,
    )
    rx1, ry1, rx2, ry2 = ring_box
    roi = frame[ry1:ry2, rx1:rx2]
    roi_mask = tracking_mask[ry1:ry2, rx1:rx2] > 0
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring_pixels = lab[~roi_mask]
    if len(ring_pixels) < 32:
        raise ValueError("Not enough background pixels around the ViTeX mask")
    background = np.median(ring_pixels, axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    masked_distance = distance[roi_mask]
    if len(masked_distance) < 16:
        raise ValueError("ViTeX tracking mask is too small")
    threshold, _ = cv2.threshold(
        np.clip(masked_distance, 0, 255).astype(np.uint8),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    ink = ((distance >= max(12.0, float(threshold))) & roi_mask).astype(np.uint8)
    ink = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8), iterations=1
    )
    y1_local = raw_box[1] - ry1
    y2_local = raw_box[3] - ry1
    row_energy = ink.sum(axis=1).astype(np.float32)
    row_energy = cv2.GaussianBlur(row_energy[:, None], (1, 7), 0).reshape(-1)
    active = row_energy >= max(2.0, float(row_energy.max()) * 0.10)
    active[: max(0, y1_local)] = False
    active[min(len(active), y2_local) :] = False
    active = (
        cv2.morphologyEx(
            active.astype(np.uint8)[:, None],
            cv2.MORPH_CLOSE,
            np.ones((5, 1), dtype=np.uint8),
        ).reshape(-1)
        > 0
    )
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, enabled in enumerate(active):
        if enabled and start is None:
            start = index
        elif not enabled and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(active)))
    if not runs:
        raise ValueError("Could not identify a contrast-supported text row")
    raw_center_y = ((raw_box[1] + raw_box[3]) / 2.0) - ry1
    selected_y1, selected_y2 = min(
        runs,
        key=lambda run: (
            abs(((run[0] + run[1]) / 2.0) - raw_center_y),
            -(run[1] - run[0]),
        ),
    )
    band_ink = ink[selected_y1:selected_y2]
    band_y, band_x = np.nonzero(band_ink)
    if len(band_x) < 12:
        raise ValueError("Selected text row has too few contrast pixels")
    glyph_x1 = int(band_x.min()) + rx1
    glyph_x2 = int(band_x.max()) + rx1 + 1
    glyph_y1 = int(band_y.min()) + selected_y1 + ry1
    glyph_y2 = int(band_y.max()) + selected_y1 + ry1 + 1
    glyph_height = glyph_y2 - glyph_y1
    vertical_padding = max(2, round(glyph_height * 0.12))
    horizontal_padding = max(2, round(glyph_height * 0.08))
    refined = expand_bbox(
        (glyph_x1, glyph_y1, glyph_x2, glyph_y2),
        horizontal_padding,
        vertical_padding,
        width,
        height,
    )
    # A failed contrast estimate must not silently select most of the broad mask.
    if refined[3] - refined[1] > raw_height * 0.72:
        raise ValueError("Contrast-supported text row is implausibly tall")
    return refined


def prepare_anchor(
    record: Mapping[str, Any],
    prepared_dir: Path,
    mask_padding_ratio: float,
    anytext2_root: Path,
) -> dict[str, Any]:
    import cv2
    import numpy as np
    from PIL import ImageFont

    if stage_complete(prepared_dir, PREPARED_FILES):
        return json.loads((prepared_dir / "edit_plan.json").read_text(encoding="utf-8"))
    if prepared_dir.exists():
        raise ValueError(f"Incomplete preparation directory: {prepared_dir}")
    video_path = Path(str(record["video_path"])).resolve()
    mask_video_path = Path(str(record["mask_video_path"])).resolve()
    video_capture = cv2.VideoCapture(str(video_path))
    mask_capture = cv2.VideoCapture(str(mask_video_path))
    ok_video, anchor_frame = video_capture.read()
    ok_mask, tracking_frame = mask_capture.read()
    properties = {
        "frame_count": int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(video_capture.get(cv2.CAP_PROP_FPS)),
    }
    mask_properties = {
        "frame_count": int(mask_capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(mask_capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(mask_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(mask_capture.get(cv2.CAP_PROP_FPS)),
    }
    video_capture.release()
    mask_capture.release()
    if not ok_video or not ok_mask:
        raise ValueError("Could not decode the first source/mask frame")
    if properties != mask_properties:
        raise ValueError(
            f"Source/mask properties differ: source={properties}, mask={mask_properties}"
        )
    if properties["frame_count"] <= 0 or properties["fps"] <= 0:
        raise ValueError(f"Invalid video properties: {properties}")
    width, height = properties["width"], properties["height"]
    tracking_mask = threshold_mask(tracking_frame)
    raw_tracking_box = mask_bbox(tracking_mask)
    try:
        phrase_box = refine_text_bbox(anchor_frame, tracking_mask)
        phrase_bbox_policy = "central_high_contrast_line_within_tracking_mask"
    except ValueError as exc:
        raw_height = raw_tracking_box[3] - raw_tracking_box[1]
        center_y = (raw_tracking_box[1] + raw_tracking_box[3]) // 2
        fallback_height = max(4, round(raw_height * 0.55))
        phrase_box = (
            raw_tracking_box[0],
            max(0, center_y - fallback_height // 2),
            raw_tracking_box[2],
            min(height, center_y + (fallback_height + 1) // 2),
        )
        phrase_bbox_policy = f"central_55_percent_fallback: {exc}"
    box_width = phrase_box[2] - phrase_box[0]
    box_height = phrase_box[3] - phrase_box[1]
    reference_font = ImageFont.truetype(
        str(anytext2_root / "font" / "Arial_Unicode.ttf"),
        100,
    )

    def text_width(text: str) -> int:
        bounds = reference_font.getbbox(text or " ")
        return max(1, bounds[2] - bounds[0])

    width_ratio = text_width(str(record["target"])) / text_width(str(record["answer"]))
    requested_width = round(box_width * max(1.0, width_ratio))
    horizontal_target_extra = max(0, (requested_width - box_width + 1) // 2)
    padding = max(0, round(box_height * mask_padding_ratio))
    edit_box = expand_bbox(
        phrase_box,
        horizontal_target_extra + padding,
        padding,
        width,
        height,
    )
    edit_mask = np.zeros_like(tracking_mask)
    edit_mask[edit_box[1] : edit_box[3], edit_box[0] : edit_box[2]] = 255
    crop_box = contextual_crop(edit_box, width, height)
    cx1, cy1, cx2, cy2 = crop_box
    plan = {
        "schema_version": 1,
        "mode": "dry_run_plan_only",
        "dataset": "ViTeX-Dataset",
        "split": "eval",
        "video_id": str(record["video_id"]),
        "annotation": {
            "id": str(record.get("id", record["video_id"])),
            "question": str(record["question"]),
            "answer": str(record["answer"]),
            "target": str(record["target"]),
            "instruction": str(record.get("instruction", "")),
        },
        "source": {
            "video_path": str(video_path),
            "mask_video_path": str(mask_video_path),
        },
        "video": properties,
        "phrase_grounding": {
            "grounding_text": str(record["answer"]),
            "used_answer_token_fallback": False,
        },
        "anchor": {
            "source_frame_number": 0,
            "timestamp_seconds": 0.0,
            "matched_words": [str(record["answer"])],
            "phrase_bbox_pixels": list(phrase_box),
            "mask_bbox_pixels": list(edit_box),
            "context_crop_bbox_pixels": list(crop_box),
            "source_mask_bbox_pixels": list(raw_tracking_box),
            "phrase_bbox_policy": phrase_bbox_policy,
            "target_to_source_reference_width_ratio": width_ratio,
        },
        "propagation": {
            "method": "ViTeX mask trajectory with affine edit-layer warping",
            "frame_count": properties["frame_count"],
        },
    }
    staging = prepared_dir.parent / f".{prepared_dir.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir(parents=True)
    try:
        atomic_write_json(staging / "edit_plan.json", plan)
        if not cv2.imwrite(str(staging / "anchor_original.png"), anchor_frame):
            raise ValueError("Could not write anchor_original.png")
        if not cv2.imwrite(str(staging / "anchor_mask.png"), edit_mask):
            raise ValueError("Could not write anchor_mask.png")
        if not cv2.imwrite(str(staging / "anchor_tracking_mask.png"), tracking_mask):
            raise ValueError("Could not write anchor_tracking_mask.png")
        if not cv2.imwrite(
            str(staging / "anchor_context_crop.png"), anchor_frame[cy1:cy2, cx1:cx2]
        ):
            raise ValueError("Could not write anchor_context_crop.png")
        if not cv2.imwrite(
            str(staging / "anchor_context_mask.png"), edit_mask[cy1:cy2, cx1:cx2]
        ):
            raise ValueError("Could not write anchor_context_mask.png")
        staging.replace(prepared_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return plan


def deterministic_seed(video_id: str) -> int:
    return int(hashlib.sha256(video_id.encode("utf-8")).hexdigest()[:8], 16) % (
        2**31 - 1
    )
