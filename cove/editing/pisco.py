"""PISCO stages recovered from scripts_object_addition/adaptive_pisco_object_edit.py."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


SCRIPT_PATH = Path(__file__).resolve()
PISCO_REPO = Path(os.getenv("PISCO_REPO", "PISCO"))
SAM2_REPO = Path(os.getenv("SAM2_REPO", "sam2"))
SAM2_CHECKPOINT = Path(
    os.getenv("SAM2_CHECKPOINT", SAM2_REPO / "checkpoints/sam2.1_hiera_base_plus.pt")
)
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_b+.yaml"
SAM2_LARGE_CHECKPOINT = Path(
    os.getenv("SAM2_LARGE_CHECKPOINT", SAM2_REPO / "checkpoints/sam2.1_hiera_large.pt")
)
SAM2_LARGE_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
DEFAULT_PISCO_MODEL = "xiangbog/PISCO-14B"
DEFAULT_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float


def log(message: str) -> None:
    print(message, flush=True)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def probe_video(path: Path) -> VideoInfo:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    capture.release()
    if width <= 0 or height <= 0 or fps <= 0 or count <= 0:
        raise RuntimeError(f"Invalid video metadata: {path}")
    return VideoInfo(width, height, fps, count, count / fps)


def center_crop_resize(frame: Any, width: int, height: int) -> Any:
    import cv2

    source_height, source_width = frame.shape[:2]
    scale = max(width / source_width, height / source_height)
    resized_width = int(math.ceil(source_width * scale))
    resized_height = int(math.ceil(source_height * scale))
    resized = cv2.resize(
        frame, (resized_width, resized_height), interpolation=cv2.INTER_LANCZOS4
    )
    left = (resized_width - width) // 2
    top = (resized_height - height) // 2
    return resized[top : top + height, left : left + width]


def letterbox_resize(frame: Any, width: int, height: int, nearest: bool = False) -> Any:
    import cv2
    import numpy as np

    source_height, source_width = frame.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = int(round(source_width * scale))
    resized_height = int(round(source_height * scale))
    interpolation = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    resized = cv2.resize(
        frame, (resized_width, resized_height), interpolation=interpolation
    )
    left = (width - resized_width) // 2
    top = (height - resized_height) // 2
    output_shape = (
        (height, width, frame.shape[2]) if frame.ndim == 3 else (height, width)
    )
    output = np.zeros(output_shape, dtype=frame.dtype)
    output[top : top + resized_height, left : left + resized_width, ...] = resized
    return output


def map_box_center_crop(
    box: Sequence[int], source: VideoInfo, width: int, height: int
) -> list[int]:
    scale = max(width / source.width, height / source.height)
    resized_width = source.width * scale
    resized_height = source.height * scale
    crop_left = (resized_width - width) / 2.0
    crop_top = (resized_height - height) / 2.0
    x0, y0, x1, y1 = box
    mapped = [
        round(x0 * scale - crop_left),
        round(y0 * scale - crop_top),
        round(x1 * scale - crop_left),
        round(y1 * scale - crop_top),
    ]
    return [
        max(0, min(width, int(mapped[0]))),
        max(0, min(height, int(mapped[1]))),
        max(0, min(width, int(mapped[2]))),
        max(0, min(height, int(mapped[3]))),
    ]


def map_box_letterbox(
    box: Sequence[int], source: VideoInfo, width: int, height: int
) -> list[int]:
    scale = min(width / source.width, height / source.height)
    resized_width = source.width * scale
    resized_height = source.height * scale
    pad_left = (width - resized_width) / 2.0
    pad_top = (height - resized_height) / 2.0
    x0, y0, x1, y1 = box
    mapped = [
        round(x0 * scale + pad_left),
        round(y0 * scale + pad_top),
        round(x1 * scale + pad_left),
        round(y1 * scale + pad_top),
    ]
    return [
        max(0, min(width, int(mapped[0]))),
        max(0, min(height, int(mapped[1]))),
        max(0, min(width, int(mapped[2]))),
        max(0, min(height, int(mapped[3]))),
    ]


def extract_raw_window(
    video: Path,
    info: VideoInfo,
    start_seconds: float,
    duration_seconds: float,
    num_frames: int,
) -> tuple[list[Any], float]:
    import cv2

    sampling_fps = num_frames / duration_seconds
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    frames: list[Any] = []
    try:
        for index in range(num_frames):
            seconds = min(
                info.duration - 1.0 / info.fps, start_seconds + index / sampling_fps
            )
            capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(
                    f"Could not extract model frame {index} at {seconds:.3f}s"
                )
            frames.append(frame)
    finally:
        capture.release()
    return frames, sampling_fps


def extract_model_window(
    video: Path,
    info: VideoInfo,
    start_seconds: float,
    duration_seconds: float,
    num_frames: int,
    width: int,
    height: int,
    resize_mode: str = "center-crop",
) -> tuple[list[Any], float]:
    raw_frames, sampling_fps = extract_raw_window(
        video, info, start_seconds, duration_seconds, num_frames
    )
    if resize_mode == "letterbox":
        frames = [letterbox_resize(frame, width, height) for frame in raw_frames]
    elif resize_mode == "center-crop":
        frames = [center_crop_resize(frame, width, height) for frame in raw_frames]
    else:
        raise ValueError(f"Unknown resize mode: {resize_mode}")
    return frames, sampling_fps


def save_video(frames: Sequence[Any], path: Path, fps: float) -> None:
    import cv2
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(path), fps=fps, quality=10, macro_block_size=None)
    try:
        for frame in frames:
            if frame.ndim == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            writer.append_data(frame)
    finally:
        writer.close()


def read_video(path: Path) -> list[Any]:
    import cv2
    import imageio.v2 as imageio
    import numpy as np

    reader = imageio.get_reader(str(path))
    frames: list[Any] = []
    try:
        for frame in reader:
            rgb = np.asarray(frame, dtype=np.uint8)
            frames.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    finally:
        reader.close()
    return frames


class DepthEstimator:
    def __init__(
        self, backend: str, model_id: str, device: str, batch_size: int
    ) -> None:
        self.backend = backend
        self.model_id = model_id
        self.device = device
        self.batch_size = batch_size
        self.processor: Any = None
        self.model: Any = None

    def predict(self, frames_bgr: Sequence[Any]) -> list[Any]:
        import cv2
        import numpy as np
        import torch
        from PIL import Image

        if self.backend == "luminance":
            arrays = [
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
                for frame in frames_bgr
            ]
        else:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            self.processor = AutoImageProcessor.from_pretrained(self.model_id)
            self.model = (
                AutoModelForDepthEstimation.from_pretrained(self.model_id)
                .eval()
                .to(self.device)
            )
            if self.device.startswith("cuda"):
                self.model.to(dtype=torch.float16)
            arrays = []
            images = [
                Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                for frame in frames_bgr
            ]
            for start in range(0, len(images), self.batch_size):
                batch = images[start : start + self.batch_size]
                inputs = {
                    key: value.to(self.device)
                    for key, value in self.processor(
                        images=batch, return_tensors="pt"
                    ).items()
                }
                with torch.inference_mode():
                    if self.device.startswith("cuda"):
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            prediction = self.model(**inputs).predicted_depth
                    else:
                        prediction = self.model(**inputs).predicted_depth
                    prediction = torch.nn.functional.interpolate(
                        prediction.unsqueeze(1),
                        size=frames_bgr[0].shape[:2],
                        mode="bicubic",
                        align_corners=False,
                    ).squeeze(1)
                arrays.extend(prediction.float().cpu().numpy())
        stack = np.stack(arrays).astype(np.float32)
        low, high = np.percentile(stack, (1.0, 99.0))
        if not np.isfinite(low) or not np.isfinite(high) or high <= low + 1e-6:
            low, high = float(stack.min()), float(stack.max() + 1e-6)
        return [
            np.round(np.clip((frame - low) / (high - low), 0, 1) * 255).astype(np.uint8)
            for frame in stack
        ]


def build_sam2_video_predictor(device: str, use_large_model: bool = False) -> Any:
    checkpoint = SAM2_LARGE_CHECKPOINT if use_large_model else SAM2_CHECKPOINT
    config = SAM2_LARGE_CONFIG if use_large_model else SAM2_CONFIG
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if str(SAM2_REPO) not in sys.path:
        sys.path.insert(0, str(SAM2_REPO))
    from sam2.build_sam import build_sam2_video_predictor

    return build_sam2_video_predictor(
        config,
        str(checkpoint),
        device=device,
        apply_postprocessing=True,
    )


def write_sam_frames(frames: Sequence[Any], directory: Path) -> None:
    import cv2

    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    for index, frame in enumerate(frames):
        if not cv2.imwrite(
            str(directory / f"{index:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 96]
        ):
            raise RuntimeError(f"Could not write SAM2 frame {index}")


def sam2_track_boxes(
    predictor: Any,
    frames: Sequence[Any],
    boxes: Sequence[Sequence[int]],
    reference_index: int,
    working_dir: Path,
) -> tuple[list[Any], dict[str, Any]]:
    import numpy as np
    import torch

    write_sam_frames(frames, working_dir)
    state = predictor.init_state(
        video_path=str(working_dir),
        offload_video_to_cpu=True,
        offload_state_to_cpu=False,
        async_loading_frames=False,
    )
    for object_id, box in enumerate(boxes, start=1):
        predictor.add_new_points_or_box(
            inference_state=state,
            frame_idx=reference_index,
            obj_id=object_id,
            box=np.asarray(box, dtype=np.float32),
        )
    height, width = frames[0].shape[:2]
    masks_by_object = {
        object_id: [np.zeros((height, width), dtype=np.uint8) for _ in frames]
        for object_id in range(1, len(boxes) + 1)
    }

    def collect(iterator: Iterable[Any]) -> None:
        for frame_index, object_ids, logits in iterator:
            for offset, object_id in enumerate(object_ids):
                masks_by_object[int(object_id)][int(frame_index)] = (
                    (logits[offset, 0] > 0.0).to(torch.uint8).cpu().numpy()
                )

    with torch.inference_mode():
        if str(state["device"]).startswith("cuda"):
            with torch.autocast("cuda", torch.bfloat16):
                collect(
                    predictor.propagate_in_video(state, start_frame_idx=reference_index)
                )
                if reference_index > 0:
                    collect(
                        predictor.propagate_in_video(
                            state, start_frame_idx=reference_index, reverse=True
                        )
                    )
        else:
            collect(
                predictor.propagate_in_video(state, start_frame_idx=reference_index)
            )
            if reference_index > 0:
                collect(
                    predictor.propagate_in_video(
                        state, start_frame_idx=reference_index, reverse=True
                    )
                )
    predictor.reset_state(state)
    missing_before_flow: dict[str, list[int]] = {}
    repaired_by_flow: list[dict[str, int]] = []
    for object_id, object_masks in masks_by_object.items():
        missing = [
            index for index, mask in enumerate(object_masks) if int(mask.sum()) < 16
        ]
        if missing:
            missing_before_flow[str(object_id)] = missing
        if int(object_masks[reference_index].sum()) < 16:
            raise RuntimeError(
                f"SAM2 produced an empty reference mask for object {object_id}; "
                "the Qwen removal box is not segmentable"
            )
        for index in range(reference_index + 1, len(frames)):
            if int(object_masks[index].sum()) >= 16:
                continue
            repaired = (
                warp_mask(object_masks[index - 1], frames[index - 1], frames[index])
                > 0.35
            ).astype(np.uint8)
            if int(repaired.sum()) >= 16:
                object_masks[index] = repaired
                repaired_by_flow.append({"object_id": object_id, "frame": index})
        for index in range(reference_index - 1, -1, -1):
            if int(object_masks[index].sum()) >= 16:
                continue
            repaired = (
                warp_mask(object_masks[index + 1], frames[index + 1], frames[index])
                > 0.35
            ).astype(np.uint8)
            if int(repaired.sum()) >= 16:
                object_masks[index] = repaired
                repaired_by_flow.append({"object_id": object_id, "frame": index})
    unions: list[Any] = []
    for frame_index in range(len(frames)):
        union = np.zeros((height, width), dtype=np.uint8)
        for object_masks in masks_by_object.values():
            union |= object_masks[frame_index]
        unions.append(union)
    report = {
        "reference_index": reference_index,
        "object_count": len(boxes),
        "area_per_frame": [int(mask.sum()) for mask in unions],
        "area_per_object": {
            str(object_id): [int(mask.sum()) for mask in object_masks]
            for object_id, object_masks in masks_by_object.items()
        },
        "missing_object_frames_before_flow": missing_before_flow,
        "flow_repaired_object_frames": repaired_by_flow,
    }
    if any(area < 16 for area in report["area_per_frame"]):
        raise RuntimeError(
            "SAM2/flow tracking produced an empty union mask; areas="
            f"{report['area_per_frame']}"
        )
    return unions, report


def tracking_stability_preflight(
    report: dict[str, Any],
    frame_count: int,
    maximum_flow_repair_fraction: float,
    maximum_adjacent_area_ratio: float,
) -> tuple[dict[str, Any], list[str]]:
    """Reject propagated object tracks that likely jump onto hands/background."""
    repairs_by_object: dict[int, int] = {}
    for item in report.get("flow_repaired_object_frames", []):
        object_id = int(item["object_id"])
        repairs_by_object[object_id] = repairs_by_object.get(object_id, 0) + 1
    objects: dict[str, Any] = {}
    errors: list[str] = []
    for raw_object_id, raw_areas in report.get("area_per_object", {}).items():
        object_id = int(raw_object_id)
        areas = [max(1, int(value)) for value in raw_areas]
        adjacent_ratios = [
            max(left / right, right / left) for left, right in zip(areas, areas[1:])
        ]
        maximum_ratio = max(adjacent_ratios, default=1.0)
        repair_fraction = repairs_by_object.get(object_id, 0) / max(1, frame_count)
        objects[str(object_id)] = {
            "maximum_adjacent_area_ratio": maximum_ratio,
            "flow_repair_fraction": repair_fraction,
            "flow_repair_count": repairs_by_object.get(object_id, 0),
        }
        if maximum_ratio > maximum_adjacent_area_ratio:
            errors.append(
                f"object {object_id} mask area jumps {maximum_ratio:.2f}x between "
                f"adjacent frames (limit {maximum_adjacent_area_ratio:.2f}x)"
            )
        if repair_fraction > maximum_flow_repair_fraction:
            errors.append(
                f"object {object_id} required optical-flow repair on "
                f"{repair_fraction:.1%} of frames (limit "
                f"{maximum_flow_repair_fraction:.1%})"
            )
    return {
        "pass": not errors,
        "objects": objects,
        "thresholds": {
            "maximum_adjacent_area_ratio": maximum_adjacent_area_ratio,
            "maximum_flow_repair_fraction": maximum_flow_repair_fraction,
        },
    }, errors


def mask_bbox(mask: Any) -> list[int]:
    import cv2

    x, y, width, height = cv2.boundingRect((mask > 0).astype("uint8"))
    return [x, y, x + width, y + height]


def place_tracked_source(
    frame: Any, source_mask: Any, target_boxes: Sequence[Sequence[int]]
) -> tuple[Any, Any]:
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    reference = np.zeros_like(frame)
    target_mask = np.zeros((height, width), dtype=np.uint8)
    x0, y0, x1, y1 = mask_bbox(source_mask)
    source_rgb = frame[y0:y1, x0:x1]
    source_alpha = (source_mask[y0:y1, x0:x1] * 255).astype(np.uint8)
    for target in target_boxes:
        tx0, ty0, tx1, ty1 = target
        resized_rgb = cv2.resize(
            source_rgb, (tx1 - tx0, ty1 - ty0), interpolation=cv2.INTER_LANCZOS4
        )
        resized_alpha = cv2.resize(
            source_alpha, (tx1 - tx0, ty1 - ty0), interpolation=cv2.INTER_LINEAR
        )
        alpha = resized_alpha.astype(np.float32)[..., None] / 255.0
        reference[ty0:ty1, tx0:tx1] = np.round(resized_rgb * alpha).astype(np.uint8)
        target_mask[ty0:ty1, tx0:tx1] = np.maximum(
            target_mask[ty0:ty1, tx0:tx1], resized_alpha > 8
        )
    return reference, target_mask.astype(np.uint8)


def place_rgba_asset(
    frame_shape: Sequence[int], asset_bgra: Any, target_boxes: Sequence[Sequence[int]]
) -> tuple[Any, Any]:
    import cv2
    import numpy as np

    height, width = int(frame_shape[0]), int(frame_shape[1])
    if asset_bgra is None or asset_bgra.ndim != 3 or asset_bgra.shape[2] != 4:
        raise ValueError("Reviewed source asset must be a readable BGRA image")
    alpha = asset_bgra[..., 3]
    ys, xs = np.where(alpha > 8)
    if not len(xs):
        raise RuntimeError("Reviewed source RGBA has an empty alpha channel")
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    source_rgb = asset_bgra[y0:y1, x0:x1, :3]
    source_alpha = alpha[y0:y1, x0:x1]
    reference = np.zeros((height, width, 3), dtype=np.uint8)
    target_mask = np.zeros((height, width), dtype=np.uint8)
    for tx0, ty0, tx1, ty1 in target_boxes:
        resized_rgb = cv2.resize(
            source_rgb, (tx1 - tx0, ty1 - ty0), interpolation=cv2.INTER_LANCZOS4
        )
        resized_alpha = cv2.resize(
            source_alpha, (tx1 - tx0, ty1 - ty0), interpolation=cv2.INTER_LINEAR
        )
        local_alpha = resized_alpha.astype(np.float32)[..., None] / 255.0
        reference[ty0:ty1, tx0:tx1] = np.round(resized_rgb * local_alpha).astype(
            np.uint8
        )
        target_mask[ty0:ty1, tx0:tx1] = np.maximum(
            target_mask[ty0:ty1, tx0:tx1], resized_alpha > 8
        )
    return reference, target_mask


def expanded_removal_mask(
    mask: Any,
    padding_fraction: float,
    minimum_padding: int,
    maximum_padding: int,
) -> Any:
    import cv2
    import numpy as np

    binary = (mask > 0).astype(np.uint8)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    expanded = np.zeros_like(binary)
    for label in range(1, component_count):
        component = (labels == label).astype(np.uint8)
        if int(stats[label, cv2.CC_STAT_AREA]) < 8:
            continue
        contours, _ = cv2.findContours(
            component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        hull_mask = np.zeros_like(binary)
        for contour in contours:
            cv2.drawContours(hull_mask, [cv2.convexHull(contour)], -1, 1, -1)
        width = int(stats[label, cv2.CC_STAT_WIDTH])
        height = int(stats[label, cv2.CC_STAT_HEIGHT])
        padding = int(round(min(width, height) * padding_fraction))
        padding = max(minimum_padding, min(maximum_padding, padding))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (padding * 2 + 1, padding * 2 + 1)
        )
        expanded = np.maximum(expanded, cv2.dilate(hull_mask, kernel))
    if not np.any(expanded):
        raise RuntimeError("Removal mask has no usable connected components")
    return expanded


def bright_carrier_removal_mask(frame: Any, mask: Any, padding: int = 2) -> Any | None:
    """Complete a bright paper/card carrier while protecting adjacent carriers."""
    import cv2
    import numpy as np

    binary = (mask > 0).astype(np.uint8)
    ys, xs = np.where(binary > 0)
    if not len(xs):
        return None
    height, width = binary.shape
    box_width = int(xs.max() - xs.min() + 1)
    box_height = int(ys.max() - ys.min() + 1)
    margin = max(24, box_width // 2, box_height // 2)
    local = np.zeros_like(binary)
    x0, x1 = max(0, int(xs.min()) - margin), min(width, int(xs.max()) + margin + 1)
    y0, y1 = max(0, int(ys.min()) - margin), min(height, int(ys.max()) + margin + 1)
    local[y0:y1, x0:x1] = 1

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    bright = ((hsv[..., 1] <= 110) & (hsv[..., 2] >= 120) & (local > 0)).astype(
        np.uint8
    )
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    prompt = (
        cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    )
    candidates: list[tuple[int, int, int]] = []
    mask_area = max(1, int(binary.sum()))
    for label in range(1, component_count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < max(64, int(round(mask_area * 0.15))) or area > mask_area * 5:
            continue
        overlap = int(np.count_nonzero((labels == label) & prompt))
        if overlap >= max(16, int(round(area * 0.05))):
            candidates.append((overlap, area, label))
    if not candidates:
        return None

    _, _, selected_label = max(candidates)
    selected_component = (labels == selected_label).astype(np.uint8)
    contours, _ = cv2.findContours(
        selected_component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    selected_hull = np.zeros_like(binary)
    for contour in contours:
        cv2.drawContours(selected_hull, [cv2.convexHull(contour)], -1, 1, -1)

    protected_carriers = np.zeros_like(binary)
    for label in range(1, component_count):
        if label == selected_label:
            continue
        component = labels == label
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 64:
            continue
        contained = float(np.count_nonzero(component & (selected_hull > 0)) / area)
        if contained >= 0.80:
            continue
        component_contours, _ = cv2.findContours(
            component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in component_contours:
            cv2.drawContours(protected_carriers, [cv2.convexHull(contour)], -1, 1, -1)

    seed = np.maximum(binary, selected_hull)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (padding * 2 + 1, padding * 2 + 1)
    )
    expanded = cv2.dilate(seed, kernel)
    expanded[protected_carriers > 0] = 0
    return expanded


def removal_reference(
    frame: Any,
    mask: Any,
    padding_fraction: float = 0.18,
    minimum_padding: int = 4,
    maximum_padding: int = 12,
    inpaint_radius: int = 11,
) -> tuple[Any, Any]:
    import cv2
    import numpy as np

    expanded = bright_carrier_removal_mask(frame, mask)
    if expanded is None:
        expanded = expanded_removal_mask(
            mask, padding_fraction, minimum_padding, maximum_padding
        )
    filled = cv2.inpaint(
        frame, expanded * 255, float(inpaint_radius), cv2.INPAINT_TELEA
    )
    reference = np.zeros_like(frame)
    reference[expanded > 0] = filled[expanded > 0]
    return reference, expanded


def support_depth(depth: Any, mask: Any, radius: int = 10) -> int:
    import cv2
    import numpy as np

    binary = (mask > 0).astype(np.uint8)
    outer = (
        cv2.dilate(
            binary,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1)
            ),
        )
        > 0
    )
    inner = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    values = depth[outer & ~inner]
    if values.size < 16:
        values = depth[binary == 0]
    return int(round(float(np.median(values)))) if values.size else 128


def compute_roi_from_masks(
    masks: Sequence[Any],
    frame_width: int,
    frame_height: int,
    minimum_height_fraction: float,
) -> list[int]:
    import numpy as np

    union = np.any(np.stack([mask > 0 for mask in masks]), axis=0)
    ys, xs = np.where(union)
    if not len(xs):
        raise RuntimeError("Cannot compute ROI from empty masks")
    x0, y0, x1, y1 = (
        float(xs.min()),
        float(ys.min()),
        float(xs.max() + 1),
        float(ys.max() + 1),
    )
    object_width, object_height = x1 - x0, y1 - y0
    padding = 0.18 * max(object_width, object_height)
    aspect = frame_width / frame_height
    required_height = max(
        frame_height * minimum_height_fraction,
        object_height / 0.55,
        object_width / (aspect * 0.35),
        object_height + 2 * padding,
        (object_width + 2 * padding) / aspect,
    )
    crop_height = min(float(frame_height), required_height)
    crop_width = min(float(frame_width), crop_height * aspect)
    center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
    left = min(max(0.0, center_x - crop_width / 2), frame_width - crop_width)
    top = min(max(0.0, center_y - crop_height / 2), frame_height - crop_height)
    integer_height = max(16, int(round(crop_height)))
    integer_width = min(frame_width, max(16, int(round(integer_height * aspect))))
    ix0 = max(0, min(frame_width - integer_width, int(round(left))))
    iy0 = max(0, min(frame_height - integer_height, int(round(top))))
    return [ix0, iy0, ix0 + integer_width, iy0 + integer_height]


def crop_resize(
    array: Any, roi: Sequence[int], width: int, height: int, nearest: bool = False
) -> Any:
    import cv2

    x0, y0, x1, y1 = roi
    interpolation = cv2.INTER_NEAREST if nearest else cv2.INTER_LANCZOS4
    return cv2.resize(array[y0:y1, x0:x1], (width, height), interpolation=interpolation)


def clear_pngs(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for path in directory.glob("*.png"):
        path.unlink()


def run_prepare(args: argparse.Namespace) -> int:
    import cv2
    import numpy as np

    plan = read_json(args.plan)
    if plan.get("status") != "ready":
        raise ValueError(f"Plan is not ready: {args.plan}")
    output_dir = args.output_dir or args.plan.parent
    spec_path = output_dir / "adaptive_pisco_spec.json"
    if spec_path.is_file() and not args.force:
        existing = read_json(spec_path)
        expected_masks = int(existing.get("temporal", {}).get("num_frames", 0))
        source_masks = output_dir / "conditioning" / "full_source_masks"
        removal_controls_current = existing.get("operation") != "remove" or (
            len(list(source_masks.glob("*.png"))) == expected_masks
            and existing.get("full_frame")
            == {"width": args.width, "height": args.height}
            and existing.get("conditioning", {}).get("resize_mode") == args.resize_mode
        )
        if removal_controls_current:
            log(f"[skip] existing prepared controls: {spec_path}")
            return 0
        log(f"Rebuilding removal masks and geometry for {spec_path}")
    video = Path(plan["source_video"])
    info = probe_video(video)
    temporal = plan["temporal"]
    if args.resize_mode == "letterbox":
        # Track at source resolution so the video and masks share one letterbox transform.
        tracking_frames, sampling_fps = extract_raw_window(
            video,
            info,
            float(temporal["start_seconds"]),
            float(temporal["duration_seconds"]),
            args.num_frames,
        )
        frames = [
            letterbox_resize(frame, args.width, args.height)
            for frame in tracking_frames
        ]
    else:
        frames, sampling_fps = extract_model_window(
            video,
            info,
            float(temporal["start_seconds"]),
            float(temporal["duration_seconds"]),
            args.num_frames,
            args.width,
            args.height,
            args.resize_mode,
        )
        tracking_frames = frames
    reference_index = min(
        args.num_frames - 1,
        max(
            0,
            int(
                round(
                    (
                        float(temporal["reference_seconds"])
                        - float(temporal["start_seconds"])
                    )
                    * sampling_fps
                )
            ),
        ),
    )
    operation = plan["count_policy"]["operation"]
    geometry = plan["geometry"]
    source_asset_value = plan.get("source_asset_rgba")
    source_asset_path = Path(source_asset_value) if source_asset_value else None
    use_source_asset = (
        operation == "add"
        and source_asset_path is not None
        and source_asset_path.is_file()
    )
    if operation == "remove":
        full_boxes = geometry["edit_bboxes_xyxy"]
    elif use_source_asset:
        full_boxes = []
    else:
        full_boxes = [geometry["source_bbox_xyxy"]]
    model_map_box = (
        map_box_letterbox if args.resize_mode == "letterbox" else map_box_center_crop
    )
    model_tracking_boxes = [
        model_map_box(box, info, args.width, args.height) for box in full_boxes
    ]
    tracking_boxes = (
        [list(map(int, box)) for box in full_boxes]
        if args.resize_mode == "letterbox"
        else model_tracking_boxes
    )
    target_boxes = [
        model_map_box(box, info, args.width, args.height)
        for box in geometry.get("target_bboxes_xyxy", [])
    ]
    if tracking_boxes:
        predictor = build_sam2_video_predictor(
            args.device, use_large_model=args.resize_mode == "letterbox"
        )
        tracked_source, tracking_report = sam2_track_boxes(
            predictor,
            tracking_frames,
            tracking_boxes,
            reference_index,
            output_dir / "conditioning" / "sam_source_frames",
        )
        tracking_preflight, tracking_errors = tracking_stability_preflight(
            tracking_report,
            len(frames),
            args.maximum_flow_repair_fraction,
            args.maximum_adjacent_area_ratio,
        )
        tracking_report["stability_preflight"] = tracking_preflight
        if tracking_errors:
            write_json(
                output_dir / "preparation_error.json",
                {
                    "status": "unstable_object_tracking",
                    "errors": tracking_errors,
                    "sam2_tracking": tracking_report,
                    "recommended_fallback": "legacy_addition",
                },
            )
            raise RuntimeError(
                "SAM2/flow tracking failed stability preflight: "
                + "; ".join(tracking_errors)
            )
        if args.resize_mode == "letterbox":
            tracked_source = [
                letterbox_resize(mask, args.width, args.height, nearest=True)
                for mask in tracked_source
            ]
    else:
        tracked_source = []
        tracking_report = {
            "reference_index": reference_index,
            "object_count": 0,
            "method": "reviewed source_object_rgba.png; source tracking not required",
        }

    estimator = DepthEstimator(
        args.depth_backend, args.depth_model, args.device, args.depth_batch_size
    )
    depth_frames = estimator.predict(frames)
    anchor_masks: list[Any] = []
    references: list[Any] = []
    if operation == "remove":
        for frame, tracked in zip(frames, tracked_source):
            reference, anchor = removal_reference(
                frame,
                tracked,
                args.removal_mask_padding_fraction,
                args.minimum_removal_mask_padding,
                args.maximum_removal_mask_padding,
                args.removal_inpaint_radius,
            )
            references.append(reference)
            anchor_masks.append(anchor)
    else:
        if use_source_asset:
            asset_bgra = cv2.imread(str(source_asset_path), cv2.IMREAD_UNCHANGED)
            for frame in frames:
                reference, anchor = place_rgba_asset(
                    frame.shape, asset_bgra, target_boxes
                )
                references.append(reference)
                anchor_masks.append(anchor)
        else:
            for frame, tracked in zip(frames, tracked_source):
                reference, anchor = place_tracked_source(frame, tracked, target_boxes)
                references.append(reference)
                anchor_masks.append(anchor)
    roi = compute_roi_from_masks(
        anchor_masks, args.width, args.height, args.minimum_roi_height_fraction
    )
    roi_clean = [crop_resize(frame, roi, args.width, args.height) for frame in frames]
    roi_depth = [
        crop_resize(depth, roi, args.width, args.height) for depth in depth_frames
    ]

    conditioning = output_dir / "conditioning"
    save_video(frames, conditioning / "full_clean.mp4", sampling_fps)
    save_video(
        [np.repeat(depth[..., None], 3, axis=2) for depth in depth_frames],
        conditioning / "full_depth.mp4",
        sampling_fps,
    )
    save_video(roi_clean, conditioning / "roi_clean.mp4", sampling_fps)
    save_video(
        [np.repeat(depth[..., None], 3, axis=2) for depth in roi_depth],
        conditioning / "roi_depth.mp4",
        sampling_fps,
    )
    anchor_dir = conditioning / "full_anchor_masks"
    clear_pngs(anchor_dir)
    for index, anchor in enumerate(anchor_masks):
        cv2.imwrite(
            str(anchor_dir / f"{index:05d}.png"), (anchor > 0).astype(np.uint8) * 255
        )
    source_mask_dir = conditioning / "full_source_masks"
    clear_pngs(source_mask_dir)
    if operation == "remove":
        # Casper applies dilation when it loads the SAM2 mask.
        for index, tracked in enumerate(tracked_source):
            cv2.imwrite(
                str(source_mask_dir / f"{index:05d}.png"),
                (tracked > 0).astype(np.uint8) * 255,
            )

    keyframes = sorted(
        set(int(round(index * (args.num_frames - 1) / 4.0)) for index in range(5))
    )
    mask_dir = conditioning / "roi_mask"
    reference_dir = conditioning / "roi_reference_video"
    reference_depth_dir = conditioning / "roi_reference_depth"
    for directory in (mask_dir, reference_dir, reference_depth_dir):
        clear_pngs(directory)
    depth_values: dict[str, int] = {}
    for index in keyframes:
        mask = (anchor_masks[index] > 0).astype(np.uint8)
        value = support_depth(depth_frames[index], mask)
        reference_depth = np.zeros_like(depth_frames[index])
        reference_depth[mask > 0] = value
        roi_mask = crop_resize(mask * 255, roi, args.width, args.height, nearest=True)
        roi_reference = crop_resize(references[index], roi, args.width, args.height)
        roi_reference_depth = crop_resize(
            reference_depth, roi, args.width, args.height, nearest=True
        )
        filename = f"{index:05d}.png"
        cv2.imwrite(str(mask_dir / filename), roi_mask)
        cv2.imwrite(str(reference_dir / filename), roi_reference)
        cv2.imwrite(str(reference_depth_dir / filename), roi_reference_depth)
        depth_values[str(index)] = value

    prepared = {
        "schema_version": 1,
        "pipeline": "adaptive Qwen placement + ROI PISCO + dynamic SAM2/flow masking",
        "sample_id": plan["sample_id"],
        "dataset": plan["dataset"],
        "source_video": plan["source_video"],
        "plan": str(args.plan.resolve()),
        "plan_hash": plan["plan_hash"],
        "operation": operation,
        "object_label": plan["object_label"],
        "count_policy": plan["count_policy"],
        "geometry": {
            **geometry,
            "tracking_boxes_model_xyxy": model_tracking_boxes,
            "target_boxes_model_xyxy": target_boxes,
        },
        "temporal": {
            "window_start_seconds": temporal["start_seconds"],
            "window_duration_seconds": temporal["duration_seconds"],
            "sampling_fps": sampling_fps,
            "num_frames": args.num_frames,
            "reference_frame": reference_index,
            "keyframes": keyframes,
        },
        "full_frame": {"width": args.width, "height": args.height},
        "roi": {"xyxy": roi, "width": args.width, "height": args.height},
        "conditioning": {
            "depth_backend": args.depth_backend,
            "depth_model": args.depth_model
            if args.depth_backend != "luminance"
            else None,
            "reference_depth_values": depth_values,
            "sam2_tracking": tracking_report,
            "resize_mode": args.resize_mode,
            "casper_source_masks": (
                "conditioning/full_source_masks/*.png"
                if operation == "remove"
                else None
            ),
            "reference_strategy": plan["pisco_handoff"]["reference_strategy"],
        },
        "generation": {
            "model": DEFAULT_PISCO_MODEL,
            "prompt": plan["pisco_handoff"]["prompt"],
            "negative_prompt": plan["pisco_handoff"]["negative_prompt"],
        },
        "preparation_hash": canonical_hash(
            {
                "plan_hash": plan["plan_hash"],
                "num_frames": args.num_frames,
                "width": args.width,
                "height": args.height,
                "resize_mode": args.resize_mode,
                "depth_backend": args.depth_backend,
                "depth_model": args.depth_model,
                "minimum_roi_height_fraction": args.minimum_roi_height_fraction,
                "code": sha256(SCRIPT_PATH),
            }
        ),
    }
    write_json(spec_path, prepared)
    log(f"[prepared] {spec_path}; operation={operation}, ROI={roi}, keys={keyframes}")
    return 0


def load_pisco_pipeline(offload_mode: str) -> Any:
    import torch

    if str(PISCO_REPO) not in sys.path:
        sys.path.insert(0, str(PISCO_REPO))
    from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
    from inference.utils import vram_config as cpu_vram_config

    if offload_mode == "disk":
        dit_config = {
            "offload_dtype": "disk",
            "offload_device": "disk",
            "onload_dtype": "disk",
            "onload_device": "disk",
            "preparing_dtype": torch.bfloat16,
            "preparing_device": "cuda",
            "computation_dtype": torch.bfloat16,
            "computation_device": "cuda",
        }
    elif offload_mode == "cpu":
        dit_config = cpu_vram_config
    else:
        raise ValueError(f"Unsupported PISCO offload mode: {offload_mode}")
    return WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(
                model_id=DEFAULT_PISCO_MODEL,
                origin_file_pattern="high_noise_model/diffusion_pytorch_model*.safetensors",
                **dit_config,
            ),
            ModelConfig(
                model_id=DEFAULT_PISCO_MODEL,
                origin_file_pattern="low_noise_model/diffusion_pytorch_model*.safetensors",
                **dit_config,
            ),
            ModelConfig(
                model_id=DEFAULT_PISCO_MODEL,
                origin_file_pattern="models_t5_umt5-xxl-enc-bf16.safetensors",
                **cpu_vram_config,
            ),
            ModelConfig(
                model_id=DEFAULT_PISCO_MODEL,
                origin_file_pattern="Wan2.1_VAE.safetensors",
                **cpu_vram_config,
            ),
        ],
        tokenizer_config=ModelConfig(
            model_id=DEFAULT_PISCO_MODEL, origin_file_pattern="google/umt5-xxl/"
        ),
        vram_limit=torch.cuda.mem_get_info("cuda")[1] / (1024**3) - 2,
    )


def run_generate(args: argparse.Namespace) -> int:
    import torch

    spec = read_json(args.spec)
    output_dir = args.output_dir or args.spec.parent
    destination = output_dir / "pisco_roi_raw.mp4"
    generation_config = {
        "preparation_hash": spec["preparation_hash"],
        "model": DEFAULT_PISCO_MODEL,
        "seed": args.seed,
        "steps": args.num_inference_steps,
        "pisco_scale": args.pisco_scale,
        "switch_dit_boundary": args.switch_dit_boundary,
        "offload_mode": args.offload_mode,
        "tiled": args.tiled,
        "code": sha256(SCRIPT_PATH),
    }
    generation_hash = canonical_hash(generation_config)
    record_path = output_dir / "generation_record.json"
    if destination.is_file() and record_path.is_file() and not args.force:
        if read_json(record_path).get("generation_hash") == generation_hash:
            log(f"[skip] matching PISCO generation: {destination}")
            return 0
    if str(PISCO_REPO) not in sys.path:
        sys.path.insert(0, str(PISCO_REPO))
    from diffsynth.utils.data import VideoData, save_video as pisco_save_video
    from inference.utils import load_image_sequence

    conditioning = output_dir / "conditioning"
    temporal = spec["temporal"]
    width, height = spec["roi"]["width"], spec["roi"]["height"]
    count = int(temporal["num_frames"])
    keys = [int(value) for value in temporal["keyframes"]]
    clean = VideoData(
        video_file=str(conditioning / "roi_clean.mp4"), height=height, width=width
    )
    depth = VideoData(
        video_file=str(conditioning / "roi_depth.mp4"), height=height, width=width
    )
    mask = load_image_sequence(
        conditioning / "roi_mask", height=height, width=width, length=count
    )
    reference = load_image_sequence(
        conditioning / "roi_reference_video", height=height, width=width, length=count
    )
    reference_depth = load_image_sequence(
        conditioning / "roi_reference_depth", height=height, width=width, length=count
    )
    clean.set_length(count)
    depth.set_length(count)
    temporal_mask = torch.zeros(count, dtype=torch.bool)
    temporal_mask[keys] = True
    pipe = load_pisco_pipeline(args.offload_mode)
    frames = pipe(
        prompt=spec["generation"]["prompt"],
        negative_prompt=spec["generation"]["negative_prompt"],
        pisco_video=clean,
        pisco_video_mask=(mask, temporal_mask),
        pisco_reference_video=(reference, temporal_mask),
        pisco_depth=(depth, temporal_mask),
        pisco_reference_depth=(reference_depth, temporal_mask),
        pisco_scale=args.pisco_scale,
        height=height,
        width=width,
        num_frames=count,
        seed=args.seed,
        num_inference_steps=args.num_inference_steps,
        switch_DiT_boundary=args.switch_dit_boundary,
        tiled=args.tiled,
    )
    pisco_save_video(
        frames, str(destination), fps=float(temporal["sampling_fps"]), quality=10
    )
    write_json(
        record_path,
        {
            **generation_config,
            "generation_hash": generation_hash,
            "raw_roi_sha256": sha256(destination),
        },
    )
    log(f"[generated] {destination}")
    return 0


def inverse_roi(
    clean_frames: Sequence[Any], roi_frames: Sequence[Any], roi: Sequence[int]
) -> list[Any]:
    import cv2

    x0, y0, x1, y1 = roi
    result: list[Any] = []
    for clean, generated in zip(clean_frames, roi_frames):
        canvas = clean.copy()
        canvas[y0:y1, x0:x1] = cv2.resize(
            generated, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LANCZOS4
        )
        result.append(canvas)
    return result


def warp_mask(source_mask: Any, source_frame: Any, destination_frame: Any) -> Any:
    import cv2
    import numpy as np

    source_gray = cv2.cvtColor(source_frame, cv2.COLOR_BGR2GRAY)
    destination_gray = cv2.cvtColor(destination_frame, cv2.COLOR_BGR2GRAY)
    # Backward flow maps each destination pixel to its location in the source.
    backward = cv2.calcOpticalFlowFarneback(
        destination_gray, source_gray, None, 0.5, 4, 21, 4, 7, 1.5, 0
    )
    height, width = source_gray.shape
    grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
    map_x = (grid_x + backward[..., 0]).astype(np.float32)
    map_y = (grid_y + backward[..., 1]).astype(np.float32)
    warped = cv2.remap(
        source_mask.astype(np.float32),
        map_x,
        map_y,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return np.clip(warped, 0.0, 1.0)


def change_evidence(
    clean: Any, generated: Any, support: Any, threshold: float
) -> tuple[Any, float]:
    import cv2
    import numpy as np

    clean_lab = cv2.cvtColor(clean, cv2.COLOR_BGR2LAB).astype(np.float32)
    generated_lab = cv2.cvtColor(generated, cv2.COLOR_BGR2LAB).astype(np.float32)
    difference = np.mean(np.abs(clean_lab - generated_lab), axis=2)
    values = difference[support > 0]
    adaptive = max(
        threshold, float(np.percentile(values, 35.0)) if values.size else threshold
    )
    evidence = (difference >= adaptive).astype(np.uint8)
    evidence = cv2.morphologyEx(evidence, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    evidence = cv2.dilate(
        evidence, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    return evidence, adaptive


def keep_anchor_components(mask: Any, anchor: Any) -> Any:
    import cv2
    import numpy as np

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), 8
    )
    result = np.zeros_like(mask, dtype=np.uint8)
    for label in range(1, count):
        component = labels == label
        if np.any(component & (anchor > 0)) and stats[label, cv2.CC_STAT_AREA] >= 8:
            result[component] = 1
    return result


def stabilize_per_frame_masks(
    clean_frames: Sequence[Any],
    generated_frames: Sequence[Any],
    sam_masks: Sequence[Any],
    planned_masks: Sequence[Any],
    context_pixels: int,
    change_threshold: float,
) -> tuple[list[Any], list[dict[str, Any]]]:
    import cv2
    import numpy as np

    count = len(clean_frames)
    if not (count == len(generated_frames) == len(sam_masks) == len(planned_masks)):
        raise ValueError("Mask stabilization inputs have different frame counts")
    forward: list[Any] = [
        np.zeros_like(sam_masks[0], dtype=np.float32) for _ in range(count)
    ]
    backward: list[Any] = [
        np.zeros_like(sam_masks[0], dtype=np.float32) for _ in range(count)
    ]
    for index in range(1, count):
        forward[index] = warp_mask(
            sam_masks[index - 1], clean_frames[index - 1], clean_frames[index]
        )
    for index in range(count - 2, -1, -1):
        backward[index] = warp_mask(
            sam_masks[index + 1], clean_frames[index + 1], clean_frames[index]
        )

    kernel_size = context_pixels * 2 + 1
    context_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
    )
    masks: list[Any] = []
    reports: list[dict[str, Any]] = []
    for index in range(count):
        sam = (sam_masks[index] > 0).astype(np.float32)
        anchor = (planned_masks[index] > 0).astype(np.float32)
        allowed = cv2.dilate(((sam + anchor) > 0).astype(np.uint8), context_kernel)
        change, adaptive = change_evidence(
            clean_frames[index], generated_frames[index], allowed, change_threshold
        )
        score = (
            0.42 * sam
            + 0.20 * anchor
            + 0.14 * forward[index]
            + 0.14 * backward[index]
            + 0.20 * change
        )
        fused = ((score >= 0.46) & (allowed > 0)).astype(np.uint8)
        # Actual generated change prevents a propagated mask from painting clean/no-op pixels.
        evidence_gate = cv2.dilate(
            change, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        )
        fused &= ((evidence_gate > 0) | ((sam > 0) & (anchor > 0))).astype(np.uint8)
        fused = cv2.morphologyEx(fused, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        fused = keep_anchor_components(fused, anchor)
        masks.append(fused)
        intersection = int(np.count_nonzero((fused > 0) & (anchor > 0)))
        anchor_area = max(1, int(np.count_nonzero(anchor)))
        reports.append(
            {
                "frame": index,
                "sam_area": int(np.count_nonzero(sam)),
                "planned_area": anchor_area,
                "change_area": int(np.count_nonzero(change)),
                "final_area": int(np.count_nonzero(fused)),
                "planned_coverage": intersection / anchor_area,
                "adaptive_change_threshold": adaptive,
            }
        )
    return masks, reports


def depth_protect(
    mask: Any, planned: Any, depth: Any, margin: float
) -> tuple[Any, int]:
    import cv2
    import numpy as np

    local_depth = support_depth(depth, planned)
    nearer = depth.astype(np.float32) > local_depth + margin
    nearer = cv2.morphologyEx(
        nearer.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    protected = (nearer > 0) & (mask > 0)
    result = (mask > 0) & ~protected
    return result.astype(np.uint8), int(np.count_nonzero(protected))


def inward_alpha(mask: Any, pixels: float) -> Any:
    import cv2
    import numpy as np

    binary = (mask > 0).astype(np.uint8)
    if pixels <= 0:
        return binary.astype(np.float32)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    return np.clip(distance / pixels, 0.0, 1.0).astype(np.float32)


def composite(clean: Any, generated: Any, alpha: Any) -> Any:
    import numpy as np

    alpha3 = alpha[..., None].astype(np.float32)
    result = np.round(
        clean.astype(np.float32) * (1 - alpha3) + generated.astype(np.float32) * alpha3
    )
    result = np.clip(result, 0, 255).astype(np.uint8)
    result[alpha <= 0] = clean[alpha <= 0]
    return result


def splice_silent_window(
    source: Path,
    window: Path,
    start_seconds: float,
    duration_seconds: float,
    fps: float,
    width: int,
    height: int,
    destination: Path,
    resize_mode: str = "center-crop",
) -> None:
    import imageio_ffmpeg

    info = probe_video(source)
    end = min(info.duration, start_seconds + duration_seconds)
    if resize_mode == "letterbox":
        source_filter = (
            f"fps={fps:.9f},scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
            f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,setsar=1"
        )
    elif resize_mode == "center-crop":
        source_filter = (
            f"fps={fps:.9f},scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height},setsar=1"
        )
    else:
        raise ValueError(f"Unknown resize mode: {resize_mode}")
    pieces: list[str] = []
    labels: list[str] = []
    if start_seconds > 0.5 / fps:
        pieces.append(
            f"[0:v]{source_filter},trim=0:{start_seconds:.9f},setpts=PTS-STARTPTS[pre]"
        )
        labels.append("[pre]")
    pieces.append(
        f"[1:v]fps={fps:.9f},scale={width}:{height},trim=duration={duration_seconds:.9f},setpts=PTS-STARTPTS[edit]"
    )
    labels.append("[edit]")
    if end < info.duration - 0.5 / fps:
        pieces.append(
            f"[0:v]{source_filter},trim=start={end:.9f},setpts=PTS-STARTPTS[post]"
        )
        labels.append("[post]")
    pieces.append(
        f"{''.join(labels)}concat=n={len(labels)}:v=1:a=0[vout]"
        if len(labels) > 1
        else f"{labels[0]}null[vout]"
    )
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-i",
        str(window),
        "-filter_complex",
        ";".join(pieces),
        "-map",
        "[vout]",
        "-r",
        f"{fps:.9f}",
        "-fps_mode",
        "cfr",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(destination),
    ]
    subprocess.run(command, check=True)


def run_finalize(args: argparse.Namespace) -> int:
    import cv2
    import numpy as np

    spec = read_json(args.spec)
    output_dir = args.output_dir or args.spec.parent
    raw_path = output_dir / "pisco_roi_raw.mp4"
    clean = read_video(output_dir / "conditioning" / "full_clean.mp4")
    depth_rgb = read_video(output_dir / "conditioning" / "full_depth.mp4")
    raw = read_video(raw_path)
    expected = int(spec["temporal"]["num_frames"])
    counts = {"clean": len(clean), "depth": len(depth_rgb), "raw": len(raw)}
    if any(value != expected for value in counts.values()):
        raise RuntimeError(f"Frame-count mismatch; expected {expected}: {counts}")
    depth = [frame[..., 0] for frame in depth_rgb]
    candidates = inverse_roi(clean, raw, spec["roi"]["xyxy"])
    anchor_paths = sorted(
        (output_dir / "conditioning" / "full_anchor_masks").glob("*.png")
    )
    if len(anchor_paths) != expected:
        raise RuntimeError(
            f"Expected {expected} planned masks, found {len(anchor_paths)}"
        )
    planned = [
        (cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 8).astype(np.uint8)
        for path in anchor_paths
    ]
    operation = spec["operation"]
    segmentation_frames = candidates if operation == "add" else clean
    predictor = build_sam2_video_predictor(args.device)
    reference_index = int(spec["temporal"]["reference_frame"])
    # Seed SAM2 video with the prepared per-frame plan mask, not a static bounding box.
    write_sam_frames(
        segmentation_frames, output_dir / "conditioning" / "sam_finalize_frames"
    )
    state = predictor.init_state(
        video_path=str(output_dir / "conditioning" / "sam_finalize_frames"),
        offload_video_to_cpu=True,
    )
    predictor.add_new_mask(state, reference_index, 1, planned[reference_index] > 0)
    sam_masks = [np.zeros_like(planned[0]) for _ in range(expected)]

    def collect(iterator: Iterable[Any]) -> None:
        for frame_index, _, logits in iterator:
            sam_masks[int(frame_index)] = (
                (logits[0, 0] > 0).to("cpu").numpy().astype(np.uint8)
            )

    import torch

    with (
        torch.inference_mode(),
        torch.autocast("cuda", torch.bfloat16, enabled=args.device.startswith("cuda")),
    ):
        collect(predictor.propagate_in_video(state, start_frame_idx=reference_index))
        if reference_index > 0:
            collect(
                predictor.propagate_in_video(
                    state, start_frame_idx=reference_index, reverse=True
                )
            )
    predictor.reset_state(state)
    masks, reports = stabilize_per_frame_masks(
        clean,
        candidates,
        sam_masks,
        planned,
        args.context_pixels,
        args.change_threshold,
    )
    final_frames: list[Any] = []
    alpha_frames: list[Any] = []
    for index, (clean_frame, candidate, mask) in enumerate(
        zip(clean, candidates, masks)
    ):
        protected = 0
        if operation == "add":
            mask, protected = depth_protect(
                mask, planned[index], depth[index], args.depth_occlusion_margin
            )
        alpha = inward_alpha(mask, args.feather_pixels)
        final_frames.append(composite(clean_frame, candidate, alpha))
        alpha_frames.append(alpha)
        reports[index]["depth_protected_pixels"] = protected
        reports[index]["final_alpha_area"] = int(np.count_nonzero(alpha > 0))

    fps = float(spec["temporal"]["sampling_fps"])
    window_path = output_dir / "pisco_window_dynamic.mp4"
    save_video(final_frames, window_path, fps)
    mask_dir = output_dir / "masking" / "dynamic_masks"
    clear_pngs(mask_dir)
    for index, alpha in enumerate(alpha_frames):
        cv2.imwrite(
            str(mask_dir / f"{index:05d}.png"), np.round(alpha * 255).astype(np.uint8)
        )
    full_video = output_dir / "video.mp4"
    splice_silent_window(
        Path(spec["source_video"]),
        window_path,
        float(spec["temporal"]["window_start_seconds"]),
        expected / fps,
        fps,
        int(spec["full_frame"]["width"]),
        int(spec["full_frame"]["height"]),
        full_video,
    )
    maximum_area = max(report["final_alpha_area"] for report in reports) / float(
        clean[0].shape[0] * clean[0].shape[1]
    )
    mean_coverage = float(np.mean([report["planned_coverage"] for report in reports]))
    report = {
        "status": "pass"
        if maximum_area <= args.maximum_mask_area_fraction
        and mean_coverage >= args.minimum_mean_coverage
        else "reject",
        "sample_id": spec["sample_id"],
        "operation": operation,
        "mask_strategy": "per-frame SAM2 video propagation + bidirectional optical flow + clean/generated change evidence",
        "static_temporal_consensus_used": False,
        "checks": {
            "maximum_mask_area_pass": maximum_area <= args.maximum_mask_area_fraction,
            "minimum_mean_planned_coverage_pass": mean_coverage
            >= args.minimum_mean_coverage,
        },
        "metrics": {
            "maximum_mask_area_fraction": maximum_area,
            "mean_planned_coverage": mean_coverage,
        },
        "thresholds": {
            "maximum_mask_area_fraction": args.maximum_mask_area_fraction,
            "minimum_mean_planned_coverage": args.minimum_mean_coverage,
            "change_threshold": args.change_threshold,
            "depth_occlusion_margin": args.depth_occlusion_margin,
        },
        "frames": reports,
        "provenance": {
            "adaptive_pisco_spec_sha256": sha256(args.spec),
            "raw_roi_sha256": sha256(raw_path),
            "code_sha256": sha256(SCRIPT_PATH),
        },
        "artifacts": {
            "dynamic_window": str(window_path.resolve()),
            "full_video": str(full_video.resolve()),
            "dynamic_masks": str(mask_dir.resolve()),
        },
    }
    write_json(output_dir / "dynamic_qc_report.json", report)
    log(
        f"[{report['status']}] dynamic masks: area={maximum_area:.3%}, coverage={mean_coverage:.3f}"
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    prepare = commands.add_parser("prepare", help="Build tracked PISCO controls")
    prepare.add_argument("--plan", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, default=None)
    prepare.add_argument("--device", default="cuda:0")
    prepare.add_argument("--num-frames", type=int, default=49)
    prepare.add_argument("--width", type=int, default=832)
    prepare.add_argument("--height", type=int, default=480)
    prepare.add_argument(
        "--resize-mode", choices=("center-crop", "letterbox"), default="center-crop"
    )
    prepare.add_argument(
        "--depth-backend",
        choices=("depth-anything", "luminance"),
        default="depth-anything",
    )
    prepare.add_argument("--depth-model", default=DEFAULT_DEPTH_MODEL)
    prepare.add_argument("--depth-batch-size", type=int, default=4)
    prepare.add_argument("--minimum-roi-height-fraction", type=float, default=0.30)
    prepare.add_argument("--maximum-flow-repair-fraction", type=float, default=0.12)
    prepare.add_argument("--maximum-adjacent-area-ratio", type=float, default=2.25)
    prepare.add_argument("--removal-mask-padding-fraction", type=float, default=0.18)
    prepare.add_argument("--minimum-removal-mask-padding", type=int, default=4)
    prepare.add_argument("--maximum-removal-mask-padding", type=int, default=12)
    prepare.add_argument("--removal-inpaint-radius", type=int, default=11)
    prepare.add_argument("--force", action="store_true")

    generate = commands.add_parser("generate", help="Run PISCO from prepared controls")
    generate.add_argument("--spec", type=Path, required=True)
    generate.add_argument("--output-dir", type=Path, default=None)
    generate.add_argument("--seed", type=int, default=1)
    generate.add_argument("--num-inference-steps", type=int, default=50)
    generate.add_argument("--pisco-scale", type=float, default=1.2)
    generate.add_argument("--switch-dit-boundary", type=float, default=0.642)
    generate.add_argument("--offload-mode", choices=("cpu", "disk"), default="disk")
    generate.add_argument("--tiled", action="store_true")
    generate.add_argument("--force", action="store_true")

    finalize = commands.add_parser(
        "finalize", help="Per-frame SAM2/flow/change compositing"
    )
    finalize.add_argument("--spec", type=Path, required=True)
    finalize.add_argument("--output-dir", type=Path, default=None)
    finalize.add_argument("--device", default="cuda:0")
    finalize.add_argument("--context-pixels", type=int, default=10)
    finalize.add_argument("--change-threshold", type=float, default=4.0)
    finalize.add_argument("--depth-occlusion-margin", type=float, default=18.0)
    finalize.add_argument("--feather-pixels", type=float, default=4.0)
    finalize.add_argument("--maximum-mask-area-fraction", type=float, default=0.12)
    finalize.add_argument("--minimum-mean-coverage", type=float, default=0.35)

    args = parser.parse_args()
    return {"prepare": run_prepare, "generate": run_generate, "finalize": run_finalize}[
        args.stage
    ](args)


if __name__ == "__main__":
    raise SystemExit(main())
