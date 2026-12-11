"""Reusable, persistent AnyText2 session for NewsVideoQA anchor edits."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger("newsvideoqa_anytext2")


@dataclass
class AnyText2Session:
    """A model kept resident on one process-visible CUDA device."""

    model: Any
    torch: Any
    anytext2_root: Path
    checkpoint_path: Path
    clip_path: Path
    physical_gpu_index: int
    cuda_device_selector: str
    fp16: bool
    model_load_seconds: float
    repair_sink: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {"current": []}
    )
    inference_count: int = 0


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise ValueError(f"Required file not found: {path}")
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(value: Any) -> str:
    """Return a case-insensitive alphanumeric representation for OCR scoring."""
    return "".join(
        character.casefold() for character in str(value) if character.isalnum()
    )


def transfer_case(source: str, target: str) -> str:
    """Transfer the dominant OCR casing without changing mixed-case targets."""
    letters = "".join(character for character in source if character.isalpha())
    if letters and letters.isupper():
        return target.upper()
    if letters and letters.islower():
        return target.lower()
    if source.istitle():
        return target.title()
    return target


def grounded_target_text(
    plan: dict[str, Any], annotation: dict[str, Any]
) -> tuple[str, str]:
    """Map a token-grounded source edit to the corresponding target token."""
    target = str(annotation["target"])
    grounding = plan.get("phrase_grounding", {})
    if not grounding.get("used_answer_token_fallback"):
        return target, "full_annotation_target"
    grounded = normalize_text(grounding.get("grounding_text", ""))
    answer_tokens = re.findall(r"[^\W_]+", str(annotation.get("answer", "")))
    target_tokens = re.findall(r"[^\W_]+", target)
    if grounded and len(answer_tokens) == len(target_tokens):
        for index, answer_token in enumerate(answer_tokens):
            if normalize_text(answer_token) != grounded:
                continue
            if normalize_text(answer_token) != normalize_text(target_tokens[index]):
                return target_tokens[index], "aligned_changed_target_token"
            break
    return target, "full_target_for_unchanged_or_unaligned_grounding_token"


def relative_bbox(
    full_bbox: list[Any], crop_bbox: list[Any], width: int, height: int
) -> tuple[int, int, int, int]:
    """Convert a full-frame box to a clipped crop-relative box."""
    x1 = max(0, min(width, int(full_bbox[0]) - int(crop_bbox[0])))
    y1 = max(0, min(height, int(full_bbox[1]) - int(crop_bbox[1])))
    x2 = max(x1 + 1, min(width, int(full_bbox[2]) - int(crop_bbox[0])))
    y2 = max(y1 + 1, min(height, int(full_bbox[3]) - int(crop_bbox[1])))
    return x1, y1, x2, y2


def infer_source_style(
    rgb_image: Any,
    phrase_bbox: tuple[int, int, int, int],
    mask_bbox: tuple[int, int, int, int],
) -> dict[str, Any]:
    """Estimate foreground/background color and a polarity-independent glyph mask."""
    import cv2
    import numpy as np

    height, width = rgb_image.shape[:2]
    px1, py1, px2, py2 = phrase_bbox
    mx1, my1, mx2, my2 = mask_bbox
    px1, px2 = sorted((max(0, px1), min(width, px2)))
    py1, py2 = sorted((max(0, py1), min(height, py2)))
    mx1, mx2 = sorted((max(0, mx1), min(width, mx2)))
    my1, my2 = sorted((max(0, my1), min(height, my2)))
    if px2 <= px1 or py2 <= py1:
        raise ValueError("OCR phrase box is empty after clipping to the prepared crop")

    phrase_roi = rgb_image[py1:py2, px1:px2]
    ring_mask = np.zeros((height, width), dtype=np.uint8)
    ring_mask[my1:my2, mx1:mx2] = 255
    ring_mask[py1:py2, px1:px2] = 0
    ring_pixels = rgb_image[ring_mask > 0]
    if len(ring_pixels) < 16:
        border = np.concatenate(
            (
                phrase_roi[0, :, :],
                phrase_roi[-1, :, :],
                phrase_roi[:, 0, :],
                phrase_roi[:, -1, :],
            ),
            axis=0,
        )
        ring_pixels = border
    background_rgb = np.median(ring_pixels, axis=0).round().astype(np.uint8)

    phrase_lab = cv2.cvtColor(phrase_roi, cv2.COLOR_RGB2LAB).astype(np.float32)
    background_lab = cv2.cvtColor(background_rgb.reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[
        0, 0
    ].astype(np.float32)
    distance = np.linalg.norm(phrase_lab - background_lab, axis=2)
    distance_u8 = np.clip(distance, 0, 255).astype(np.uint8)
    threshold, local_glyph = cv2.threshold(
        distance_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    if min(local_glyph.shape) >= 3:
        local_glyph = cv2.morphologyEx(
            local_glyph,
            cv2.MORPH_OPEN,
            np.ones((2, 2), dtype=np.uint8),
            iterations=1,
        )
    initial_occupancy = float((local_glyph > 0).mean())
    if initial_occupancy > 0.72 and phrase_roi.size >= 9:
        samples = phrase_lab.reshape(-1, 3).astype(np.float32)
        _, labels, centers = cv2.kmeans(
            samples,
            3,
            None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2),
            5,
            cv2.KMEANS_PP_CENTERS,
        )
        center_distance = np.linalg.norm(centers - background_lab, axis=1)
        if float(center_distance.min()) > 30.0:
            counts = np.bincount(labels.reshape(-1), minlength=len(centers))
            background_lab = centers[int(counts.argmax())]
            background_rgb = cv2.cvtColor(
                np.clip(background_lab, 0, 255).astype(np.uint8).reshape(1, 1, 3),
                cv2.COLOR_LAB2RGB,
            )[0, 0]
            distance = np.linalg.norm(phrase_lab - background_lab, axis=2)
            distance_u8 = np.clip(distance, 0, 255).astype(np.uint8)
            threshold, local_glyph = cv2.threshold(
                distance_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            if min(local_glyph.shape) >= 3:
                local_glyph = cv2.morphologyEx(
                    local_glyph,
                    cv2.MORPH_OPEN,
                    np.ones((2, 2), dtype=np.uint8),
                    iterations=1,
                )
    foreground_count = int((local_glyph > 0).sum())
    occupancy = foreground_count / max(1, local_glyph.size)
    contrast = float(np.median(distance[local_glyph > 0])) if foreground_count else 0.0
    reliable = foreground_count >= max(20, round(local_glyph.size * 0.015))
    reliable = reliable and 0.015 <= occupancy <= 0.90 and contrast >= 12.0

    glyph_mask = np.zeros((height, width), dtype=np.uint8)
    glyph_mask[py1:py2, px1:px2] = local_glyph
    source_region_mask = np.zeros((height, width), dtype=np.uint8)
    source_region_mask[py1:py2, px1:px2] = 255
    if reliable:
        core_threshold = max(
            float(threshold), float(np.percentile(distance[local_glyph > 0], 45))
        )
        core_pixels = phrase_roi[(local_glyph > 0) & (distance >= core_threshold)]
        if len(core_pixels) < 10:
            core_pixels = phrase_roi[local_glyph > 0]
        foreground_rgb = np.median(core_pixels, axis=0).round().astype(np.uint8)
        conditioned_rgb = np.clip(foreground_rgb.astype(int), 10, 255)
    else:
        foreground_rgb = np.array([0, 0, 0], dtype=np.uint8)
        conditioned_rgb = None

    return {
        "glyph_mask": glyph_mask,
        "source_region_mask": source_region_mask,
        "foreground_rgb": [int(value) for value in foreground_rgb],
        "conditioned_rgb": (
            [int(value) for value in conditioned_rgb]
            if conditioned_rgb is not None
            else None
        ),
        "background_rgb": [int(value) for value in background_rgb],
        "foreground_occupancy": occupancy,
        "foreground_background_lab_distance": contrast,
        "segmentation_threshold": float(threshold),
        "reliable": reliable,
    }


def legacy_font_hint(rgb_image: Any, position_mask: Any) -> Any:
    """Preserve the original bright, low-chroma eligibility check."""
    import cv2
    import numpy as np

    minimum = rgb_image.min(axis=2).astype(np.int16)
    chroma = rgb_image.max(axis=2).astype(np.int16) - minimum
    glyph = ((minimum >= 175) & (chroma <= 70) & (position_mask > 0)).astype(
        np.uint8
    ) * 255
    glyph = cv2.morphologyEx(
        glyph, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8), iterations=1
    )
    if int((glyph > 0).sum()) < 100:
        raise ValueError(
            "Could not extract enough bright source glyph pixels for font mimicry"
        )
    return glyph


def scaled_model_size(
    width: int, height: int, phrase_height: int, target_glyph_height: int
) -> tuple[int, int, float]:
    """Upscale small source text while respecting AnyText2's 1024-pixel limit."""
    import math

    requested_scale = max(1.0, target_glyph_height / max(1, phrase_height))
    requested_scale = min(requested_scale, 1024 / max(width, height))
    scaled_width = max(64, min(1024, math.floor(width * requested_scale / 64) * 64))
    scaled_height = max(64, min(1024, math.floor(height * requested_scale / 64) * 64))
    effective_scale = min(scaled_width / width, scaled_height / height)
    return scaled_width, scaled_height, effective_scale


def source_relative_text_position_mask(
    *,
    edit_mask: Any,
    phrase_bbox: tuple[int, int, int, int],
    source_text: str,
    target_text: str,
    text_size_scale: float,
    reference_font_path: Path,
) -> tuple[Any, dict[str, Any]]:
    """Fit a target placement box at a requested scale relative to source text."""
    import cv2
    import numpy as np
    from PIL import ImageFont

    edit_coordinates = cv2.findNonZero(np.where(edit_mask > 0, 255, 0).astype(np.uint8))
    if edit_coordinates is None:
        raise ValueError("Cannot size text without a non-empty edit mask")
    edit_x, edit_y, edit_width, edit_height = cv2.boundingRect(edit_coordinates)
    edit_x2 = edit_x + edit_width
    edit_y2 = edit_y + edit_height
    px1, py1, px2, py2 = phrase_bbox
    phrase_width = max(1, px2 - px1)
    phrase_height = max(1, py2 - py1)

    reference_font = ImageFont.truetype(str(reference_font_path), 100)

    def reference_width(text: str) -> int:
        bounds = reference_font.getbbox(text or " ")
        return max(1, bounds[2] - bounds[0])

    source_reference_width = reference_width(source_text)
    target_reference_width = reference_width(target_text)
    target_to_source_width_ratio = target_reference_width / source_reference_width
    requested_width = max(
        1,
        round(phrase_width * target_to_source_width_ratio * text_size_scale),
    )
    requested_height = max(1, round(phrase_height * text_size_scale))
    center_x = (px1 + px2) / 2
    center_y = (py1 + py2) / 2

    def bounded_span(
        center: float, requested_size: int, lower: int, upper: int
    ) -> tuple[int, int]:
        available = max(1, upper - lower)
        actual_size = min(requested_size, available)
        start = round(center - actual_size / 2)
        start = min(max(start, lower), upper - actual_size)
        return start, start + actual_size

    text_x1, text_x2 = bounded_span(center_x, requested_width, edit_x, edit_x2)
    text_y1, text_y2 = bounded_span(center_y, requested_height, edit_y, edit_y2)
    text_mask = np.zeros_like(edit_mask, dtype=np.uint8)
    text_mask[text_y1:text_y2, text_x1:text_x2] = 255
    requested_x1 = round(center_x - requested_width / 2)
    requested_y1 = round(center_y - requested_height / 2)
    actual_width = text_x2 - text_x1
    actual_height = text_y2 - text_y1
    return text_mask, {
        "enabled": True,
        "text_size_scale": text_size_scale,
        "reference_font_path": str(reference_font_path),
        "target_to_source_reference_width_ratio": target_to_source_width_ratio,
        "source_phrase_bbox_crop_pixels": [px1, py1, px2, py2],
        "edit_bbox_crop_pixels": [edit_x, edit_y, edit_x2, edit_y2],
        "requested_bbox_crop_pixels": [
            requested_x1,
            requested_y1,
            requested_x1 + requested_width,
            requested_y1 + requested_height,
        ],
        "actual_bbox_crop_pixels": [text_x1, text_y1, text_x2, text_y2],
        "requested_size_pixels": [requested_width, requested_height],
        "actual_size_pixels": [actual_width, actual_height],
        "shifted_within_edit_mask": (
            text_x1 != requested_x1 or text_y1 != requested_y1
        ),
        "clipped_to_edit_mask": (
            actual_width != requested_width or actual_height != requested_height
        ),
    }


def levenshtein_distance(first: str, second: str) -> int:
    if len(first) < len(second):
        first, second = second, first
    previous = list(range(len(second) + 1))
    for row, first_character in enumerate(first, start=1):
        current = [row]
        for column, second_character in enumerate(second, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (first_character != second_character),
                )
            )
        previous = current
    return previous[-1]


def recognize_candidate(
    session: AnyText2Session, candidate_rgb: Any, position_mask: Any
) -> tuple[str | None, float | None]:
    """Recognize the generated position with AnyText2's resident OCR model."""
    import cv2
    import numpy as np

    recognizer = getattr(session.model.model, "cn_recognizer", None)
    if recognizer is None:
        return None, None
    coordinates = cv2.findNonZero(np.where(position_mask > 0, 255, 0).astype(np.uint8))
    if coordinates is None:
        return None, None
    x, y, width, height = cv2.boundingRect(coordinates)
    candidate_bgr = cv2.cvtColor(candidate_rgb, cv2.COLOR_RGB2BGR)
    roi = candidate_bgr[y : y + height, x : x + width]
    if roi.size == 0:
        return None, None
    tensor = session.torch.from_numpy(roi.copy()).permute(2, 0, 1).float().cuda(0)
    with session.torch.inference_mode():
        predictions, _ = recognizer.pred_imglist([tensor])
        probabilities = predictions[0].softmax(dim=1)
        order, indices = recognizer.decode(predictions[0])
    text = recognizer.get_text(order)
    confidence = (
        float(probabilities[indices].max(dim=1).values.mean().item())
        if len(indices)
        else 0.0
    )
    return text, confidence


def candidate_foreground_color(
    candidate_rgb: Any, position_mask: Any, background_rgb: list[int]
) -> list[int] | None:
    """Estimate the generated foreground color for style-aware selection."""
    import cv2
    import numpy as np

    coordinates = cv2.findNonZero(np.where(position_mask > 0, 255, 0).astype(np.uint8))
    if coordinates is None:
        return None
    x, y, width, height = cv2.boundingRect(coordinates)
    roi = candidate_rgb[y : y + height, x : x + width]
    roi_lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB).astype(np.float32)
    background = np.asarray(background_rgb, dtype=np.uint8).reshape(1, 1, 3)
    background_lab = cv2.cvtColor(background, cv2.COLOR_RGB2LAB)[0, 0].astype(
        np.float32
    )
    distance = np.linalg.norm(roi_lab - background_lab, axis=2)
    if not distance.size:
        return None
    threshold = max(12.0, float(np.percentile(distance, 65)))
    pixels = roi[distance >= threshold]
    if len(pixels) < 10:
        return None
    color = np.median(pixels, axis=0).round().astype(int)
    return [int(value) for value in color]


def render_deterministic_fallback(
    *,
    rgb_image: Any,
    source_glyph_mask: Any,
    position_mask: Any,
    target: str,
    foreground_rgb: list[int],
    source_occupancy: float,
    unicode_font_path: Path | None = None,
    fit_width_ratio: float = 0.94,
    fit_height_ratio: float = 0.84,
) -> tuple[Any, dict[str, Any]]:
    """Inpaint source glyphs and render a fitted local-font fallback."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    coordinates = cv2.findNonZero(np.where(position_mask > 0, 255, 0).astype(np.uint8))
    if coordinates is None:
        raise ValueError("Cannot render deterministic fallback without a position")
    x, y, width, height = cv2.boundingRect(coordinates)
    glyph = np.where(source_glyph_mask > 0, 255, 0).astype(np.uint8)
    dilation = max(3, round(height * 0.055))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * dilation + 1, 2 * dilation + 1)
    )
    inpaint_mask = cv2.dilate(glyph, kernel, iterations=1)
    cleaned_bgr = cv2.inpaint(
        cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR),
        inpaint_mask,
        max(2, dilation),
        cv2.INPAINT_TELEA,
    )
    cleaned_rgb = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2RGB)

    if any(ord(character) > 127 for character in target):
        if unicode_font_path is None or not unicode_font_path.is_file():
            raise ValueError("A Unicode font is required for the non-ASCII target")
        font_candidates = [unicode_font_path]
    else:
        font_candidates = []
        for name in (
            "LiberationSans-Regular.ttf",
            "LiberationSans-Bold.ttf",
            "DejaVuSansCondensed.ttf",
            "DejaVuSansCondensed-Bold.ttf",
        ):
            try:
                font_candidates.append(Path(ImageFont.truetype(name, 12).path))
            except OSError:
                continue
        if not font_candidates and unicode_font_path and unicode_font_path.is_file():
            font_candidates.append(unicode_font_path)
    if not font_candidates:
        raise ValueError(
            "No local TrueType font is available for deterministic fallback"
        )

    maximum_width = max(1, round(width * fit_width_ratio))
    maximum_height = max(1, round(height * fit_height_ratio))
    probe = Image.new("L", (max(64, width), max(64, height)), 0)
    probe_draw = ImageDraw.Draw(probe)
    fitted: list[tuple[float, Path, Any, tuple[int, int, int, int]]] = []
    for font_path in font_candidates:
        low, high = 4, max(5, height * 2)
        while low < high:
            middle = (low + high + 1) // 2
            font = ImageFont.truetype(str(font_path), middle)
            bounds = probe_draw.textbbox((0, 0), target, font=font)
            text_width = bounds[2] - bounds[0]
            text_height = bounds[3] - bounds[1]
            if text_width <= maximum_width and text_height <= maximum_height:
                low = middle
            else:
                high = middle - 1
        font = ImageFont.truetype(str(font_path), low)
        bounds = probe_draw.textbbox((0, 0), target, font=font)
        text_width = max(1, bounds[2] - bounds[0])
        text_height = max(1, bounds[3] - bounds[1])
        test_mask = Image.new("L", (text_width + 4, text_height + 4), 0)
        ImageDraw.Draw(test_mask).text(
            (2 - bounds[0], 2 - bounds[1]), target, fill=255, font=font
        )
        rendered_occupancy = float((np.asarray(test_mask) > 0).mean())
        fitted.append(
            (
                abs(rendered_occupancy - source_occupancy),
                font_path,
                font,
                bounds,
            )
        )
    _, selected_font_path, selected_font, bounds = min(
        fitted, key=lambda item: (item[0], str(item[1]))
    )
    text_width = bounds[2] - bounds[0]
    text_height = bounds[3] - bounds[1]
    text_x = x + (width - text_width) / 2 - bounds[0]
    text_y = y + (height - text_height) / 2 - bounds[1]
    rendered = Image.fromarray(cleaned_rgb)
    ImageDraw.Draw(rendered).text(
        (round(text_x), round(text_y)),
        target,
        font=selected_font,
        fill=tuple(int(value) for value in foreground_rgb),
    )
    return np.asarray(rendered, dtype=np.uint8), {
        "font_path": str(selected_font_path),
        "font_size": selected_font.size,
        "fit_width_ratio": fit_width_ratio,
        "fit_height_ratio": fit_height_ratio,
        "inpaint_dilation_pixels": dilation,
        "position_bbox": [x, y, x + width, y + height],
    }


def labeled_panel(image: Any, label: str, width: int, height: int) -> Any:
    import cv2

    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LANCZOS4)
    panel = resized.copy()
    cv2.rectangle(panel, (0, 0), (min(width, 12 + len(label) * 13), 34), (0, 0, 0), -1)
    cv2.putText(
        panel,
        label,
        (8, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return panel


def load_session(
    *,
    anytext2_root: Path,
    physical_gpu_index: int,
    cuda_device_selector: str,
    fp16: bool,
) -> AnyText2Session:
    """Load AnyText2 once; call before importing torch anywhere in the process."""
    anytext2_root = anytext2_root.expanduser().resolve()
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_device_selector
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    import torch

    checkpoint_path = require_file(anytext2_root / "models" / "anytext_v2.0.ckpt")
    clip_path = require_file(
        anytext2_root / "models" / "clip-vit-large-patch14" / "pytorch_model.bin"
    )
    config_path = require_file(anytext2_root / "models_yaml" / "anytext2_sd15.yaml")
    font_path = require_file(anytext2_root / "font" / "Arial_Unicode.ttf")
    if not torch.cuda.is_available():
        raise ValueError(f"CUDA is unavailable for selector {cuda_device_selector!r}")
    if torch.cuda.device_count() != 1:
        raise ValueError(
            f"Expected one process-visible GPU, found {torch.cuda.device_count()}"
        )

    if str(anytext2_root) not in sys.path:
        sys.path.insert(0, str(anytext2_root))
    previous_cwd = Path.cwd()
    os.chdir(anytext2_root)
    try:
        from ms_wrapper import AnyText2Model

        LOGGER.info(
            "Loading persistent AnyText2 model on physical GPU %d via %s (%s)",
            physical_gpu_index,
            cuda_device_selector,
            torch.cuda.get_device_name(0),
        )
        load_started = time.monotonic()
        model = AnyText2Model(
            model_dir=str(anytext2_root / "models"),
            use_fp16=fp16,
            use_translator=False,
            font_path=str(font_path),
            cfg_path=str(config_path),
            model_path=str(checkpoint_path),
        ).cuda(0)
        model_load_seconds = time.monotonic() - load_started
    finally:
        os.chdir(previous_cwd)

    session = AnyText2Session(
        model=model,
        torch=torch,
        anytext2_root=anytext2_root,
        checkpoint_path=checkpoint_path,
        clip_path=clip_path,
        physical_gpu_index=physical_gpu_index,
        cuda_device_selector=cuda_device_selector,
        fp16=fp16,
        model_load_seconds=model_load_seconds,
    )

    # Repair two optional font-mimic edge cases in the released wrapper without
    # altering vendor files or weights. The sink is reset for each inference.
    embedding_manager = model.model.embedding_manager
    original_encode_text = embedding_manager.encode_text

    def compatible_encode_text(text_info: dict[str, Any]) -> Any:
        repairs = session.repair_sink["current"]
        mimic_images = embedding_manager.font_hint_mimic_imgs
        required_lines = list(text_info.get("n_lines", []))
        if mimic_images is not None:
            padded = [list(batch) for batch in mimic_images]
            while len(padded) < len(required_lines):
                padded.append([])
            changed = False
            original_shape = [len(batch) for batch in mimic_images]
            for batch_index, line_count in enumerate(required_lines):
                while len(padded[batch_index]) < int(line_count):
                    padded[batch_index].append(None)
                    changed = True
            if changed:
                repairs.append(
                    {
                        "required_lines": required_lines,
                        "original_mimic_shape": original_shape,
                        "padded_mimic_shape": [len(batch) for batch in padded],
                    }
                )
                embedding_manager.font_hint_mimic_imgs = padded
            reference = text_info["positions"][0]
            dtype_casts = 0
            for batch_index, batch in enumerate(padded):
                for line_index, mimic_image in enumerate(batch):
                    if mimic_image is not None and (
                        mimic_image.dtype != reference.dtype
                        or mimic_image.device != reference.device
                    ):
                        padded[batch_index][line_index] = mimic_image.to(
                            device=reference.device, dtype=reference.dtype
                        )
                        dtype_casts += 1
            if dtype_casts:
                repairs.append(
                    {
                        "font_mimic_tensors_cast_to_conditioning_dtype": dtype_casts,
                        "conditioning_dtype": str(reference.dtype),
                    }
                )
                embedding_manager.font_hint_mimic_imgs = padded
        return original_encode_text(text_info)

    embedding_manager.encode_text = compatible_encode_text
    LOGGER.info("Persistent model loaded in %.2fs", model_load_seconds)
    return session


def edit_anchor(
    *,
    session: AnyText2Session,
    prepared_dir: Path,
    output_dir: Path,
    seed: int,
    ddim_steps: int,
    strength: float,
    attnx_scale: float,
    cfg_scale: float,
    disable_font_mimic: bool = False,
    optimized: bool = False,
    candidate_count: int = 1,
    target_glyph_height: int = 48,
    text_size_scale: float | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Edit one prepared anchor using an already loaded session."""
    import cv2
    import numpy as np

    torch = session.torch
    prepared_dir = prepared_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise ValueError(f"Output already exists; refusing to overwrite: {output_dir}")
    plan_path = require_file(prepared_dir / "edit_plan.json")
    crop_path = require_file(prepared_dir / "anchor_context_crop.png")
    crop_mask_path = require_file(prepared_dir / "anchor_context_mask.png")
    anchor_path = require_file(prepared_dir / "anchor_original.png")
    full_mask_path = require_file(prepared_dir / "anchor_mask.png")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan.get("mode") != "dry_run_plan_only":
        raise ValueError(f"Unexpected preparation mode in {plan_path}")
    annotation = plan.get("annotation")
    if not isinstance(annotation, dict) or not annotation.get("target"):
        raise ValueError(f"Preparation plan has no target annotation: {plan_path}")
    crop_bbox = plan.get("anchor", {}).get("context_crop_bbox_pixels")
    if not isinstance(crop_bbox, list) or len(crop_bbox) != 4:
        raise ValueError(f"Preparation plan has no valid context crop: {plan_path}")

    original_crop_bgr = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
    position_mask = cv2.imread(str(crop_mask_path), cv2.IMREAD_GRAYSCALE)
    original_anchor_bgr = cv2.imread(str(anchor_path), cv2.IMREAD_COLOR)
    full_mask = cv2.imread(str(full_mask_path), cv2.IMREAD_GRAYSCALE)
    if any(
        value is None
        for value in (original_crop_bgr, position_mask, original_anchor_bgr, full_mask)
    ):
        raise ValueError("OpenCV could not read one or more prepared images")
    original_crop_rgb = cv2.cvtColor(original_crop_bgr, cv2.COLOR_BGR2RGB)
    position_mask = np.where(position_mask > 127, 255, 0).astype(np.uint8)
    original_height, original_width = original_crop_bgr.shape[:2]
    anchor_plan = plan.get("anchor", {})
    phrase_full_bbox = anchor_plan.get("phrase_bbox_pixels")
    mask_full_bbox = anchor_plan.get("mask_bbox_pixels")
    if not isinstance(phrase_full_bbox, list) or len(phrase_full_bbox) != 4:
        raise ValueError("Preparation plan has no valid phrase box")
    if not isinstance(mask_full_bbox, list) or len(mask_full_bbox) != 4:
        raise ValueError("Preparation plan has no valid mask box")
    phrase_bbox = relative_bbox(
        phrase_full_bbox, crop_bbox, original_width, original_height
    )
    mask_bbox = relative_bbox(
        mask_full_bbox, crop_bbox, original_width, original_height
    )
    style = infer_source_style(original_crop_rgb, phrase_bbox, mask_bbox)
    if str(plan.get("dataset", "")) == "ViTeX-Dataset":
        # A neighboring word can fall inside the box but outside the ViTeX mask.
        style["glyph_mask"] = cv2.bitwise_and(style["glyph_mask"], position_mask)
        style["source_region_mask"] = position_mask.copy()
    source_words = anchor_plan.get("matched_words")
    source_text = (
        " ".join(str(word) for word in source_words)
        if isinstance(source_words, list) and source_words
        else str(annotation["answer"])
    )
    if optimized:
        selected_target, target_selection_policy = grounded_target_text(
            plan, annotation
        )
        target = transfer_case(source_text, selected_target)
    else:
        target = str(annotation["target"])
        target_selection_policy = "legacy_full_annotation_target"

    if text_size_scale is None:
        text_position_mask = position_mask
        text_position_details: dict[str, Any] = {
            "enabled": False,
            "text_size_scale": None,
            "policy": "legacy_shared_edit_and_text_position_mask",
        }
    else:
        text_position_mask, text_position_details = source_relative_text_position_mask(
            edit_mask=position_mask,
            phrase_bbox=phrase_bbox,
            source_text=source_text,
            target_text=target,
            text_size_scale=text_size_scale,
            reference_font_path=require_file(
                session.anytext2_root / "font" / "Arial_Unicode.ttf"
            ),
        )
        text_position_details["policy"] = (
            "source_relative_font_metrics_with_separate_edit_mask"
        )

    font_mimic_fallback_reason: str | None = None
    source_glyph_mask = style["glyph_mask"]
    source_region_mask = style["source_region_mask"]
    if optimized:
        if not style["reliable"]:
            font_mimic_fallback_reason = (
                "Source style segmentation was low-confidence; AnyText2 adaptive "
                "font extraction was still attempted from the exact OCR phrase box"
            )
    elif not disable_font_mimic:
        try:
            source_glyph_mask = legacy_font_hint(original_crop_rgb, position_mask)
            source_region_mask = position_mask
        except ValueError as exc:
            source_glyph_mask = np.zeros_like(position_mask)
            disable_font_mimic = True
            font_mimic_fallback_reason = str(exc)
            LOGGER.warning(
                "Font mimic unavailable for %s; using AnyText2 default font: %s",
                plan["video_id"],
                exc,
            )

    phrase_height = phrase_bbox[3] - phrase_bbox[1]
    if optimized:
        model_width, model_height, effective_scale = scaled_model_size(
            original_width, original_height, phrase_height, target_glyph_height
        )
    else:
        model_width, model_height, effective_scale = (
            original_width,
            original_height,
            1.0,
        )
    model_crop_rgb = cv2.resize(
        original_crop_rgb,
        (model_width, model_height),
        interpolation=cv2.INTER_LANCZOS4,
    )
    model_crop_bgr = cv2.cvtColor(model_crop_rgb, cv2.COLOR_RGB2BGR)
    model_text_position_mask = cv2.resize(
        text_position_mask,
        (model_width, model_height),
        interpolation=cv2.INTER_NEAREST,
    )
    model_text_coordinates = cv2.findNonZero(model_text_position_mask)
    if model_text_coordinates is None:
        raise ValueError("Text placement mask became empty after model resizing")
    model_text_x, model_text_y, model_text_width, model_text_height = cv2.boundingRect(
        model_text_coordinates
    )
    text_position_details["model_bbox_pixels"] = [
        model_text_x,
        model_text_y,
        model_text_x + model_text_width,
        model_text_y + model_text_height,
    ]
    model_source_region_mask = cv2.resize(
        source_region_mask,
        (model_width, model_height),
        interpolation=cv2.INTER_NEAREST,
    )
    model_source_glyph_mask = cv2.resize(
        source_glyph_mask,
        (model_width, model_height),
        interpolation=cv2.INTER_NEAREST,
    )
    if disable_font_mimic:
        font_hint_images: list[Any] = [None]
        font_hint_masks: list[Any] = [None]
    else:
        font_hint_images = [model_crop_bgr]
        font_hint_masks = [model_source_region_mask]

    dataset_name = str(plan.get("dataset", ""))
    if optimized and dataset_name == "ViTeX-Dataset":
        image_prompt = (
            "natural video scene text, matching the original text color, font, "
            "capitalization, alignment, surface, lighting, and perspective"
        )
    elif optimized:
        image_prompt = (
            "television news graphic, matching the original text color, font, "
            "capitalization, alignment, and background"
        )
    else:
        image_prompt = "television news broadcast graphic with a red headline banner"
    input_data = {
        "img_prompt": image_prompt,
        "text_prompt": f'"{target}"',
        "seed": seed,
        "draw_pos": np.repeat(model_text_position_mask[..., None], 3, axis=2),
        "ori_image": model_crop_rgb,
    }
    parameters = {
        "mode": "edit",
        "sort_priority": "↕",
        "show_debug": False,
        "revise_pos": False,
        "image_count": 1,
        "ddim_steps": ddim_steps,
        "image_width": model_width,
        "image_height": model_height,
        "strength": strength,
        "attnx_scale": attnx_scale,
        "font_hollow": False,
        "cfg_scale": cfg_scale,
        "eta": 0.0,
        "a_prompt": (
            "best quality, highly legible text, clean text edges, clear strokes, "
            + (
                "preserve the original scene, surface, lighting, and perspective"
                if dataset_name == "ViTeX-Dataset"
                else "preserve the television graphic"
            )
        ),
        "n_prompt": (
            "low resolution, unreadable text, distorted letters, misspelled words, "
            "changed layout, watermark"
        ),
        "base_model_path": "",
        "lora_path_ratio": "",
        "glyline_font_path": ["None"],
        "font_hint_image": font_hint_images,
        "font_hint_mask": font_hint_masks,
        "text_colors": (
            ",".join(str(value) for value in style["conditioned_rgb"])
            if optimized and style["conditioned_rgb"] is not None
            else "500,500,500"
        ),
    }
    model_was_reused = session.inference_count > 0
    torch.cuda.reset_peak_memory_stats(0)
    inference_started = time.monotonic()
    candidate_count = max(1, candidate_count if optimized else 1)
    candidate_images: list[Any] = []
    candidate_records: list[dict[str, Any]] = []
    all_compatibility_repairs: list[dict[str, Any]] = []
    selected_return_code = 0
    selected_warning = ""
    selected_debug_info: Any = ""
    target_normalized = normalize_text(target)
    source_normalized = normalize_text(source_text)
    for candidate_index in range(candidate_count):
        candidate_seed = (seed + candidate_index * 1_000_003) % (2**31 - 1)
        input_data["seed"] = candidate_seed
        session.repair_sink["current"] = []
        previous_cwd = Path.cwd()
        os.chdir(session.anytext2_root)
        try:
            with torch.inference_mode():
                results, return_code, warning, debug_info = session.model(
                    input_data, **parameters
                )
        finally:
            os.chdir(previous_cwd)
        session.inference_count += 1
        all_compatibility_repairs.extend(session.repair_sink["current"])
        if return_code < 0 or not results:
            candidate_records.append(
                {
                    "index": candidate_index,
                    "seed": candidate_seed,
                    "status": "inference_failed",
                    "return_code": return_code,
                    "warning": warning,
                }
            )
            continue
        candidate_rgb = np.asarray(results[0], dtype=np.uint8)
        if candidate_rgb.ndim != 3 or candidate_rgb.shape[2] != 3:
            candidate_records.append(
                {
                    "index": candidate_index,
                    "seed": candidate_seed,
                    "status": "invalid_shape",
                    "shape": list(candidate_rgb.shape),
                }
            )
            continue
        recognized_text, ocr_confidence = recognize_candidate(
            session, candidate_rgb, model_text_position_mask
        )
        recognized_normalized = normalize_text(recognized_text or "")
        edit_distance = (
            levenshtein_distance(recognized_normalized, target_normalized)
            if recognized_text is not None
            else len(target_normalized)
        )
        normalized_edit_distance = edit_distance / max(1, len(target_normalized))
        generated_rgb = candidate_foreground_color(
            candidate_rgb, model_text_position_mask, style["background_rgb"]
        )
        if generated_rgb is not None and style["conditioned_rgb"] is not None:
            color_distance = float(
                np.linalg.norm(
                    np.asarray(generated_rgb, dtype=np.float32)
                    - np.asarray(style["conditioned_rgb"], dtype=np.float32)
                )
            )
        else:
            color_distance = None
        source_residual = bool(
            source_normalized
            and source_normalized != target_normalized
            and source_normalized not in target_normalized
            and source_normalized in recognized_normalized
        )
        score = (
            normalized_edit_distance * 10.0
            + (3.0 if source_residual else 0.0)
            + ((color_distance or 0.0) / 255.0)
            - (0.25 * (ocr_confidence or 0.0))
        )
        candidate_images.append(candidate_rgb)
        candidate_records.append(
            {
                "index": candidate_index,
                "method": "anytext2",
                "seed": candidate_seed,
                "status": "completed",
                "ocr_text": recognized_text,
                "ocr_confidence": ocr_confidence,
                "normalized_edit_distance": normalized_edit_distance,
                "source_text_residual_detected": source_residual,
                "estimated_foreground_rgb": generated_rgb,
                "source_color_distance_rgb": color_distance,
                "selection_score": score,
                "return_code": return_code,
                "warning": warning,
                "_image_index": len(candidate_images) - 1,
                "_debug_info": debug_info,
            }
        )
    exact_anytext_candidate = any(
        normalize_text(record.get("ocr_text") or "") == target_normalized
        and not record.get("source_text_residual_detected", False)
        for record in candidate_records
        if record.get("status") == "completed"
    )
    aligned_token_edit = target_selection_policy == "aligned_changed_target_token"
    if (
        optimized
        and (style["reliable"] or len(target) > 20)
        and (not exact_anytext_candidate or aligned_token_edit)
    ):
        try:
            fallback_rgb, fallback_details = render_deterministic_fallback(
                rgb_image=model_crop_rgb,
                source_glyph_mask=model_source_glyph_mask,
                position_mask=model_text_position_mask,
                target=target,
                foreground_rgb=(style["conditioned_rgb"] or style["foreground_rgb"]),
                source_occupancy=float(style["foreground_occupancy"]),
                unicode_font_path=require_file(
                    session.anytext2_root / "font" / "Arial_Unicode.ttf"
                ),
                fit_width_ratio=0.98 if text_size_scale is not None else 0.94,
                fit_height_ratio=0.98 if text_size_scale is not None else 0.84,
            )
            recognized_text, ocr_confidence = recognize_candidate(
                session, fallback_rgb, model_text_position_mask
            )
            recognized_normalized = normalize_text(recognized_text or "")
            normalized_edit_distance = levenshtein_distance(
                recognized_normalized, target_normalized
            ) / max(1, len(target_normalized))
            source_residual = bool(
                source_normalized
                and source_normalized != target_normalized
                and source_normalized not in target_normalized
                and source_normalized in recognized_normalized
            )
            generated_rgb = candidate_foreground_color(
                fallback_rgb, model_text_position_mask, style["background_rgb"]
            )
            if generated_rgb is not None and style["conditioned_rgb"] is not None:
                color_distance = float(
                    np.linalg.norm(
                        np.asarray(generated_rgb, dtype=np.float32)
                        - np.asarray(style["conditioned_rgb"], dtype=np.float32)
                    )
                )
            else:
                color_distance = None
            score = (
                normalized_edit_distance * 10.0
                + (3.0 if source_residual else 0.0)
                + ((color_distance or 0.0) / 255.0)
                - (0.25 * (ocr_confidence or 0.0))
                - (0.35 if aligned_token_edit else 0.0)
            )
            candidate_images.append(fallback_rgb)
            candidate_records.append(
                {
                    "index": candidate_count,
                    "method": "deterministic_inpaint_and_render",
                    "seed": None,
                    "status": "completed",
                    "ocr_text": recognized_text,
                    "ocr_confidence": ocr_confidence,
                    "normalized_edit_distance": normalized_edit_distance,
                    "source_text_residual_detected": source_residual,
                    "estimated_foreground_rgb": generated_rgb,
                    "source_color_distance_rgb": color_distance,
                    "selection_score": score,
                    "return_code": 0,
                    "warning": "",
                    "fallback_details": fallback_details,
                    "_image_index": len(candidate_images) - 1,
                    "_debug_info": {},
                }
            )
        except (OSError, ValueError) as exc:
            candidate_records.append(
                {
                    "index": candidate_count,
                    "method": "deterministic_inpaint_and_render",
                    "seed": None,
                    "status": "fallback_failed",
                    "warning": f"{type(exc).__name__}: {exc}",
                }
            )
    completed_candidates = [
        record for record in candidate_records if record["status"] == "completed"
    ]
    if not completed_candidates:
        raise ValueError(f"All {candidate_count} AnyText2 candidates failed")
    deterministic_candidates = [
        record
        for record in completed_candidates
        if record.get("method") == "deterministic_inpaint_and_render"
    ]
    if not exact_anytext_candidate and deterministic_candidates:
        selected_record = deterministic_candidates[-1]
    else:
        selected_record = min(
            completed_candidates,
            key=lambda record: (record["selection_score"], record["index"]),
        )
    selected_record["selected"] = True
    selected_image_index = int(selected_record.pop("_image_index"))
    selected_debug_info = selected_record.pop("_debug_info")
    for record in completed_candidates:
        if record is not selected_record:
            record.pop("_image_index", None)
            record.pop("_debug_info", None)
            record["selected"] = False
    selected_return_code = int(selected_record["return_code"])
    selected_warning = str(selected_record["warning"])
    selected_ocr_normalized = normalize_text(selected_record.get("ocr_text") or "")
    quality_gate_passed = (
        selected_ocr_normalized == target_normalized
        and not selected_record["source_text_residual_detected"]
    )
    edited_crop_rgb = candidate_images[selected_image_index]
    inference_seconds = time.monotonic() - inference_started
    peak_vram_bytes = int(torch.cuda.max_memory_allocated(0))
    edited_crop_bgr = cv2.cvtColor(edited_crop_rgb, cv2.COLOR_RGB2BGR)
    restored_crop_bgr = cv2.resize(
        edited_crop_bgr,
        (original_width, original_height),
        interpolation=cv2.INTER_LANCZOS4,
    )
    x1, y1, x2, y2 = (int(value) for value in crop_bbox)
    if (x2 - x1, y2 - y1) != (original_width, original_height):
        raise ValueError(
            "Prepared crop dimensions do not agree with context_crop_bbox_pixels"
        )
    crop_alpha = position_mask.astype(np.float32) / 255.0
    crop_alpha = cv2.GaussianBlur(crop_alpha, (5, 5), 0.8)[..., None]
    composite_crop = (
        (
            original_crop_bgr.astype(np.float32) * (1.0 - crop_alpha)
            + restored_crop_bgr.astype(np.float32) * crop_alpha
        )
        .clip(0, 255)
        .astype(np.uint8)
    )
    anchor_edited = original_anchor_bgr.copy()
    anchor_edited[y1:y2, x1:x2] = composite_crop
    panel_width, panel_height = 640, round(640 * original_height / original_width)
    comparison = np.concatenate(
        [
            labeled_panel(
                original_crop_bgr, "Original anchor crop", panel_width, panel_height
            ),
            labeled_panel(
                restored_crop_bgr, "Raw AnyText2 result", panel_width, panel_height
            ),
            labeled_panel(
                composite_crop, "Mask-limited composite", panel_width, panel_height
            ),
        ],
        axis=1,
    )

    staging_dir = output_dir.parent / f".{output_dir.name}.staging-{uuid.uuid4().hex}"
    staging_dir.mkdir(parents=True)
    try:
        cv2.imwrite(str(staging_dir / "anytext2_raw_crop.png"), edited_crop_bgr)
        cv2.imwrite(str(staging_dir / "anytext2_restored_crop.png"), restored_crop_bgr)
        cv2.imwrite(str(staging_dir / "source_font_hint_mask.png"), source_glyph_mask)
        cv2.imwrite(str(staging_dir / "text_position_mask.png"), text_position_mask)
        cv2.imwrite(str(staging_dir / "anchor_edited.png"), anchor_edited)
        cv2.imwrite(str(staging_dir / "anchor_comparison.png"), comparison)
        for completed_index, candidate_image in enumerate(candidate_images):
            cv2.imwrite(
                str(staging_dir / f"candidate_{completed_index:02d}.png"),
                cv2.cvtColor(candidate_image, cv2.COLOR_RGB2BGR),
            )
        metadata = {
            "schema_version": 3 if optimized else 2,
            "stage": "AnyText2 anchor edit only",
            "video_id": plan["video_id"],
            "answer": annotation["answer"],
            "target": annotation["target"],
            "source_anchor_frame": plan["anchor"]["source_frame_number"],
            "source_anchor_timestamp_seconds": plan["anchor"]["timestamp_seconds"],
            "prepared_dir": str(prepared_dir),
            "physical_gpu_index": session.physical_gpu_index,
            "cuda_visible_devices_selector": session.cuda_device_selector,
            "visible_cuda_device": 0,
            "gpu_name": torch.cuda.get_device_name(0),
            "checkpoint": {
                "path": str(session.checkpoint_path),
                "size_bytes": session.checkpoint_path.stat().st_size,
            },
            "clip_checkpoint": {
                "path": str(session.clip_path),
                "size_bytes": session.clip_path.stat().st_size,
            },
            "parameters": {
                "seed": seed,
                "ddim_steps": ddim_steps,
                "strength": strength,
                "attnx_scale": attnx_scale,
                "cfg_scale": cfg_scale,
                "fp16": session.fp16,
                "font_mimic": not disable_font_mimic,
                "font_mimic_fallback_reason": font_mimic_fallback_reason,
                "image_count": candidate_count,
                "optimized": optimized,
                "target_glyph_height": target_glyph_height,
                "text_size_scale": text_size_scale,
            },
            "optimization": {
                "enabled": optimized,
                "source_ocr_text": source_text,
                "conditioned_target_text": target,
                "target_selection_policy": target_selection_policy,
                "source_style": {
                    key: value
                    for key, value in style.items()
                    if key not in ("glyph_mask", "source_region_mask")
                },
                "explicit_color_conditioning": (
                    optimized and style["conditioned_rgb"] is not None
                ),
                "model_input_scale": effective_scale,
                "text_position": text_position_details,
                "candidate_count_requested": candidate_count,
                "candidate_count_completed": len(completed_candidates),
                "quality_gate_passed": quality_gate_passed,
                "candidates": candidate_records,
            },
            "persistent_session": {
                "model_was_reused": model_was_reused,
                "session_inference_number": session.inference_count,
                "session_model_load_seconds": session.model_load_seconds,
            },
            "runtime": {
                "model_load_seconds_this_sample": (
                    0.0 if model_was_reused else session.model_load_seconds
                ),
                "inference_seconds": inference_seconds,
                "peak_allocated_vram_bytes": peak_vram_bytes,
            },
            "anytext2_return_code": selected_return_code,
            "anytext2_warning": selected_warning,
            "anytext2_debug_info": selected_debug_info,
            "compatibility_repairs": all_compatibility_repairs,
            "dimensions": {
                "prepared_crop_width": original_width,
                "prepared_crop_height": original_height,
                "model_output_width": int(edited_crop_bgr.shape[1]),
                "model_output_height": int(edited_crop_bgr.shape[0]),
                "full_anchor_width": int(original_anchor_bgr.shape[1]),
                "full_anchor_height": int(original_anchor_bgr.shape[0]),
            },
            "checksums": {
                "prepared_plan_sha256": sha256_file(plan_path),
                "prepared_crop_sha256": sha256_file(crop_path),
                "prepared_mask_sha256": sha256_file(crop_mask_path),
            },
            "propagation_performed": False,
            "video_encoded": False,
        }
        (staging_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir.replace(output_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return output_dir, metadata
