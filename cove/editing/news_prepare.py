#!/usr/bin/env python3
"""Select a sampled NewsVideoQA frame and build a phrase mask from its OCR boxes."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import shutil
import statistics
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont


LOGGER = logging.getLogger("prepare_newsvideoqa_edit")
FRAME_NUMBER_PATTERN = re.compile(r"_(\d+)$")
ALPHANUMERIC_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class OcrItem:
    word: str
    compact_word: str
    bbox: tuple[float, float, float, float]
    polygon: tuple[tuple[float, float], ...]
    confidence: float


@dataclass(frozen=True)
class PhraseMatch:
    frame_number: int
    frame_id: str
    ocr_path: Path
    items: tuple[OcrItem, ...]
    bbox: tuple[float, float, float, float]
    mean_confidence: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a timestamp-selected OCR anchor for one curated sample."
    )
    parser.add_argument("--sample-dir", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--video-metadata-csv", required=True, type=Path)
    parser.add_argument("--split", default="val")
    parser.add_argument(
        "--mask-padding-ratio",
        type=float,
        default=0.12,
        help="Padding around the phrase box as a fraction of box height.",
    )
    parser.add_argument(
        "--target-aware-mask",
        action="store_true",
        help=(
            "Expand the mask horizontally when the replacement contains more "
            "characters than the OCR-grounded source phrase."
        ),
    )
    parser.add_argument(
        "--text-size-scale",
        type=float,
        default=None,
        help=(
            "Size a target-aware mask from reference-font metrics at this scale "
            "relative to the OCR source text."
        ),
    )
    parser.add_argument("--text-size-reference-font", type=Path, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write plan and diagnostic images without running AnyText2.",
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING")
    )
    args = parser.parse_args()
    if args.mask_padding_ratio < 0:
        parser.error("--mask-padding-ratio must be non-negative")
    if args.text_size_scale is not None and not 0 < args.text_size_scale <= 2:
        parser.error("--text-size-scale must be in (0, 2]")
    if (args.text_size_scale is None) != (args.text_size_reference_font is None):
        parser.error(
            "--text-size-scale and --text-size-reference-font must be used together"
        )
    if (
        args.text_size_reference_font is not None
        and not args.text_size_reference_font.is_file()
    ):
        parser.error(
            f"--text-size-reference-font not found: {args.text_size_reference_font}"
        )
    return args


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


def compact_text(value: Any) -> str:
    return "".join(ALPHANUMERIC_PATTERN.findall(str(value).casefold()))


def transfer_case(source: str, target: str) -> str:
    """Transfer dominant OCR casing consistently with the inference stage."""
    letters = "".join(character for character in source if character.isalpha())
    if letters and letters.isupper():
        return target.upper()
    if letters and letters.islower():
        return target.lower()
    if source.istitle():
        return target.title()
    return target


def grounded_replacement_target(
    annotation: Mapping[str, Any], grounding_text: str, grounding_fallback: bool
) -> tuple[str, str]:
    """Select the target token corresponding to a token-grounded source edit."""
    target = str(annotation["target"])
    if not grounding_fallback:
        return target, "full_annotation_target"
    grounded = compact_text(grounding_text)
    answer_tokens = ALPHANUMERIC_PATTERN.findall(str(annotation["answer"]).casefold())
    target_tokens = ALPHANUMERIC_PATTERN.findall(target.casefold())
    if grounded and len(answer_tokens) == len(target_tokens):
        for index, answer_token in enumerate(answer_tokens):
            if compact_text(answer_token) != grounded:
                continue
            if compact_text(answer_token) != compact_text(target_tokens[index]):
                return target_tokens[index], "aligned_changed_target_token"
            break
    return target, "full_target_for_unchanged_or_unaligned_grounding_token"


def parse_frame_number(value: str) -> int:
    match = FRAME_NUMBER_PATTERN.search(Path(value).stem)
    if match is None:
        raise ValueError(f"Cannot parse source frame number from {value!r}")
    return int(match.group(1))


def parse_bbox(value: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(value, list) or len(value) != 4:
        return None
    try:
        result = tuple(float(part) for part in value)
    except (TypeError, ValueError):
        return None
    x1, y1, x2, y2 = result
    if not all(math.isfinite(part) for part in result):
        return None
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        return None
    return x1, y1, x2, y2


def parse_polygon(
    value: Any, bbox: tuple[float, float, float, float]
) -> tuple[tuple[float, float], ...]:
    if isinstance(value, list) and len(value) >= 4:
        try:
            points = tuple((float(point[0]), float(point[1])) for point in value)
        except (TypeError, ValueError, IndexError):
            points = ()
        if points and all(
            math.isfinite(coordinate) for point in points for coordinate in point
        ):
            return points
    # Normalized fallback; converted to pixels after the source frame is loaded.
    x1, y1, x2, y2 = bbox
    return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))


def union_bbox(
    boxes: Sequence[tuple[float, float, float, float]],
) -> tuple[float, float, float, float]:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def bbox_area(box: tuple[float, float, float, float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def bbox_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def bbox_iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    intersection_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    intersection_height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = intersection_width * intersection_height
    union = bbox_area(first) + bbox_area(second) - intersection
    return intersection / union if union > 0 else 0.0


def vertically_aligned(first: OcrItem, second: OcrItem) -> bool:
    overlap = max(
        0.0, min(first.bbox[3], second.bbox[3]) - max(first.bbox[1], second.bbox[1])
    )
    minimum_height = min(first.bbox[3] - first.bbox[1], second.bbox[3] - second.bbox[1])
    return minimum_height > 0 and overlap / minimum_height >= 0.45


def find_phrase_matches(
    ocr_data: Mapping[str, Any], answer: str, ocr_path: Path
) -> list[PhraseMatch]:
    frame_id = str(ocr_data.get("frame_id") or ocr_path.with_suffix(".jpg").name)
    frame_number = parse_frame_number(frame_id)
    target = compact_text(answer)
    if not target:
        raise ValueError(f"Answer has no matchable characters: {answer!r}")
    raw_items = ocr_data.get("ocr_info")
    if not isinstance(raw_items, list):
        raise ValueError(f"Unexpected OCR schema: {ocr_path}")
    items: list[OcrItem] = []
    for raw in raw_items:
        if not isinstance(raw, Mapping):
            continue
        bbox = parse_bbox(raw.get("bounding_box"))
        compact_word = compact_text(raw.get("word", ""))
        if bbox is None or not compact_word:
            continue
        try:
            confidence = float(raw.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        items.append(
            OcrItem(
                word=str(raw.get("word", "")),
                compact_word=compact_word,
                bbox=bbox,
                polygon=parse_polygon(raw.get("all_coordinates"), bbox),
                confidence=confidence,
            )
        )

    matches: list[PhraseMatch] = []
    seen: set[tuple[tuple[float, float, float, float], ...]] = set()
    for first in items:
        line_items = sorted(
            (
                item
                for item in items
                if item.bbox[0] >= first.bbox[0] - 1e-9
                and vertically_aligned(first, item)
            ),
            key=lambda item: item.bbox[0],
        )
        try:
            start_index = line_items.index(first)
        except ValueError:
            continue
        selected: list[OcrItem] = []
        combined = ""
        previous: OcrItem | None = None
        for item in line_items[start_index:]:
            if previous is not None:
                gap = item.bbox[0] - previous.bbox[2]
                line_height = max(
                    previous.bbox[3] - previous.bbox[1],
                    item.bbox[3] - item.bbox[1],
                )
                if gap > max(0.08, 2.5 * line_height):
                    break
            candidate = combined + item.compact_word
            if not target.startswith(candidate):
                break
            selected.append(item)
            combined = candidate
            previous = item
            if combined == target:
                identity = tuple(part.bbox for part in selected)
                if identity not in seen:
                    seen.add(identity)
                    phrase_box = union_bbox([part.bbox for part in selected])
                    matches.append(
                        PhraseMatch(
                            frame_number=frame_number,
                            frame_id=frame_id,
                            ocr_path=ocr_path,
                            items=tuple(selected),
                            bbox=phrase_box,
                            mean_confidence=statistics.fmean(
                                part.confidence for part in selected
                            ),
                        )
                    )
                break
    return matches


def median_bbox(matches: Sequence[PhraseMatch]) -> tuple[float, float, float, float]:
    return tuple(
        statistics.median(match.bbox[index] for match in matches) for index in range(4)
    )  # type: ignore[return-value]


def cluster_matches(matches: Sequence[PhraseMatch]) -> list[list[PhraseMatch]]:
    clusters: list[list[PhraseMatch]] = []
    for match in sorted(
        matches, key=lambda item: (item.frame_number, -bbox_area(item.bbox))
    ):
        candidates: list[tuple[float, int]] = []
        for index, cluster in enumerate(clusters):
            if cluster[-1].frame_number == match.frame_number:
                continue
            cluster_box = median_bbox(cluster)
            center_a = bbox_center(cluster_box)
            center_b = bbox_center(match.bbox)
            center_distance = math.hypot(
                center_a[0] - center_b[0], center_a[1] - center_b[1]
            )
            overlap = bbox_iou(cluster_box, match.bbox)
            if overlap >= 0.25 or center_distance <= 0.03:
                candidates.append((overlap - center_distance, index))
        if candidates:
            _, best_index = max(candidates)
            clusters[best_index].append(match)
        else:
            clusters.append([match])
    return clusters


def load_annotation(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
        raise ValueError(f"Expected exactly one annotation object: {path}")
    record = data[0]
    for field in ("answer", "target", "timestamp", "uni_clipped_id"):
        if field not in record:
            raise ValueError(f"Missing {field!r} in {path}")
    return record


def load_video_metadata(path: Path, video_id: str) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle) if row.get("video_id") == video_id
        ]
    if len(rows) != 1:
        raise ValueError(f"Expected one metadata row for {video_id}, found {len(rows)}")
    row = rows[0]
    try:
        fps = float(row["average_frame_rate_fps"])
        width = int(row["width"])
        height = int(row["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid video metadata for {video_id}: {exc}") from exc
    if fps <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"Non-positive video metadata for {video_id}")
    return {"fps": fps, "width": width, "height": height, "row": row}


def normalized_to_pixel_bbox(
    bbox: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    return (
        max(0, math.floor(bbox[0] * width)),
        max(0, math.floor(bbox[1] * height)),
        min(width, math.ceil(bbox[2] * width)),
        min(height, math.ceil(bbox[3] * height)),
    )


def padded_bbox(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
    padding_ratio: float,
    horizontal_extra: int = 0,
    preserve_size_at_edges: bool = False,
) -> tuple[int, int, int, int]:
    box_height = bbox[3] - bbox[1]
    padding = max(2, round(box_height * padding_ratio))
    raw_left = bbox[0] - padding - horizontal_extra
    raw_top = bbox[1] - padding
    raw_right = bbox[2] + padding + horizontal_extra
    raw_bottom = bbox[3] + padding
    if not preserve_size_at_edges:
        return (
            max(0, raw_left),
            max(0, raw_top),
            min(width, raw_right),
            min(height, raw_bottom),
        )

    def shift_inside(lower: int, upper: int, limit: int) -> tuple[int, int]:
        span = min(limit, upper - lower)
        start = min(max(0, lower), limit - span)
        return start, start + span

    left, right = shift_inside(raw_left, raw_right, width)
    top, bottom = shift_inside(raw_top, raw_bottom, height)
    return left, top, right, bottom


def contextual_crop_bbox(
    bbox: tuple[int, int, int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    box_width = bbox[2] - bbox[0]
    box_height = bbox[3] - bbox[1]
    desired_width = min(width, max(512, round(box_width * 1.5)))
    desired_height = min(height, max(256, round(box_height * 4.0)))
    center_x = (bbox[0] + bbox[2]) / 2
    center_y = (bbox[1] + bbox[3]) / 2
    left = round(center_x - desired_width / 2)
    top = round(center_y - desired_height / 2)
    left = min(max(0, left), width - desired_width)
    top = min(max(0, top), height - desired_height)
    return left, top, left + desired_width, top + desired_height


def pixel_polygon(item: OcrItem, width: int, height: int) -> list[tuple[int, int]]:
    # all_coordinates in this dataset are pixels; normalized fallback points are <= 1.
    if all(0 <= coordinate <= 1 for point in item.polygon for coordinate in point):
        return [(round(x * width), round(y * height)) for x, y in item.polygon]
    return [(round(x), round(y)) for x, y in item.polygon]


def draw_overlay(
    image: Image.Image,
    match: PhraseMatch,
    phrase_box: tuple[int, int, int, int],
    mask_box: tuple[int, int, int, int],
) -> Image.Image:
    result = image.convert("RGB").copy()
    draw = ImageDraw.Draw(result)
    for item in match.items:
        draw.line(
            pixel_polygon(item, result.width, result.height)
            + [pixel_polygon(item, result.width, result.height)[0]],
            fill=(255, 215, 0),
            width=3,
        )
    draw.rectangle(phrase_box, outline=(255, 64, 64), width=3)
    draw.rectangle(mask_box, outline=(0, 255, 255), width=3)
    label = f"anchor frame {match.frame_number}: " + " ".join(
        item.word for item in match.items
    )
    draw.rectangle(
        (
            8,
            result.height - 30,
            min(result.width - 8, 12 + len(label) * 7),
            result.height - 6,
        ),
        fill=(0, 0, 0),
    )
    draw.text((12, result.height - 26), label, fill=(255, 255, 255))
    return result


def build_contact_sheet(
    observations: Sequence[PhraseMatch],
    anchor_frame: int,
    frames_dir: Path,
    video_id: str,
    fps: float,
    columns: int = 4,
) -> Image.Image:
    thumbnail_width, thumbnail_height, label_height = 320, 180, 24
    rows = math.ceil(len(observations) / columns)
    sheet = Image.new(
        "RGB",
        (columns * thumbnail_width, rows * (thumbnail_height + label_height)),
        "white",
    )
    for index, match in enumerate(observations):
        frame_path = frames_dir / f"{video_id}_{match.frame_number}.jpg"
        if not frame_path.is_file():
            raise ValueError(f"Missing original sampled frame: {frame_path}")
        with Image.open(frame_path) as source:
            frame = source.convert("RGB")
        original_width, original_height = frame.size
        frame.thumbnail((thumbnail_width, thumbnail_height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (thumbnail_width, thumbnail_height), "black")
        offset_x = (thumbnail_width - frame.width) // 2
        offset_y = (thumbnail_height - frame.height) // 2
        canvas.paste(frame, (offset_x, offset_y))
        draw = ImageDraw.Draw(canvas)
        box = normalized_to_pixel_bbox(match.bbox, original_width, original_height)
        scaled = (
            offset_x + round(box[0] * frame.width / original_width),
            offset_y + round(box[1] * frame.height / original_height),
            offset_x + round(box[2] * frame.width / original_width),
            offset_y + round(box[3] * frame.height / original_height),
        )
        color = (0, 255, 0) if match.frame_number == anchor_frame else (255, 64, 64)
        draw.rectangle(scaled, outline=color, width=3)
        cell = Image.new(
            "RGB", (thumbnail_width, thumbnail_height + label_height), "white"
        )
        cell.paste(canvas, (0, 0))
        label_draw = ImageDraw.Draw(cell)
        label_draw.text(
            (6, thumbnail_height + 5),
            f"frame {match.frame_number} | {match.frame_number / fps:.3f}s",
            fill=(0, 0, 0),
        )
        column = index % columns
        row = index // columns
        sheet.paste(
            cell, (column * thumbnail_width, row * (thumbnail_height + label_height))
        )
    return sheet


def json_bbox(box: Sequence[float | int]) -> list[float | int]:
    return list(box)


def prepare(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    sample_dir = args.sample_dir.expanduser().resolve()
    dataset_root = args.dataset_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    metadata_csv = args.video_metadata_csv.expanduser().resolve()
    for required in (
        sample_dir / "annotations.json",
        sample_dir / "video.mp4",
        metadata_csv,
    ):
        if not required.is_file():
            raise ValueError(f"Required file not found: {required}")
    ocr_dir = sample_dir / "ocr"
    if not ocr_dir.is_dir():
        raise ValueError(f"OCR directory not found: {ocr_dir}")

    annotation = load_annotation(sample_dir / "annotations.json")
    video_id = str(annotation["uni_clipped_id"])
    if sample_dir.name != video_id:
        raise ValueError(
            f"Sample directory {sample_dir.name!r} does not match video ID {video_id!r}"
        )
    metadata = load_video_metadata(metadata_csv, video_id)
    fps = metadata["fps"]
    width = metadata["width"]
    height = metadata["height"]
    annotation_timestamp = float(annotation["timestamp"])
    frames_dir = dataset_root / "frames" / args.split
    if not frames_dir.is_dir():
        raise ValueError(f"Original sampled-frame directory not found: {frames_dir}")

    ocr_paths = sorted(
        ocr_dir.glob("*.json"), key=lambda path: parse_frame_number(path.name)
    )
    if not ocr_paths:
        raise ValueError(f"No OCR records in {ocr_dir}")
    all_matches: list[PhraseMatch] = []
    ocr_frame_numbers: list[int] = []
    ocr_records: list[tuple[Path, Mapping[str, Any]]] = []
    for path in ocr_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError(f"OCR file is not an object: {path}")
        ocr_records.append((path, data))
        ocr_frame_numbers.append(
            parse_frame_number(str(data.get("frame_id") or path.name))
        )
        all_matches.extend(find_phrase_matches(data, str(annotation["answer"]), path))
    if len(set(ocr_frame_numbers)) != len(ocr_frame_numbers):
        raise ValueError(f"Duplicate OCR frame numbers in {ocr_dir}")
    grounding_text = str(annotation["answer"])
    grounding_fallback = False
    if not all_matches:
        # An answer such as "New variant" may appear on screen as just "VARIANT".
        token_candidates: list[tuple[tuple[float, ...], str, list[PhraseMatch]]] = []
        answer_tokens = list(
            dict.fromkeys(
                ALPHANUMERIC_PATTERN.findall(str(annotation["answer"]).casefold())
            )
        )
        for token in answer_tokens:
            token_matches: list[PhraseMatch] = []
            for path, data in ocr_records:
                token_matches.extend(find_phrase_matches(data, token, path))
            for token_cluster in cluster_matches(token_matches):
                persistence = len(
                    {match.frame_number for match in token_cluster}
                ) / len(ocr_paths)
                token_candidates.append(
                    (
                        (
                            persistence,
                            statistics.median(
                                bbox_area(match.bbox) for match in token_cluster
                            ),
                            statistics.fmean(
                                match.mean_confidence for match in token_cluster
                            ),
                            float(len(token)),
                        ),
                        token,
                        token_cluster,
                    )
                )
        if not token_candidates:
            raise ValueError(
                f"Neither complete answer {annotation['answer']!r} nor any answer token "
                "was matched in OCR"
            )
        _, grounding_text, all_matches = max(token_candidates, key=lambda item: item[0])
        grounding_fallback = True
        LOGGER.warning(
            "Complete answer %r was absent; grounding the edit with OCR token %r",
            annotation["answer"],
            grounding_text,
        )

    clusters = cluster_matches(all_matches)
    cluster_summaries: list[dict[str, Any]] = []
    for cluster_id, cluster in enumerate(clusters):
        nearest_distance = min(
            abs(match.frame_number / fps - annotation_timestamp) for match in cluster
        )
        cluster_summaries.append(
            {
                "cluster_id": cluster_id,
                "observations": cluster,
                "nearest_timestamp_distance": nearest_distance,
                "median_bbox": median_bbox(cluster),
                "median_area": statistics.median(
                    bbox_area(match.bbox) for match in cluster
                ),
                "mean_confidence": statistics.fmean(
                    match.mean_confidence for match in cluster
                ),
            }
        )
    selected_cluster = min(
        cluster_summaries,
        key=lambda item: (
            item["nearest_timestamp_distance"],
            -item["median_area"],
            -len(item["observations"]),
            item["cluster_id"],
        ),
    )
    selected_observations: list[PhraseMatch] = selected_cluster["observations"]
    cluster_median_box = selected_cluster["median_bbox"]
    median_center = bbox_center(cluster_median_box)
    anchor = min(
        selected_observations,
        key=lambda match: (
            abs(match.frame_number / fps - annotation_timestamp),
            math.hypot(
                bbox_center(match.bbox)[0] - median_center[0],
                bbox_center(match.bbox)[1] - median_center[1],
            ),
            -match.mean_confidence,
            -bbox_area(match.bbox),
            match.frame_number,
        ),
    )
    anchor_frame_path = frames_dir / f"{video_id}_{anchor.frame_number}.jpg"
    if not anchor_frame_path.is_file():
        raise ValueError(f"Selected original frame not found: {anchor_frame_path}")
    with Image.open(anchor_frame_path) as source:
        anchor_image = source.convert("RGB")
    if anchor_image.size != (width, height):
        raise ValueError(
            f"Frame dimensions {anchor_image.size} differ from metadata {(width, height)}"
        )

    phrase_pixel_box = normalized_to_pixel_bbox(anchor.bbox, width, height)
    mask_target_text, mask_target_policy = grounded_replacement_target(
        annotation, grounding_text, grounding_fallback
    )
    horizontal_extra = 0
    mask_size_policy = "character_count_ratio"
    source_for_sizing = " ".join(item.word for item in anchor.items)
    mask_target_for_sizing = transfer_case(source_for_sizing, mask_target_text)
    if args.target_aware_mask and (
        args.text_size_scale is not None
        or mask_target_policy != "aligned_changed_target_token"
    ):
        phrase_width = phrase_pixel_box[2] - phrase_pixel_box[0]
        if args.text_size_scale is not None:
            reference_font = ImageFont.truetype(str(args.text_size_reference_font), 100)

            def reference_width(text: str) -> int:
                bounds = reference_font.getbbox(text or " ")
                return max(1, bounds[2] - bounds[0])

            width_ratio = reference_width(mask_target_for_sizing) / reference_width(
                source_for_sizing
            )
            expanded_width = round(phrase_width * width_ratio * args.text_size_scale)
            mask_size_policy = "reference_font_width_ratio"
        else:
            source_characters = len(compact_text(source_for_sizing))
            target_characters = len(compact_text(mask_target_for_sizing))
            expanded_width = (
                round(phrase_width * target_characters / source_characters)
                if source_characters
                else phrase_width
            )
        horizontal_extra = max(0, (expanded_width - phrase_width + 1) // 2)
    mask_pixel_box = padded_bbox(
        phrase_pixel_box,
        width,
        height,
        args.mask_padding_ratio,
        horizontal_extra,
        preserve_size_at_edges=args.text_size_scale is not None,
    )
    crop_pixel_box = contextual_crop_bbox(mask_pixel_box, width, height)
    frame_differences = [
        second - first
        for first, second in zip(ocr_frame_numbers, ocr_frame_numbers[1:])
    ]
    stride = statistics.mode(frame_differences) if frame_differences else None
    final_dir = output_root / video_id / "01_prepare_dry_run"
    if final_dir.exists():
        raise ValueError(f"Output already exists; refusing to overwrite: {final_dir}")
    output_root.mkdir(parents=True, exist_ok=True)
    staging_dir = output_root / f".{video_id}.prepare-{uuid.uuid4().hex}"
    staging_dir.mkdir(parents=False)
    try:
        anchor_image.save(staging_dir / "anchor_original.png")
        mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(mask).rectangle(mask_pixel_box, fill=255)
        mask.save(staging_dir / "anchor_mask.png")
        overlay = draw_overlay(anchor_image, anchor, phrase_pixel_box, mask_pixel_box)
        overlay.save(staging_dir / "anchor_overlay.png")
        anchor_image.crop(crop_pixel_box).save(staging_dir / "anchor_context_crop.png")
        mask.crop(crop_pixel_box).save(staging_dir / "anchor_context_mask.png")
        contact_sheet = build_contact_sheet(
            selected_observations,
            anchor.frame_number,
            frames_dir,
            video_id,
            fps,
        )
        contact_sheet.save(staging_dir / "ocr_timeline_contact_sheet.png")

        observation_records = []
        for match in sorted(selected_observations, key=lambda item: item.frame_number):
            observation_records.append(
                {
                    "source_frame_number": match.frame_number,
                    "timestamp_seconds": match.frame_number / fps,
                    "ocr_file": str(match.ocr_path),
                    "source_frame": str(
                        frames_dir / f"{video_id}_{match.frame_number}.jpg"
                    ),
                    "phrase_bbox_normalized": json_bbox(match.bbox),
                    "phrase_bbox_pixels": json_bbox(
                        normalized_to_pixel_bbox(match.bbox, width, height)
                    ),
                    "mean_ocr_confidence": match.mean_confidence,
                    "words": [
                        {
                            "text": item.word,
                            "bbox_normalized": json_bbox(item.bbox),
                            "polygon_pixels": pixel_polygon(item, width, height),
                            "confidence": item.confidence,
                        }
                        for item in match.items
                    ],
                }
            )
        (staging_dir / "ocr_track.json").write_text(
            json.dumps(observation_records, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        matched_frame_numbers = {match.frame_number for match in selected_observations}
        timeline_records = []
        for ocr_path, ocr_data in sorted(
            ocr_records,
            key=lambda item: parse_frame_number(
                str(item[1].get("frame_id") or item[0].name)
            ),
        ):
            frame_number = parse_frame_number(
                str(ocr_data.get("frame_id") or ocr_path.name)
            )
            source_frame = frames_dir / f"{video_id}_{frame_number}.jpg"
            if not source_frame.is_file():
                raise ValueError(f"Missing original sampled frame: {source_frame}")
            timeline_records.append(
                {
                    "source_frame_number": frame_number,
                    "timestamp_seconds": frame_number / fps,
                    "ocr_file": str(ocr_path),
                    "source_frame": str(source_frame),
                    "has_grounded_text": frame_number in matched_frame_numbers,
                }
            )
        (staging_dir / "ocr_timeline.json").write_text(
            json.dumps(timeline_records, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        plan = {
            "schema_version": 1,
            "mode": "dry_run_plan_only",
            "video_id": video_id,
            "sample_dir": str(sample_dir),
            "dataset_root": str(dataset_root),
            "annotation": annotation,
            "video": {
                "path": str(sample_dir / "video.mp4"),
                "fps": fps,
                "width": width,
                "height": height,
                "variable_frame_rate_suspected": metadata["row"].get(
                    "variable_frame_rate_suspected"
                ),
            },
            "ocr_sampling": {
                "record_count": len(ocr_paths),
                "source_frame_numbers": ocr_frame_numbers,
                "uniform_stride": len(set(frame_differences)) <= 1,
                "stride_source_frames": stride,
                "interval_seconds": stride / fps if stride is not None else None,
                "effective_rate_hz": fps / stride if stride else None,
                "policy": "process supplied OCR frames only; do not decode intermediate frames",
            },
            "phrase_grounding": {
                "normalized_answer": compact_text(annotation["answer"]),
                "grounding_text": grounding_text,
                "used_answer_token_fallback": grounding_fallback,
                "spatial_cluster_count": len(clusters),
                "selected_cluster_id": selected_cluster["cluster_id"],
                "selected_cluster_observation_count": len(selected_observations),
                "selected_cluster_frame_persistence": len(selected_observations)
                / len(ocr_paths),
                "selected_cluster_median_bbox_normalized": json_bbox(
                    cluster_median_box
                ),
                "selection_policy": (
                    "minimum distance to annotation timestamp; then larger median box, "
                    "more observations, and stable deterministic cluster order"
                ),
            },
            "anchor": {
                "selection_policy": (
                    "nearest complete OCR phrase to annotation timestamp; then nearest "
                    "cluster-median center, higher confidence, and larger area"
                ),
                "source_frame_number": anchor.frame_number,
                "timestamp_seconds": anchor.frame_number / fps,
                "annotation_timestamp_seconds": annotation_timestamp,
                "timestamp_distance_seconds": abs(
                    anchor.frame_number / fps - annotation_timestamp
                ),
                "source_frame_path": str(anchor_frame_path),
                "ocr_path": str(anchor.ocr_path),
                "matched_words": [item.word for item in anchor.items],
                "mean_ocr_confidence": anchor.mean_confidence,
                "phrase_bbox_normalized": json_bbox(anchor.bbox),
                "phrase_bbox_pixels": json_bbox(phrase_pixel_box),
                "mask_bbox_pixels": json_bbox(mask_pixel_box),
                "mask_padding_ratio": args.mask_padding_ratio,
                "target_aware_mask": args.target_aware_mask,
                "target_aware_horizontal_extra_pixels_per_side": horizontal_extra,
                "target_aware_size_policy": mask_size_policy,
                "text_size_scale": args.text_size_scale,
                "text_size_reference_font": (
                    str(args.text_size_reference_font)
                    if args.text_size_reference_font is not None
                    else None
                ),
                "mask_target_text": mask_target_text,
                "mask_sizing_target_text": mask_target_for_sizing,
                "mask_target_selection_policy": mask_target_policy,
                "context_crop_bbox_pixels": json_bbox(crop_pixel_box),
            },
            "planned_anytext2": {
                "enabled_in_this_run": False,
                "mode": "edit",
                "text_prompt": f'"{mask_target_text}"',
                "target_selection_policy": mask_target_policy,
                "input": "anchor_context_crop.png",
                "mask": "anchor_context_mask.png",
                "image_count": 1,
                "ddim_steps": 20,
                "use_fp16": True,
                "fixed_seed_required": True,
            },
            "planned_propagation": {
                "frame_domain": "all OCR-sampled source frames",
                "output_source_frame_numbers": ocr_frame_numbers,
                "editable_source_frame_numbers": [
                    match.frame_number
                    for match in sorted(
                        selected_observations, key=lambda item: item.frame_number
                    )
                ],
                "method": "warp one local anchor edit using per-OCR-frame phrase boxes",
                "unmatched_frame_policy": "pass through the original sampled frame",
                "intermediate_video_frames": "not inspected and not emitted",
            },
            "outputs": {
                "anchor_original": "anchor_original.png",
                "anchor_mask": "anchor_mask.png",
                "anchor_overlay": "anchor_overlay.png",
                "anchor_context_crop": "anchor_context_crop.png",
                "anchor_context_mask": "anchor_context_mask.png",
                "ocr_track": "ocr_track.json",
                "ocr_timeline": "ocr_timeline.json",
                "contact_sheet": "ocr_timeline_contact_sheet.png",
            },
        }
        (staging_dir / "edit_plan.json").write_text(
            json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        final_dir.parent.mkdir(parents=True, exist_ok=True)
        staging_dir.replace(final_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return final_dir, plan


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    try:
        output_dir, plan = prepare(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        LOGGER.error("%s", exc)
        return 2
    LOGGER.info("Dry-run artifacts written to %s", output_dir)
    LOGGER.info(
        "Selected frame %s at %.3fs for annotation timestamp %.3fs",
        plan["anchor"]["source_frame_number"],
        plan["anchor"]["timestamp_seconds"],
        plan["anchor"]["annotation_timestamp_seconds"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
