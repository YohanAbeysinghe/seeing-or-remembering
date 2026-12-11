#!/usr/bin/env python3
"""Warp the edited patch along the OCR track and retain source video timing."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import shutil
import subprocess
import time
import uuid
from bisect import bisect_left
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw

from cove.video import render_native


LOGGER = logging.getLogger("propagate_newsvideoqa_edit")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Warp one AnyText2 anchor along an OCR track at source video timing."
        )
    )
    parser.add_argument("--prepared-dir", required=True, type=Path)
    anchors = parser.add_mutually_exclusive_group(required=True)
    anchors.add_argument("--anchor-edit-dir", type=Path)
    anchors.add_argument(
        "--anchor-image",
        type=Path,
        help="Full-frame saved edit at the prepared anchor timestamp",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--ffmpeg",
        type=Path,
        default=None,
        help="FFmpeg for sampled output. Defaults to PATH, then imageio-ffmpeg.",
    )
    parser.add_argument(
        "--ffprobe",
        type=Path,
        default=None,
        help="Optional ffprobe path. Defaults to the executable beside ffmpeg or on PATH.",
    )
    parser.add_argument(
        "--output-fps",
        type=float,
        default=None,
        help="Encode only the OCR-sampled frames at the specified FPS.",
    )
    parser.add_argument(
        "--edge-feather-pixels",
        type=int,
        default=2,
        help="Feather width around the propagated rectangular patch.",
    )
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--preset", default="veryfast")
    parser.add_argument(
        "--discard-frames",
        action="store_true",
        help=(
            "Delete lossless propagated PNGs after successful encoding. The video, "
            "contact sheet, and per-frame metadata are retained."
        ),
    )
    parser.add_argument(
        "--max-scale-change",
        type=float,
        default=0.25,
        help="Reject an OCR box if either dimension differs too much from the anchor.",
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING")
    )
    args = parser.parse_args()
    if args.output_fps is not None and args.output_fps <= 0:
        parser.error("--output-fps must be positive")
    if args.edge_feather_pixels < 0:
        parser.error("--edge-feather-pixels must be non-negative")
    if not 0 <= args.crf <= 51:
        parser.error("--crf must be in [0, 51]")
    if args.max_scale_change < 0:
        parser.error("--max-scale-change must be non-negative")
    return args


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise ValueError(f"Required file not found: {path}")
    return path


def load_json(path: Path) -> Any:
    return json.loads(require_file(path).read_text(encoding="utf-8"))


def parse_bbox(value: Any, field: str) -> tuple[int, int, int, int]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError(f"{field} must contain four coordinates")
    try:
        result = tuple(int(part) for part in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} contains non-integer coordinates") from exc
    x1, y1, x2, y2 = result
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid {field}: {result}")
    return result


def clip_bbox(box: Sequence[int], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(value) for value in box)
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def expand_bbox(
    box: tuple[int, int, int, int], amount: int, width: int, height: int
) -> tuple[int, int, int, int]:
    return clip_bbox(
        (box[0] - amount, box[1] - amount, box[2] + amount, box[3] + amount),
        width,
        height,
    )


def bbox_size(box: tuple[int, int, int, int]) -> tuple[int, int]:
    return box[2] - box[0], box[3] - box[1]


def feather_alpha(height: int, width: int, pixels: int) -> np.ndarray:
    if pixels == 0:
        return np.ones((height, width, 1), dtype=np.float32)
    yy, xx = np.ogrid[:height, :width]
    edge_distance = np.minimum.reduce(
        [
            np.broadcast_to(xx, (height, width)),
            np.broadcast_to(yy, (height, width)),
            np.broadcast_to(width - 1 - xx, (height, width)),
            np.broadcast_to(height - 1 - yy, (height, width)),
        ]
    ).astype(np.float32)
    return np.clip(edge_distance / float(pixels), 0.0, 1.0)[..., None]


def destination_patch_bbox(
    phrase_box: tuple[int, int, int, int],
    anchor_phrase_box: tuple[int, int, int, int],
    anchor_mask_box: tuple[int, int, int, int],
    feather: int,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    margins = (
        anchor_phrase_box[0] - anchor_mask_box[0] + feather,
        anchor_phrase_box[1] - anchor_mask_box[1] + feather,
        anchor_mask_box[2] - anchor_phrase_box[2] + feather,
        anchor_mask_box[3] - anchor_phrase_box[3] + feather,
    )
    return clip_bbox(
        (
            phrase_box[0] - margins[0],
            phrase_box[1] - margins[1],
            phrase_box[2] + margins[2],
            phrase_box[3] + margins[3],
        ),
        width,
        height,
    )


def composite_patch(
    frame: np.ndarray,
    patch: np.ndarray,
    destination: tuple[int, int, int, int],
    feather: int,
) -> np.ndarray:
    x1, y1, x2, y2 = destination
    destination_width, destination_height = x2 - x1, y2 - y1
    if destination_width <= 0 or destination_height <= 0:
        raise ValueError(f"Empty destination patch: {destination}")
    warped = cv2.resize(
        patch,
        (destination_width, destination_height),
        interpolation=cv2.INTER_LANCZOS4,
    )
    alpha = feather_alpha(destination_height, destination_width, feather)
    background = frame[y1:y2, x1:x2].astype(np.float32)
    blended = (
        (warped.astype(np.float32) * alpha + background * (1.0 - alpha))
        .clip(0, 255)
        .astype(np.uint8)
    )
    result = frame.copy()
    result[y1:y2, x1:x2] = blended
    return result


def render_full_track(source, video, frames, patch, feather):
    times = [record["timestamp_seconds"] for record in frames]
    boxes = [
        np.asarray(record["destination_patch_bbox_pixels"])
        if record["status"] == "edited" else None
        for record in frames
    ]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("OCR track timestamps must strictly increase")
    total, edited = 0, 0

    def transfer(frame, time):
        nonlocal total, edited
        total += 1
        index = bisect_left(times, time - 1e-7)
        if index < len(times) and abs(times[index] - time) <= 1e-7:
            box = boxes[index]
        elif 0 < index < len(times) and boxes[index - 1] is not None and boxes[index] is not None:
            alpha = (time - times[index - 1]) / (times[index] - times[index - 1])
            box = np.rint(boxes[index - 1] * (1 - alpha) + boxes[index] * alpha).astype(int)
        else:
            box = None
        if box is None:
            return frame
        edited += 1
        return composite_patch(frame, patch, tuple(box), feather)

    render_native(source, video, transfer)
    return total, edited


def make_contact_sheet(
    frames: Sequence[tuple[np.ndarray, dict[str, Any]]], columns: int = 4
) -> Image.Image:
    cell_width, image_height, label_height = 480, 130, 24
    rows = math.ceil(len(frames) / columns)
    sheet = Image.new(
        "RGB", (columns * cell_width, rows * (image_height + label_height)), "white"
    )
    for index, (frame_bgr, record) in enumerate(frames):
        box = tuple(record["destination_patch_bbox_pixels"])
        context = expand_bbox(box, 28, frame_bgr.shape[1], frame_bgr.shape[0])
        x1, y1, x2, y2 = context
        crop_rgb = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        crop = Image.fromarray(crop_rgb)
        crop.thumbnail((cell_width, image_height), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (cell_width, image_height), "black")
        offset = ((cell_width - crop.width) // 2, (image_height - crop.height) // 2)
        canvas.paste(crop, offset)
        cell = Image.new("RGB", (cell_width, image_height + label_height), "white")
        cell.paste(canvas, (0, 0))
        label = (
            f"output {record['output_index']:02d} | source "
            f"{record['source_frame_number']} | {record['timestamp_seconds']:.2f}s"
        )
        if record["is_anchor"]:
            label += " | ANCHOR"
        ImageDraw.Draw(cell).text((6, image_height + 5), label, fill=(0, 0, 0))
        column, row = index % columns, index // columns
        sheet.paste(cell, (column * cell_width, row * (image_height + label_height)))
    return sheet


def resolve_executable(requested: Path | None, name: str) -> Path:
    if requested is not None:
        path = requested.expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"{name} executable not found: {path}")
        return path
    discovered = shutil.which(name)
    if discovered is None:
        raise ValueError(f"{name} is not on PATH; pass --{name} explicitly")
    return Path(discovered).resolve()


def probe_video(ffprobe: Path | None, video_path: Path) -> dict[str, Any]:
    if ffprobe is None:
        from cove.video import reader

        with reader(video_path) as cap:
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if count <= 0 or fps <= 0:
                raise ValueError(f"Invalid encoded clip {video_path}")
            return {
                "backend": "opencv",
                "frames": count,
                "fps": fps,
                "duration_seconds": count / fps,
            }
    command = [
        str(ffprobe),
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(video_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise ValueError(f"ffprobe failed: {completed.stderr.strip()}")
    return json.loads(completed.stdout)


def run(args: argparse.Namespace) -> tuple[Path, dict[str, Any]]:
    started = time.monotonic()
    prepared_dir = args.prepared_dir.expanduser().resolve()
    anchor_edit_dir = args.anchor_edit_dir.resolve() if args.anchor_edit_dir else None
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists():
        raise ValueError(f"Output already exists; refusing to overwrite: {output_dir}")

    plan = load_json(prepared_dir / "edit_plan.json")
    track = load_json(prepared_dir / "ocr_track.json")
    timeline = load_json(prepared_dir / "ocr_timeline.json")
    if not isinstance(plan, dict) or not isinstance(track, list) or not track:
        raise ValueError("Prepared plan or OCR track has an unexpected schema")
    if not isinstance(timeline, list) or not timeline:
        raise ValueError("Prepared OCR timeline has an unexpected schema")
    video_id = str(plan.get("video_id", ""))
    if anchor_edit_dir:
        edit_metadata = load_json(anchor_edit_dir / "run_metadata.json")
        if not video_id or edit_metadata.get("video_id") != video_id:
            raise ValueError(
                "Prepared and AnyText2 outputs refer to different video IDs"
            )
        if edit_metadata.get("propagation_performed") is not False:
            raise ValueError("Expected an unpropagated one-frame AnyText2 result")
        anchor_file = anchor_edit_dir / "anchor_edited.png"
    else:
        anchor_file = args.anchor_image.resolve()

    video_info = plan.get("video", {})
    width, height = int(video_info["width"]), int(video_info["height"])
    source_fps = float(video_info["fps"])
    anchor_info = plan.get("anchor", {})
    anchor_frame_number = int(anchor_info["source_frame_number"])
    anchor_phrase_box = parse_bbox(
        anchor_info.get("phrase_bbox_pixels"), "anchor phrase_bbox_pixels"
    )
    anchor_mask_box = parse_bbox(
        anchor_info.get("mask_bbox_pixels"), "anchor mask_bbox_pixels"
    )
    anchor_edited = cv2.imread(str(require_file(anchor_file)), cv2.IMREAD_COLOR)
    if anchor_edited is None or anchor_edited.shape[:2] != (height, width):
        raise ValueError("Edited anchor dimensions do not agree with the prepared plan")

    ocr_sampling = plan.get("ocr_sampling", {})
    ocr_fps = ocr_sampling.get("effective_rate_hz")
    if ocr_fps is None or float(ocr_fps) <= 0:
        raise ValueError("Prepared plan does not contain a positive OCR sampling rate")
    sampled_output = args.output_fps is not None
    output_fps = args.output_fps if sampled_output else source_fps
    source_patch_box = expand_bbox(
        anchor_mask_box, args.edge_feather_pixels, width, height
    )
    sx1, sy1, sx2, sy2 = source_patch_box
    anchor_patch = anchor_edited[sy1:sy2, sx1:sx2]
    if anchor_patch.size == 0:
        raise ValueError("Anchor edit patch is empty")

    ffmpeg = None
    if sampled_output:
        if args.ffmpeg or shutil.which("ffmpeg"):
            ffmpeg = resolve_executable(args.ffmpeg, "ffmpeg")
        else:
            import imageio_ffmpeg

            ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
    if args.ffprobe is not None:
        ffprobe = resolve_executable(args.ffprobe, "ffprobe")
    elif ffmpeg:
        sibling_ffprobe = ffmpeg.with_name("ffprobe")
        ffprobe = (
            sibling_ffprobe if sibling_ffprobe.is_file() else shutil.which("ffprobe")
        )
    else:
        ffprobe = shutil.which("ffprobe")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir.parent / f".{output_dir.name}.staging-{uuid.uuid4().hex}"
    frames_dir = staging_dir / "frames"
    frames_dir.mkdir(parents=True)
    frame_records: list[dict[str, Any]] = []
    contact_frames: list[tuple[np.ndarray, dict[str, Any]]] = []
    failures: list[dict[str, Any]] = []
    fatal_failures: list[dict[str, Any]] = []
    anchor_width, anchor_height = bbox_size(anchor_phrase_box)
    track_by_frame: dict[int, dict[str, Any]] = {}
    for observation in track:
        source_frame_number = int(observation["source_frame_number"])
        if source_frame_number in track_by_frame:
            raise ValueError(
                f"OCR track contains duplicate frame {source_frame_number}"
            )
        track_by_frame[source_frame_number] = observation

    try:
        for timeline_item in sorted(
            timeline, key=lambda item: item["source_frame_number"]
        ):
            source_frame_number = int(timeline_item["source_frame_number"])
            source_path = (
                Path(str(timeline_item["source_frame"])).expanduser().resolve()
            )
            try:
                require_file(source_path)
                frame = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("OpenCV decode returned no image")
                if frame.shape[:2] != (height, width):
                    raise ValueError(
                        f"unexpected dimensions {frame.shape[1]}x{frame.shape[0]}"
                    )
                observation = track_by_frame.get(source_frame_number)
                phrase_box: tuple[int, int, int, int] | None = None
                destination: tuple[int, int, int, int] | None = None
                scale_x: float | None = None
                scale_y: float | None = None
                edit_error: str | None = None
                is_anchor = source_frame_number == anchor_frame_number
                if observation is None:
                    edited = frame.copy()
                    status = "unchanged_no_grounded_text"
                else:
                    try:
                        phrase_box = parse_bbox(
                            observation.get("phrase_bbox_pixels"),
                            f"frame {source_frame_number} phrase_bbox_pixels",
                        )
                        phrase_width, phrase_height = bbox_size(phrase_box)
                        scale_x = phrase_width / anchor_width
                        scale_y = phrase_height / anchor_height
                        if (
                            abs(scale_x - 1.0) > args.max_scale_change
                            or abs(scale_y - 1.0) > args.max_scale_change
                        ):
                            raise ValueError(
                                f"OCR scale change ({scale_x:.3f}, {scale_y:.3f}) "
                                "exceeds limit"
                            )
                        destination = destination_patch_bbox(
                            phrase_box,
                            anchor_phrase_box,
                            anchor_mask_box,
                            args.edge_feather_pixels,
                            width,
                            height,
                        )
                        if is_anchor:
                            edited = anchor_edited.copy()
                        else:
                            edited = composite_patch(
                                frame,
                                anchor_patch,
                                destination,
                                args.edge_feather_pixels,
                            )
                        status = "edited"
                    except (ValueError, TypeError, KeyError) as exc:
                        edit_error = str(exc)
                        edited = frame.copy()
                        status = "unchanged_edit_failed"
                        failure = {
                            "source_frame_number": source_frame_number,
                            "source_frame": str(source_path),
                            "error": edit_error,
                            "frame_policy": "original sampled frame retained",
                        }
                        failures.append(failure)
                        LOGGER.error(
                            "Keeping source frame %d unchanged: %s",
                            source_frame_number,
                            exc,
                        )
                output_index = len(frame_records)
                frame_name = f"frame_{output_index:05d}.png"
                if not cv2.imwrite(str(frames_dir / frame_name), edited):
                    raise ValueError("OpenCV failed to write propagated frame")
                record = {
                    "output_index": output_index,
                    "source_frame_number": source_frame_number,
                    "timestamp_seconds": float(timeline_item["timestamp_seconds"]),
                    "source_frame": str(source_path),
                    "output_frame": f"frames/{frame_name}",
                    "output_frame_retained": not args.discard_frames,
                    "phrase_bbox_pixels": list(phrase_box) if phrase_box else None,
                    "destination_patch_bbox_pixels": (
                        list(destination) if destination else None
                    ),
                    "scale_x_from_anchor": scale_x,
                    "scale_y_from_anchor": scale_y,
                    "is_anchor": is_anchor,
                    "mean_ocr_confidence": (
                        observation.get("mean_ocr_confidence")
                        if observation is not None
                        else None
                    ),
                    "status": status,
                    "error": edit_error,
                }
                frame_records.append(record)
                if status == "edited":
                    contact_frames.append((edited, record))
            except (OSError, ValueError, TypeError, KeyError) as exc:
                failure = {
                    "source_frame_number": source_frame_number,
                    "source_frame": str(source_path),
                    "error": str(exc),
                    "frame_policy": "frame could not be retained",
                }
                failures.append(failure)
                fatal_failures.append(failure)
                LOGGER.error("Skipping source frame %d: %s", source_frame_number, exc)

        if not frame_records:
            raise ValueError("No OCR-sampled frame could be propagated")
        if fatal_failures:
            raise ValueError(
                "Refusing to encode an incomplete sequence; "
                f"{len(fatal_failures)} source frames could not be retained"
            )

        video_path = staging_dir / ("edited_ocr_rate.mp4" if sampled_output else "edited.mp4")
        ffmpeg_command = None
        if sampled_output:
            ffmpeg_command = [
                str(ffmpeg),
                "-hide_banner",
                "-loglevel",
                "warning",
                "-framerate",
                f"{output_fps:.12g}",
                "-i",
                str(frames_dir / "frame_%05d.png"),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                args.preset,
                "-crf",
                str(args.crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(video_path),
            ]
            encoded = subprocess.run(
                ffmpeg_command, capture_output=True, text=True, check=False
            )
            (staging_dir / "ffmpeg.log").write_text(encoded.stdout + encoded.stderr, encoding="utf-8")
            if encoded.returncode != 0 or not video_path.is_file():
                raise ValueError(f"ffmpeg failed with code {encoded.returncode}: {encoded.stderr.strip()}")
            frame_count = len(frame_records)
            edited_count = sum(record["status"] == "edited" for record in frame_records)
        else:
            frame_count, edited_count = render_full_track(
                Path(video_info["path"]), video_path, frame_records, anchor_patch, args.edge_feather_pixels
            )
        probe = probe_video(ffprobe, video_path)
        if isinstance(probe.get("format"), dict):
            probe["format"]["filename"] = video_path.name
        make_contact_sheet(contact_frames).save(
            staging_dir / "propagation_contact_sheet.png"
        )

        csv_fields = list(frame_records[0].keys())
        with (staging_dir / "frame_metadata.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=csv_fields)
            writer.writeheader()
            writer.writerows(frame_records)
        with (staging_dir / "failed_frames.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    "source_frame_number",
                    "source_frame",
                    "error",
                    "frame_policy",
                ),
            )
            writer.writeheader()
            writer.writerows(failures)

        manifest = {
            "schema_version": 1,
            "stage": "OCR-guided video propagation",
            "video_id": video_id,
            "answer": plan["annotation"]["answer"],
            "target": plan["annotation"]["target"],
            "prepared_dir": str(prepared_dir),
            "anchor_file": str(anchor_file),
            "anchor_source_frame_number": anchor_frame_number,
            "supplied_anchor_frames": 1,
            "propagation_method": (
                "resize the one edited anchor patch to each OCR phrase box, then "
                "blend only its padded rectangle"
            ),
            "frame_policy": "OCR samples only" if sampled_output else "all source frames with interpolation between matched OCR samples",
            "source_video_fps": source_fps,
            "ocr_sampling_fps": float(ocr_fps),
            "output_fps": output_fps,
            "output_frame_count": frame_count,
            "edited_frame_count": edited_count,
            "unchanged_frame_count": frame_count - edited_count,
            "unmatched_passthrough_count": sum(
                record["status"] == "unchanged_no_grounded_text"
                for record in frame_records
            ),
            "edit_failure_passthrough_count": sum(
                record["status"] == "unchanged_edit_failed" for record in frame_records
            ),
            "propagated_frames_retained": not args.discard_frames,
            "first_source_timestamp_seconds": frame_records[0]["timestamp_seconds"],
            "last_source_timestamp_seconds": frame_records[-1]["timestamp_seconds"],
            "nominal_output_duration_seconds": frame_count / output_fps,
            "audio_policy": "omitted",
            "intermediate_source_frames_used": not sampled_output,
            "edge_feather_pixels": args.edge_feather_pixels,
            "source_patch_bbox_pixels": list(source_patch_box),
            "failed_frame_count": len(failures),
            "fatal_frame_count": len(fatal_failures),
            "ffmpeg_command": ffmpeg_command,
            "encoded_video": video_path.name,
            "encoded_video_probe": probe,
            "runtime_seconds": time.monotonic() - started,
        }
        (staging_dir / "propagation_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        qa = plan["annotation"]
        pair = {
            "id": f"news/{qa['id']}",
            "dataset": "NewsVideoQA",
            "task": "replace_text",
            "cohort": "raw",
            "question": qa["question"],
            "original": {"clip": video_info["path"], "answer": str(qa["answer"])},
            "edited": {
                "clip": str(output_dir / manifest["encoded_video"]),
                "answer": str(qa["target"]),
            },
            "edit": {
                "record": str(output_dir / "propagation_manifest.json"),
                "anchor_source_frame": anchor_frame_number,
                "anchor_file": str(anchor_file),
            },
        }
        (staging_dir / "pairs.jsonl").write_text(json.dumps(pair) + "\n")
        if args.discard_frames:
            shutil.rmtree(frames_dir)
        staging_dir.replace(output_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return output_dir, manifest


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    try:
        output_dir, manifest = run(args)
    except (OSError, ValueError) as exc:
        LOGGER.error("%s", exc)
        return 2
    LOGGER.info("Propagated video artifacts written to %s", output_dir)
    LOGGER.info(
        "Encoded %d frames at %.6g fps (%.3fs nominal), without audio",
        manifest["output_frame_count"],
        manifest["output_fps"],
        manifest["nominal_output_duration_seconds"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
