import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

from cove.data import asset_root
from cove.video import decode, encode


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {path}")


def composite(background, foreground, alpha):
    if background.shape != foreground.shape or alpha.shape != background.shape[:2]:
        raise ValueError("Foreground, background and alpha must be spatially aligned")
    return (
        np.rint(background * (1 - alpha[..., None]) + foreground * alpha[..., None])
        .clip(0, 255)
        .astype(np.uint8)
    )


def compose_saved_window(original, run, spec, destination):
    clean, fps = decode(run / "conditioning/full_clean.mp4")
    raw, _ = decode(run / "pisco_roi_raw.mp4")
    masks = sorted((run / "masking/dynamic_masks").glob("*.png"))
    temporal = spec["temporal"]
    count = temporal["num_frames"]
    if (len(clean), len(raw), len(masks)) != (count, count, count):
        raise ValueError(
            "Incomplete clean, generated ROI or saved depth-protected alpha sequence"
        )
    x0, y0, x1, y1 = spec["roi"]["xyxy"]
    window = []
    for source, roi, path in zip(clean, raw, masks):
        candidate = source.copy()
        candidate[y0:y1, x0:x1] = cv2.resize(
            roi, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LANCZOS4
        )
        alpha = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        window.append(composite(source, candidate, alpha))
    source_frames, source_fps = decode(original)
    h, w = clean[0].shape[:2]
    start = round(temporal["window_start_seconds"] * fps)

    def spliced():
        for i in range(round(len(source_frames) * fps / source_fps)):
            if start <= i < start + count:
                yield window[i - start]
            else:
                frame = source_frames[
                    min(round(i * source_fps / fps), len(source_frames) - 1)
                ]
                scale = max(h / frame.shape[0], w / frame.shape[1])
                scaled = cv2.resize(
                    frame,
                    (round(frame.shape[1] * scale), round(frame.shape[0] * scale)),
                )
                y, x = (scaled.shape[0] - h) // 2, (scaled.shape[1] - w) // 2
                yield scaled[y : y + h, x : x + w]

    encode(destination, spliced(), fps)


def add_object(args):
    original = Path(args.original)
    run = Path(args.saved_run)
    pair = json.loads(Path(args.spec).read_text())
    hashes = pair["edit"]["sha256"]
    verify(original, hashes[original.name])
    verify(run / "adaptive_pisco_spec.json", hashes["adaptive_pisco_spec.json"])
    data = asset_root(args) / "data"
    data.mkdir(parents=True, exist_ok=True)
    folder = pair["id"] if args.mode == "replay" else pair["id"] + "-composite"
    if Path(folder).name != folder or folder in (".", ".."):
        raise ValueError("Invalid example directory")
    final = data / folder
    if final.exists():
        raise FileExistsError(final)
    with tempfile.TemporaryDirectory(dir=data) as temp:
        stage = Path(temp) / folder
        stage.mkdir()
        shutil.copyfile(original, stage / "original.mp4")
        if args.mode == "replay":
            verify(run / "video.mp4", hashes["video.mp4"])
            shutil.copyfile(run / "video.mp4", stage / "edited.mp4")
        else:
            verify(run / "pisco_roi_raw.mp4", hashes["pisco_roi_raw.mp4"])
            compose_saved_window(
                original,
                run,
                json.loads((run / "adaptive_pisco_spec.json").read_text()),
                stage / "edited.mp4",
            )
        for version in ("original", "edited"):
            pair[version]["clip"] = f"{folder}/{version}.mp4"
        pair["edit"]["mode"] = args.mode
        (stage / "pairs.jsonl").write_text(json.dumps(pair) + "\n")
        stage.rename(final)
    print(final / "pairs.jsonl")
