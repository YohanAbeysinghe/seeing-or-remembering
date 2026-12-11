import json
import math
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from cove.data import asset_root, file_hash, validate_pair
from cove.video import decode, render_native


PISCO_SPEC = "adaptive_pisco_spec.json"
GENERATED_REGION = "pisco_roi_raw.mp4"
ARCHIVED_EDIT = "video.mp4"


def verify(path, digest):
    if file_hash(path) != digest:
        raise ValueError(f"Checksum mismatch: {path}")


def composite(background, foreground, alpha):
    if background.shape != foreground.shape or alpha.shape != background.shape[:2]:
        raise ValueError("Foreground, background and alpha must be spatially aligned")
    return (
        np.rint(background * (1 - alpha[..., None]) + foreground * alpha[..., None])
        .clip(0, 255)
        .astype(np.uint8)
    )


def render_insertion(source, destination, spec, candidates, alphas):
    timing = spec["temporal"]
    start = timing["window_start_seconds"]
    end = start + timing["window_duration_seconds"]
    fps = timing["sampling_fps"]
    count = timing["num_frames"]
    if not count or fps <= 0 or end <= start or len(candidates) != count or len(alphas) != count:
        raise ValueError("Invalid PISCO edit window or incomplete mask sequence")
    mode = spec.get("conditioning", {}).get("resize_mode", "center-crop")
    h, w = candidates[0].shape[:2]

    @lru_cache(maxsize=2)
    def project(index, shape):
        sh, sw = shape
        if mode == "center-crop":
            scale = max(w / sw, h / sh)
            rw, rh = math.ceil(sw * scale), math.ceil(sh * scale)
            left, top = -((rw - w) // 2), -((rh - h) // 2)
        elif mode == "letterbox":
            scale = min(w / sw, h / sh)
            rw, rh = round(sw * scale), round(sh * scale)
            left, top = (w - rw) // 2, (h - rh) // 2
        else:
            raise ValueError(f"Unknown resize mode: {mode}")
        sx, sy = rw / sw, rh / sh
        transform = np.array([[sx, 0, left + (sx - 1) / 2], [0, sy, top + (sy - 1) / 2]])
        pixels, alpha = candidates[index], alphas[index]
        if pixels.shape[:2] != (h, w) or alpha.shape != (h, w):
            raise ValueError("PISCO generated frames and masks must share one model grid")
        premultiplied = np.dstack((pixels * alpha[..., None], alpha))
        return cv2.warpAffine(
            premultiplied, transform, (sw, sh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        )

    def insert(frame, timestamp):
        if not start <= timestamp < end:
            return frame
        index = min(round((timestamp - start) * fps), count - 1)
        patch = project(index, frame.shape[:2])
        return np.rint(frame * (1 - patch[..., 3:]) + patch[..., :3]).clip(0, 255).astype(np.uint8)

    render_native(source, destination, insert)


def compose_saved_window(original, run, spec, destination):
    from cove.editing.pisco import inverse_roi

    clean, _ = decode(run / "conditioning/full_clean.mp4")
    raw, _ = decode(run / GENERATED_REGION)
    paths = sorted((run / "masking/dynamic_masks").glob("*.png"))
    count = spec["temporal"]["num_frames"]
    if (len(clean), len(raw), len(paths)) != (count, count, count):
        raise ValueError("Incomplete clean, generated ROI or saved depth-protected alpha sequence")
    masks = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths]
    if any(mask is None for mask in masks):
        raise ValueError("Could not read the saved depth-protected masks")
    candidates = inverse_roi(clean, raw, spec["roi"]["xyxy"])
    render_insertion(original, destination, spec, candidates, [m.astype(np.float32) / 255 for m in masks])


def add_object(args):
    original = Path(args.original).expanduser()
    run = Path(args.saved_run).expanduser()
    pair = json.loads(Path(args.spec).expanduser().read_text(encoding="utf-8"))
    hashes = pair["edit"]["sha256"]
    source_hash = hashes.get(original.name)
    if source_hash is None:
        source_names = hashes.keys() - {PISCO_SPEC, GENERATED_REGION, ARCHIVED_EDIT}
        if len(source_names) != 1:
            raise ValueError("The example specification must identify one source video hash")
        (source_name,) = source_names
        source_hash = hashes[source_name]
    verify(original, source_hash)
    spec_path = run / PISCO_SPEC
    verify(spec_path, hashes[PISCO_SPEC])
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
            verify(run / ARCHIVED_EDIT, hashes[ARCHIVED_EDIT])
            shutil.copyfile(run / ARCHIVED_EDIT, stage / "edited.mp4")
        else:
            verify(run / GENERATED_REGION, hashes[GENERATED_REGION])
            compose_saved_window(
                original,
                run,
                json.loads(spec_path.read_text(encoding="utf-8")),
                stage / "edited.mp4",
            )
        for version in ("original", "edited"):
            pair[version]["clip"] = f"{folder}/{version}.mp4"
        pair["edit"]["mode"] = args.mode
        validate_pair(pair)
        (stage / "pairs.jsonl").write_text(json.dumps(pair) + "\n", encoding="utf-8")
        stage.rename(final)
    print(final / "pairs.jsonl")
