"""Measure Table 4 text warp error for one aligned clip using source-video RAFT."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

from cove.data import file_hash, load_pairs
from cove.evaluation.quality_features import warp_error
from cove.video import reader


def mask_box(mask, shape, fps, count):
    boxes = []
    with reader(mask) as cap:
        if abs(cap.get(cv2.CAP_PROP_FPS) - fps) > 0.001:
            raise ValueError("Mask frame rate differs")
        for _ in range(count):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != shape:
                raise ValueError("Mask timeline or geometry differs")
            pixels = cv2.findNonZero(
                np.uint8(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) > 127)
            )
            if pixels is not None:
                x, y, w, h = cv2.boundingRect(pixels)
                boxes.append((x, y, x + w, y + h))
        if cap.read()[0] or not boxes:
            raise ValueError("Invalid mask timeline")
    x0, y0, x1, y1 = zip(*boxes)
    return min(x0), min(y0), max(x1), max(y1)


def measure(args):
    (row,) = [
        r
        for r in load_pairs(args.pairs, args.root)
        if r["id"] == args.id and r["task"] == "replace_text"
    ]
    data = args.root / "data"
    source, edited = [data / row[v]["clip"] for v in ("original", "edited")]
    out = args.output
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    weights = Raft_Large_Weights.C_T_SKHT_V2
    os.environ.setdefault("TORCH_HOME", str(args.root / "models/torch"))
    net = raft_large(weights=weights, progress=False).eval().cuda()
    transform = weights.transforms()
    with (
        reader(source) as src,
        reader(edited) as dst,
        TemporaryDirectory(dir=out.parent) as tmp,
        torch.inference_mode(),
    ):
        frames = int(src.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = src.get(cv2.CAP_PROP_FPS)
        if (
            frames != int(dst.get(cv2.CAP_PROP_FRAME_COUNT))
            or abs(fps - dst.get(cv2.CAP_PROP_FPS)) > 0.001
        ):
            raise ValueError("Source and output timelines differ")
        ok, previous = src.read()
        valid, previous_edit = dst.read()
        if not ok or not valid or previous.shape != previous_edit.shape:
            raise ValueError("Need spatially aligned RGB clips")
        h, w = previous.shape[:2]
        x0, y0, x1, y1 = mask_box(args.mask, (h, w), fps, frames)
        # Flow stays in source coordinates. Evaluate only the fixed union bounding box.
        eligible = np.zeros((1, h, w), dtype=bool)
        eligible[:, y0:y1, x0:x1] = True

        def tensor(bgr):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            value = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).cuda()
            return torch.nn.functional.pad(
                value, (0, (-w) % 8, 0, (-h) % 8), mode="replicate"
            )

        stage = Path(tmp) / "measured"
        stage.mkdir()
        errors = []
        with (stage / "transitions.jsonl").open("w") as stream:
            a = tensor(previous)
            for i in range(frames - 1):
                ok, current = src.read()
                valid, current_edit = dst.read()
                if (
                    not ok
                    or not valid
                    or current.shape != previous.shape
                    or current_edit.shape != previous.shape
                ):
                    raise ValueError(f"Invalid decoded frame {i + 1}")
                b = tensor(current)
                flow = (
                    net(*transform(a, b), num_flow_updates=12)[-1][0, :, :h, :w]
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                )
                value = warp_error(
                    np.stack((previous_edit, current_edit)), flow[None], eligible
                )
                if value is None:
                    raise ValueError(f"No valid correspondence at frame {i}")
                errors.append(float(value))
                stream.write(
                    json.dumps({"from": i, "to": i + 1, "rgb_mae": float(value)}) + "\n"
                )
                a, previous_edit = b, current_edit
        release = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
        record = {
            "id": row["id"],
            "dataset": row["dataset"],
            "task": row["task"],
            "editor": args.editor,
            "cohort": "raw",
            "metrics": {"Warp_c": float(np.mean(errors))},
            "measurement_source": {
                "script": "scripts/measure_text_warp.py",
                "torchvision": torchvision.__version__,
                "raft_weights": weights.url,
                "weights_sha256": file_hash(release),
                "updates": 12,
                "source": str(source),
                "source_sha256": file_hash(source),
                "edited": str(edited),
                "edited_sha256": file_hash(edited),
                "mask": str(args.mask),
                "mask_sha256": file_hash(args.mask),
                "crop_xyxy": [x0, y0, x1, y1],
                "fps": fps,
                "transitions": len(errors),
                "region": "fixed union box from original dataset masks, no dilation, in-bounds forward source flow",
                "per_transition_scores": "transitions.jsonl",
            },
        }
        (stage / "observations.jsonl").write_text(json.dumps(record) + "\n")
        stage.rename(out)
    print(out / "observations.jsonl")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--pairs", required=True, type=Path)
    p.add_argument("--id", required=True)
    p.add_argument("--mask", required=True, type=Path)
    p.add_argument("--editor", required=True)
    p.add_argument("--output", required=True, type=Path)
    measure(p.parse_args())
