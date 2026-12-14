"""Run a synthetic temporal intervention and score both clips on CPU."""

import json
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from cove.data import load_pairs, records
from cove.editing.intervene import apply_edit
from cove.evaluation.paper_tables import build_tables
from cove.evaluation.predict import prediction_rows, write_predictions
from cove.video import encode, sample


def first_color(query):
    frames, _ = sample(query["video"], count=1, pixel_cap=128 * 128)
    red, _, blue = frames[0].mean(axis=(0, 1))
    return "Red" if red > blue else "Blue"


def demo(root):
    data = (root / "data").resolve()
    data.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="cpu-demo-", dir=data))
    original = directory / "original.mp4"
    fps = 4
    red = np.full((128, 128, 3), (0, 0, 255), dtype=np.uint8)
    blue = np.full((128, 128, 3), (255, 0, 0), dtype=np.uint8)
    encode(original, [red] * fps + [blue] * fps, fps)

    spec = {
        "id": "cpu-demo/colors",
        "dataset": "Synthetic",
        "task": "reorder_segments",
        "question": "Which color appears first?",
        "options": ["Red", "Blue"],
        "original": {"clip": str(original.relative_to(data)), "answer": "Red"},
        "edit": {
            "segments": [
                {"seconds": [0, 1], "event": "red"},
                {"seconds": [1, 2], "event": "blue"},
            ],
            "order": [1, 0],
            "answers": [{"sequence": ["blue", "red"], "answer": "Blue"}],
        },
    }
    path = directory / "spec.json"
    path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    pairs = apply_edit(root, path, directory / "reordered")
    rows = load_pairs(pairs, root)
    predictions = pairs.parent / "predictions.jsonl"
    metadata = {
        "model": "first-frame-color",
        "revision": "1",
        "protocol": "demo",
        "checkpoint": "release",
        "condition": "release",
        "method": "release",
        "epoch": 0,
    }
    write_predictions(predictions, prediction_rows(rows, root, first_color, metadata))
    report = build_tables([predictions], cohort=pairs)
    (pairs.parent / "scores.json").write_text(json.dumps(report, indent=2) + "\n")

    print(spec["question"], file=sys.stderr)
    for row in records(predictions):
        version = row["version"]
        score = report["fixed_epochs"][0][version]["table2"][row["task"]]
        print(
            f"{version.capitalize():8}  {row['predicted']:4}  {score['correct']}/{score['n']}",
            file=sys.stderr,
        )
        if score["correct"] != score["n"]:
            raise ValueError(f"Unexpected color in {row['clip']}")
    return pairs
