"""Exercise the intervention CLI on archived clips and check the resulting QA records."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

from cove.data import records, load_pairs
from cove.video import reader


def run(root, name, five_output, vitex_mask, tempcompass, reorder_manifest):
    data = root / "data"
    work = data / name
    work.mkdir()

    def exercise(row, label):
        spec = work / (label + ".json")
        spec.write_text(json.dumps(row, indent=2))
        subprocess.run(
            [
                "cove",
                "--root",
                str(root),
                "edit",
                "--spec",
                str(spec),
                "--output",
                f"{name}/{label}",
            ],
            check=True,
        )
        (pair,) = load_pairs(work / label / "pairs.jsonl", root)
        with reader(data / pair["edited"]["clip"]) as cap:
            assert cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0
        return pair

    (count,) = records(data / "q0019_video_12406/pairs.jsonl")
    count["task"] = "rotate_options"
    count["id"] = "rotation/" + count["id"]
    count["edit"] = {}
    rotated = exercise(count, "rotation")
    assert rotated["edited"]["answer"] == "1" and rotated["edit"]["positions"] == [
        3,
        2,
        1,
        0,
    ]

    layers = {
        "fps": 1,
        "background": "beanie/bg",
        "foreground": "beanie/fg00",
        "edited_foreground": "beanie/022-beanie_edited_frames",
    }
    beanie = {
        "id": "beanie/color",
        "dataset": "CoVE",
        "task": "recolor_object",
        "question": "What color is the beanie worn by the man on the bench?",
        "original": {"clip": "beanie/input_video.mp4", "answer": "dark blue"},
        "edited": {"answer": "red"},
        "edit": layers,
    }
    exercise(beanie, "recolor")
    beanie.update(
        id="beanie/presence-pilot",
        task="remove_object",
        question="Is the beanie visible?",
    )
    beanie["original"]["answer"] = "yes"
    beanie["edited"]["answer"] = "no"
    beanie["edit"] = {
        "fps": 1,
        "background": "beanie/bg",
        "qa_source": "new validation question",
    }
    exercise(beanie, "remove")
    bus = next(r for r in records(data / "five.jsonl") if r["id"] == "five/0001_bus")
    bus["edit"].update(
        fps=16,
        background=str(five_output / "omnimatte/0001_bus/bg"),
        foreground=str(five_output / "omnimatte/0001_bus/dt_fg00"),
        edited_foreground=str(five_output / "color_transfer/0001_bus_edited_frames"),
    )
    exercise(bus, "material")
    text = next(r for r in records(data / "vitex.jsonl") if r["id"] == "vitex/129")
    meta = json.loads(Path(text["edit"]["record"]).read_text())
    with reader(text["edited"]["clip"]) as cap:
        ok, anchor = cap.read()
        assert ok
    mask = np.zeros(anchor.shape[:2], np.uint8)
    x0, y0, x1, y1 = meta["anchor"]["edit_mask_bbox_pixels"]
    mask[y0:y1, x0:x1] = 255
    cv2.imwrite(str(work / "anchor.png"), anchor)
    cv2.imwrite(str(work / "alpha.png"), mask)
    text["edit"].update(
        edited_anchor=str(work / "anchor.png"),
        anchor_alpha=str(work / "alpha.png"),
        tracking_masks=str(vitex_mask),
        anchor_source="frame zero decoded from saved AnyText2 output",
    )
    exercise(text, "text")
    annotation = json.loads(
        (tempcompass / "splits/event order/q0073_1077507593/question.json").read_text()
    )
    record = json.loads(reorder_manifest.read_text())
    params = record["outputs"][0]["parameters"]
    row = {
        "id": "tempcompass/" + annotation["entry_id"],
        "dataset": "TempCompass",
        "task": "reorder_segments",
        "question": annotation["question"],
        "options": [o["text"] for o in annotation["options"]],
        "original": {
            "clip": str(tempcompass / "videos/1077507593.mp4"),
            "answer": annotation["ground_truth"]["text"],
        },
        "edit": {
            "segments": [
                {"event": "smoke", "seconds": params["smoke_source_seconds"]},
                {"event": "fire", "seconds": params["fire_source_seconds"]},
            ],
            "order": [1, 0],
            "answers": [{"sequence": ["fire", "smoke"], "answer": "Burning in fire"}],
        },
    }
    assert exercise(row, "reorder")["edited"]["answer"] == "Burning in fire"
    ground = {
        "id": "nextgqa/test/0",
        "dataset": "NExT-GQA",
        "task": "pad_video",
        "question": "what did the baby do after throwing the green cup away while on the floor near the end",
        "original": {
            "clip": "nextgqa-source/nextgqa_videos/1101/2574374895.mp4",
            "answer": [[23.0, 27.7]],
        },
        "edit": {"fraction": 0.05},
    }
    padded = exercise(ground, "pad")
    assert padded["edited"]["answer"][0][0] == 23.0 + padded["edit"]["prefix_seconds"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=os.getenv("COVE_ROOT", "."))
    parser.add_argument(
        "--five-output",
        type=Path,
        required=True,
        help="FiVE output directory containing the bus layers",
    )
    parser.add_argument(
        "--vitex-mask",
        type=Path,
        required=True,
        help="Tracking mask video for ViTeX example 129",
    )
    parser.add_argument(
        "--tempcompass", type=Path, required=True, help="TempCompass dataset directory"
    )
    parser.add_argument(
        "--reorder-manifest",
        type=Path,
        required=True,
        help="Edit manifest for the smoke/fire example",
    )
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    run(
        args.root.resolve(),
        args.name,
        args.five_output.resolve(),
        args.vitex_mask.resolve(),
        args.tempcompass.resolve(),
        args.reorder_manifest.resolve(),
    )
