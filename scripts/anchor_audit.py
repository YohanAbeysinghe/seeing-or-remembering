"""Rescore selected OCR readings saved by the anchor editors (Supplement C.3)."""

import argparse
import json
from collections import Counter
from pathlib import Path

from cove.data import records
from cove.editing.anytext2 import levenshtein_distance, normalize_text


def audit(manifests, output):
    counts = Counter()
    with output.open("x") as stream:
        for manifest in manifests:
            for row in records(manifest):
                meta = json.loads(Path(row["edit"]["record"]).read_text())
                if "selected_candidate" in meta["anchor"]:
                    candidate = meta["anchor"]["selected_candidate"]
                else:
                    (candidate,) = [
                        c
                        for c in meta["optimization"]["candidates"]
                        if c.get("selected")
                    ]
                reading = normalize_text(candidate.get("ocr_text") or "")
                qa_target = normalize_text(row["edited"]["answer"])
                target = normalize_text(
                    meta.get("optimization", {}).get("conditioned_target_text")
                    or row["edited"]["answer"]
                )
                old = bool(candidate.get("source_text_residual_detected"))
                exact = bool(reading) and reading == target and not old
                relaxed = (
                    bool(reading)
                    and not old
                    and levenshtein_distance(reading, target) <= 0.2 * len(target)
                )
                counts[row["dataset"], "count"] += 1
                counts[row["dataset"], "qa_exact"] += (
                    bool(reading) and not old and reading == qa_target
                )
                counts[row["dataset"], "qa_relaxed"] += (
                    bool(reading)
                    and not old
                    and levenshtein_distance(reading, qa_target) <= 0.2 * len(qa_target)
                )
                counts[row["dataset"], "exact"] += exact
                counts[row["dataset"], "relaxed"] += relaxed
                stream.write(
                    json.dumps(
                        {
                            "id": row["id"],
                            "dataset": row["dataset"],
                            "record": row["edit"]["record"],
                            "ocr": reading,
                            "render_target": target,
                            "qa_target": qa_target,
                            "old_text": old,
                            "exact": exact,
                            "relaxed": relaxed,
                        }
                    )
                    + "\n"
                )
    for dataset in sorted({d for d, _ in counts}):
        print(
            dataset,
            {
                k: counts[dataset, k]
                for k in ("count", "exact", "relaxed", "qa_exact", "qa_relaxed")
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    audit(args.manifests, args.output)
