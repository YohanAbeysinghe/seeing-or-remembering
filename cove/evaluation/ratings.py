import csv
import json
from collections import Counter

from cove.data import index_pairs, records

TASKS = {
    "Object removal": "remove_object",
    "Object recoloring": "recolor_object",
    "Object addition": "add_object",
    "Material change": "change_material",
    "Scene-text replacement": "replace_text",
}
CRITERIA = ("Answer changed", "Frame-consistent", "Artifact-free")


def ratings(args):
    cohort = index_pairs(records(args.cohort)) if args.cohort else None
    counts = {task: Counter() for task in TASKS.values()}
    text_datasets = Counter()
    seen = set()
    reviewers = set()
    with args.csv.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        header = next((line for line in rows if line and line[0] == "Pair ID"), None)
        if not header:
            raise ValueError("Missing pair ratings CSV header")
        for row in csv.DictReader(stream, fieldnames=header):
            key = row["Pair ID"].strip()
            if not key:
                continue
            task = TASKS[row["Semantic edit type"]]
            dataset = row["Dataset"]
            pair_reviewers = {row["R1 ID"].strip(), row["R2 ID"].strip()}
            if key in seen or len(pair_reviewers) != 2 or "" in pair_reviewers:
                raise ValueError(
                    f"{key}: expected one pair with two distinct reviewers"
                )
            if cohort is not None and (
                key not in cohort
                or (cohort[key]["task"], cohort[key]["dataset"]) != (task, dataset)
            ):
                raise ValueError(f"{key}: rating does not match the paired cohort")
            seen.add(key)
            reviewers.update(pair_reviewers)
            judgments = [
                row[f"{criterion} · R{reviewer}"]
                for criterion in CRITERIA
                for reviewer in (1, 2)
            ]
            if set(judgments) - {"Pass", "Flag"}:
                raise ValueError(f"{key}: expected Pass or Flag for every criterion")
            counts[task].update(
                pairs=1,
                answer_changed=int(judgments[:2] == ["Pass", "Pass"]),
                all_three=int(judgments == ["Pass"] * 6),
            )
            if task == "replace_text":
                text_datasets[dataset] += 1
    result = {
        "by_task": counts,
        "overall": {
            key: sum(c[key] for c in counts.values())
            for key in ("pairs", "answer_changed", "all_three")
        },
        "reviewers": len(reviewers),
        "study_counts_match": (
            len(reviewers) == 12
            and all(c["pairs"] == 20 for c in counts.values())
            and text_datasets == {"ViTeX-Bench": 10, "NewsVideoQA": 10}
        ),
        "verified_against_cohort": cohort is not None,
    }
    print(json.dumps(result, indent=2))
