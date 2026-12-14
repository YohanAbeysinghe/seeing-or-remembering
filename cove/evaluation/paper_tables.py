import json
from collections import Counter, defaultdict
from statistics import mean

from cove.data import index_pairs, normalize, records
from cove.evaluation.edit_quality import normalize_ocr
from cove.evaluation.score import is_correct

COHORTS = {
    ("replace_text", "ViTeX-Bench"): 157,
    ("replace_text", "NewsVideoQA"): 844,
    ("remove_object", "CoVE"): 144,
    ("recolor_object", "CoVE"): 185,
    ("add_object", "MVBench"): 179,
    ("change_material", "FiVE"): 100,
    ("reorder_segments", "TempCompass"): 288,
}
SEMANTIC = {key[0] for key in COHORTS} - {"reorder_segments"}
TABLE2_COHORTS = {
    **COHORTS,
    ("pad_video", "NExT-GQA"): 5553,
    ("rotate_options", "MVBench"): 179,
}
GROUP_FIELDS = ("model", "revision", "protocol", "method", "condition", "epoch")
VERSIONS = ("original", "edited")


def scored_rows(rows, cohort=None):
    groups = defaultdict(list)
    for row in rows:
        if row["version"] not in VERSIONS:
            raise ValueError(f"Unexpected prediction version for {row['id']}")
        groups[row["id"], row["version"]].append(row)
    ids = {key[0] for key in groups}
    if cohort is not None and ids != set(cohort):
        raise ValueError(
            f"Prediction IDs differ from supplied cohort: {ids ^ set(cohort)}"
        )
    scores = []
    for pair in sorted(ids, key=lambda value: (type(value).__name__, value)):
        for version in VERSIONS:
            entries = groups[pair, version]
            if not entries:
                raise ValueError(f"Missing {pair} {version}")
            source = groups[pair, "original"][0]
            rotating = version == "edited" and source["task"] == "rotate_options"
            expected_count = len(source.get("options") or []) if rotating else 1
            if rotating and expected_count < 2:
                raise ValueError(f"Rotation needs at least two options for {pair}")
            if len(entries) != expected_count or {
                e["rotation"] for e in entries
            } != set(range(expected_count)):
                raise ValueError(f"Incomplete or duplicate rotations: {pair} {version}")
            first = next(e for e in entries if e["rotation"] == 0)
            if any(
                (e["task"], e["dataset"], e["original_answer"])
                != (source["task"], source["dataset"], source["original_answer"])
                or normalize(e.get("question", ""))
                != normalize(source.get("question", ""))
                for e in entries
            ):
                raise ValueError(f"Inconsistent paired prediction metadata for {pair}")
            if rotating:
                options = source["options"]
                for e in entries:
                    shift = e["rotation"]
                    if (
                        e["expected"] != source["expected"]
                        or e["options"] != options[shift:] + options[:shift]
                    ):
                        raise ValueError(
                            f"Invalid cyclic option order or semantic label for {pair}"
                        )
            if cohort is not None:
                sample = cohort[pair]
                view = sample[version]
                for e in entries:
                    options = view.get("options", sample.get("options"))
                    if options and expected_count > 1:
                        shift = e["rotation"]
                        options = options[shift:] + options[:shift]
                    if (
                        e["expected"] != view["answer"]
                        or e["original_answer"] != sample["original"]["answer"]
                        or e["task"] != sample["task"]
                        or e["dataset"] != sample["dataset"]
                        or e.get("options") != options
                        or ("clip" in e and e["clip"] != view["clip"])
                        or (
                            "question" in e
                            and e["question"]
                            != view.get("question", sample["question"])
                        )
                    ):
                        raise ValueError(
                            f"Prediction disagrees with cohort for {pair} {version}"
                        )
            correct = all(is_correct(e, e["expected"]) for e in entries)
            repeated = (
                version == "edited"
                and not correct
                and (first["task"], first["dataset"]) in COHORTS
                and is_correct(first, first["original_answer"])
            )
            scores.append((first, correct, repeated))
    return scores


def summarize(rows, cohort=None):
    return _summarize_scores(scored_rows(rows, cohort))


def _summarize_scores(scores):
    outputs = {}
    for version in VERSIONS:
        by_pair, by_task = defaultdict(list), defaultdict(list)
        semantic = defaultdict(list)
        errors = Counter()
        for row, correct, repeat in scores:
            if row["version"] != version:
                continue
            key = row["task"], row["dataset"]
            by_pair[key].append(int(correct))
            by_task[key[0]].append(int(correct))
            if key in COHORTS and key[0] in SEMANTIC:
                semantic[key[0]].append(int(correct))
            if (
                version == "edited"
                and key in COHORTS
                and normalize(row["expected"]) != normalize(row["original_answer"])
            ):
                errors["all"] += 1
                errors[
                    "repeat" if repeat else ("correct" if correct else "other_wrong")
                ] += 1
        missing = ["/".join(k) for k in COHORTS if k not in by_pair]
        semantic_missing = [k for k in COHORTS if k[0] in SEMANTIC and k not in by_pair]
        outputs[version] = {
            "table2": {
                task: {"correct": sum(v), "n": len(v), "percent": 100 * mean(v)}
                for task, v in sorted(by_task.items())
            },
            "table3_percent": None
            if missing
            else 100 * mean(mean(by_pair[k]) for k in COHORTS),
            "figure3_percent": None
            if semantic_missing
            else 100 * mean(mean(semantic[k]) for k in SEMANTIC),
            "missing_task_datasets": missing,
            "missing_table2_task_datasets": [
                "/".join(k) for k in TABLE2_COHORTS if k not in by_pair
            ],
            "paper_counts_match": set(by_pair) == set(TABLE2_COHORTS)
            and all(len(by_pair.get(k, [])) == n for k, n in TABLE2_COHORTS.items()),
            "cohort_counts": {
                "/".join(k): {
                    "observed": len(by_pair.get(k, [])),
                    "paper": n,
                    "correct": sum(by_pair.get(k, [])),
                    "percent": 100 * mean(by_pair[k]) if by_pair.get(k) else None,
                }
                for k, n in TABLE2_COHORTS.items()
            },
        }
        if version == "edited":
            outputs[version]["answer_changes"] = {
                k: errors[k] for k in ("all", "correct", "repeat", "other_wrong")
            }
    return outputs


def _compare_release(summary, previous, scores, baseline, key, ocr):
    """Compare aligned original/edited scores from the same evaluation cohort."""
    if len(baseline) != len(scores):
        raise ValueError("Release and trained prediction cohorts differ")
    old, old_orig, new = {}, {}, {}
    for before, after in zip(baseline, scores):
        a, b = before[0], after[0]
        if (a["id"], a["version"]) != (b["id"], b["version"]):
            raise ValueError("Release and trained prediction cohorts differ")
        if (a["expected"], a["original_answer"]) != (
            b["expected"],
            b["original_answer"],
        ):
            raise ValueError("Release and trained labels differ")
        if any(
            a.get(k) != b.get(k)
            for k in ("task", "dataset", "options", "question", "clip")
        ):
            raise ValueError(f"Release and trained inputs differ for {a['id']}")
        if a["version"] == "original":
            old_orig[a["id"]] = before[1]
        else:
            old[a["id"]] = before
            new[b["id"]] = after

    for version in VERSIONS:
        for task, value in summary[version]["table2"].items():
            value["change_from_release_pp"] = (
                value["percent"] - previous[version]["table2"][task]["percent"]
            )
    ids = [
        i
        for i, (r, _, _) in new.items()
        if (r["task"], r["dataset"]) in COHORTS
        and normalize(r["expected"]) != normalize(r["original_answer"])
    ]
    both = [i for i in ids if old[i][1] and old_orig[i] and not new[i][1]]
    summary["repetition_change"] = {
        "answer_changing_pairs": len(ids),
        "baseline_errors": sum(not old[i][1] for i in ids),
        "baseline_repetitions": sum(old[i][2] for i in ids),
        "net_additional_errors": sum(int(old[i][1]) - int(new[i][1]) for i in ids),
        "net_additional_repetitions": sum(int(new[i][2]) - int(old[i][2]) for i in ids),
        "post_errors": sum(not new[i][1] for i in ids),
        "post_repetitions": sum(new[i][2] for i in ids),
        "baseline_both_correct_post_errors": len(both),
        "repetitions_among_these": sum(new[i][2] for i in both),
    }
    counts = summary["repetition_change"]
    counts["net_additional_other_errors"] = (
        counts["net_additional_errors"] - counts["net_additional_repetitions"]
    )
    counts["post_other_errors"] = counts["post_errors"] - counts["post_repetitions"]
    by_task = defaultdict(list)
    for i in ids:
        by_task[new[i][0]["task"]].append(i)
    summary["edited"]["repetition_change_by_task_pp"] = {
        task: 100 * mean(int(new[i][2]) - int(old[i][2]) for i in task_ids)
        for task, task_ids in sorted(by_task.items())
    }
    if (
        ocr
        and key[0] in {"qwen3.5-9b", "qwen3.5-27b"}
        and key[3:] == ("lora", "video_eval_qa", 10)
    ):
        text_ids = {i for i in ids if new[i][0]["task"] == "replace_text"}
        if text_ids and ocr.keys() - text_ids:
            raise ValueError("Table 10 OCR IDs differ from the scored text cohort")
        by_ocr = defaultdict(list)
        for i in sorted(text_ids & ocr.keys()):
            row = new[i][0]
            by_ocr[
                row["dataset"], ocr[i] == normalize_ocr(str(row["expected"]))
            ].append(i)
        summary["table10"] = [
            {
                "dataset": dataset,
                "exact_ocr_match": exact,
                "n": len(items),
                "release_correct": sum(old[i][1] for i in items),
                "epoch10_correct": sum(new[i][1] for i in items),
                "change_pp": 100 * mean(int(new[i][1]) - int(old[i][1]) for i in items),
            }
            for (dataset, exact), items in sorted(by_ocr.items())
        ]


def build_tables(predictions, cohort=None, text_ocr=None):
    """Score each checkpoint once, then reuse the results for paired comparisons."""
    cohort = index_pairs(records(cohort)) if cohort else None
    ocr = {}
    if text_ocr:
        for record in records(text_ocr):
            if record["id"] in ocr or not isinstance(record["edited_ocr"], str):
                raise ValueError("Table 10 needs one OCR reading per paired ID")
            reading = normalize_ocr(record["edited_ocr"])
            if not reading:
                raise ValueError(
                    "Omit pairs without an OCR reading from the Table 10 manifest"
                )
            ocr[record["id"]] = reading
    groups = defaultdict(list)
    for file in predictions:
        for row in records(file):
            groups[tuple(row[k] for k in GROUP_FIELDS)].append(row)
    if not groups:
        raise ValueError("No predictions")
    scores = {key: scored_rows(groups.pop(key), cohort) for key in sorted(groups)}
    summaries = {key: _summarize_scores(rows) for key, rows in scores.items()}
    result = []
    for key, summary in summaries.items():
        release = (*key[:3], "release", "release", 0)
        if key[5] != 0 and release in scores:
            _compare_release(
                summary, summaries[release], scores[key], scores[release], key, ocr
            )
        result.append(dict(zip(GROUP_FIELDS, key), **summary))
    matches = []
    for lora in result:
        if (
            lora["method"] != "lora"
            or lora["epoch"] != 10
            or lora["condition"] != "video_eval_qa"
        ):
            continue
        original = lora["original"]["figure3_percent"]
        if original is None:
            continue
        full = [
            r
            for r in result
            if r["method"] == "full"
            and r["condition"] == lora["condition"]
            and (r["model"], r["revision"], r["protocol"])
            == (lora["model"], lora["revision"], lora["protocol"])
            and r["original"]["figure3_percent"] is not None
        ]
        if not full:
            continue

        def cohort_ids(r):
            key = tuple(r[k] for k in GROUP_FIELDS)
            return {
                (e["id"], e["dataset"], e["task"])
                for e, _, _ in scores[key]
                if e["task"] in SEMANTIC
            }

        if any(cohort_ids(r) != cohort_ids(lora) for r in full):
            raise ValueError(
                "Matched-accuracy comparison requires identical semantic cohorts"
            )
        closest = min(
            full,
            key=lambda r: (
                abs(r["original"]["figure3_percent"] - original),
                r["epoch"],
            ),
        )
        matches.append(
            {
                "model": lora["model"],
                "lora_epoch": 10,
                "full_epoch": closest["epoch"],
                "available_full_epochs": sorted(r["epoch"] for r in full),
                "complete_full_trajectory": {r["epoch"] for r in full}
                == set(range(1, 11)),
                "original_gap_pp": original - closest["original"]["figure3_percent"],
                "edited_gap_pp": lora["edited"]["figure3_percent"]
                - closest["edited"]["figure3_percent"],
            }
        )
    totals = defaultdict(Counter)
    for r in result:
        if "repetition_change" in r:
            totals[(r["protocol"], r["method"], r["condition"], r["epoch"])].update(
                r["repetition_change"]
            )
    pooled = [
        dict(zip(("protocol", "method", "condition", "epoch"), key), **counts)
        for key, counts in totals.items()
    ]
    return {
        "fixed_epochs": result,
        "matched_on_original": matches,
        "pooled_repetition": pooled,
    }


def tables(args):
    result = build_tables(
        args.predictions, args.cohort, getattr(args, "text_ocr", None)
    )
    print(json.dumps(result, indent=2))
