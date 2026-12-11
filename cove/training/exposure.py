from collections import Counter

from cove.data import normalize, prompt, records, target, validate_pair
from cove.evaluation.paper_tables import COHORTS

CONDITIONS = ("video_eval_qa", "qa_only", "video_other_qa")


def exposure_data(args, rows, require_full_cohort):
    pool = records(args.alternatives) if args.alternatives else []
    alternatives = {r["id"]: r for r in pool}
    if len(alternatives) != len(pool):
        raise ValueError("Duplicate alternative QA mapping")
    path = getattr(args, "evaluation_cohort", None)
    if args.condition == "video_other_qa" and require_full_cohort and not path:
        raise ValueError("Paper video-only exposure requires --evaluation-cohort with the complete seven-task QA manifest")
    if path and args.condition != "video_other_qa":
        raise ValueError("--evaluation-cohort is for video-only exposure")
    evaluation = records(path) if path else None
    if evaluation is not None:
        enrolled = {}
        for row in evaluation:
            validate_pair(row)
            if row.get("cohort") == "raw" or row["id"] in enrolled:
                raise ValueError("The evaluation manifest must contain unique QA-selected pairs")
            enrolled[row["id"]] = row
        sizes = Counter((r["task"], r["dataset"]) for r in evaluation)
        if require_full_cohort and any(sizes[key] != n for key, n in COHORTS.items()):
            raise ValueError("The evaluation manifest does not match the paper's seven cohort sizes")
        for row in rows:
            reference = enrolled.get(row["id"])
            if reference is None or any(
                row.get(field) != reference.get(field)
                for field in ("dataset", "task", "question", "original", "edited", "options")
            ):
                raise ValueError(f"{row['id']}: training pair differs from the evaluation manifest")
    return pool, alternatives, evaluation


def training_examples(rows, root, condition, alternatives=None, evaluation=None):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown exposure condition {condition}")
    if condition == "video_other_qa":
        eval_qa = {
            (normalize(r[v].get("question", r["question"])), normalize(r[v]["answer"]))
            for r in (evaluation if evaluation is not None else rows)
            for v in ("original", "edited")
        }
        if any(
            (normalize(alt["question"]), normalize(alt["answer"])) in eval_qa
            for alt in (alternatives or {}).values()
        ):
            raise ValueError("Alternative pool overlaps evaluation QA")
    examples = []
    for row in rows:
        source = row["original"]
        question, answer = source.get("question", row["question"]), source["answer"]
        options = source.get("options", row.get("options"))
        if condition == "video_other_qa":
            alt = (alternatives or {}).get(row["id"])
            if (
                not alt
                or not alt.get("source")
                or alt["original_clip"] != source["clip"]
            ):
                raise ValueError(
                    f"{row['id']}: need sourced alternative QA for the same original clip"
                )
            question, answer, options = (
                alt["question"],
                alt["answer"],
                alt.get("options"),
            )
        video = None if condition == "qa_only" else root / "data" / source["clip"]
        task = row["task"] if condition != "video_other_qa" else None
        examples.append(
            {
                "id": row["id"],
                "video": video,
                "prompt": prompt(question, options, task),
                "target": target(answer, options),
            }
        )
    return examples
