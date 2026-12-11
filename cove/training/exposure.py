from cove.data import prompt, target

CONDITIONS = ("video_eval_qa", "qa_only", "video_other_qa")


def training_examples(rows, root, condition, alternatives=None):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown exposure condition {condition}")
    eval_qa = {
        (
            r[v].get("question", r["question"]).strip().casefold(),
            str(r[v]["answer"]).strip().casefold(),
        )
        for r in rows
        for v in ("original", "edited")
    }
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
            if (question.strip().casefold(), str(answer).strip().casefold()) in eval_qa:
                raise ValueError("Alternative pool overlaps evaluation QA")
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
