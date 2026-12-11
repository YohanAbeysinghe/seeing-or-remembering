import json
from argparse import Namespace

from cove.evaluation.paper_tables import COHORTS, tables


def test_match_uses_original_and_repetition_uses_separate_denominators(
    tmp_path, capsys
):
    predictions = []
    for method, epoch in [("release", 0), ("lora", 10), ("full", 4), ("full", 5)]:
        for task, dataset in COHORTS:
            for version in ("original", "edited"):
                answer = "old" if version == "original" else "new"
                prediction = answer
                if method == "full" and epoch == 4 and version == "original":
                    prediction = "other"
                if version == "edited" and (
                    method == "lora" or (method == "full" and epoch == 5)
                ):
                    prediction = "old" if method == "lora" else "other"
                predictions.append(
                    dict(
                        model="model",
                        revision="sha",
                        protocol="paper",
                        method=method,
                        condition="release" if method == "release" else "video_eval_qa",
                        epoch=epoch,
                        task=task,
                        dataset=dataset,
                        id=f"{dataset}/{task}",
                        original_answer="old",
                        version=version,
                        expected=answer,
                        raw=prediction,
                        options=None,
                        rotation=0,
                    )
                )
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in predictions))
    tables(Namespace(cohort=None, predictions=[path]))
    result = json.loads(capsys.readouterr().out)
    (match,) = result["matched_on_original"]
    assert match["full_epoch"] == 5 and match["original_gap_pp"] == 0
    assert not match["complete_full_trajectory"]
    lora = next(r for r in result["fixed_epochs"] if r["method"] == "lora")
    assert lora["edited"]["table2"]["replace_text"]["change_from_release_pp"] == -100
    assert lora["repetition_change"] == dict(
        answer_changing_pairs=7,
        baseline_errors=0,
        baseline_repetitions=0,
        net_additional_other_errors=0,
        post_other_errors=0,
        net_additional_errors=7,
        net_additional_repetitions=7,
        post_errors=7,
        post_repetitions=7,
        baseline_both_correct_post_errors=7,
        repetitions_among_these=7,
    )
