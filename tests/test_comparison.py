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


def test_readable_text_comparison_uses_edited_qa_answer(tmp_path, capsys):
    base = {
        "id": "text/1", "task": "replace_text", "dataset": "ViTeX-Bench",
        "model": "qwen3.5-9b", "revision": "sha", "protocol": "paper",
        "original_answer": "12", "rotation": 0, "options": None,
    }
    predictions = []
    for epoch, method, condition in ((0, "release", "release"), (10, "lora", "video_eval_qa")):
        for side, answer in (("original", "12"), ("edited", "05")):
            response = "12" if epoch == 10 else answer
            predictions.append(dict(
                base, epoch=epoch, method=method, condition=condition,
                version=side, expected=answer, raw=response,
            ))
    path = tmp_path / "predictions.jsonl"
    path.write_text("\n".join(map(json.dumps, predictions)))
    ocr = tmp_path / "ocr.jsonl"
    ocr.write_text(json.dumps({"id": base["id"], "edited_ocr": "05!"}))
    tables(Namespace(cohort=None, predictions=[path], text_ocr=ocr))
    results = json.loads(capsys.readouterr().out)["fixed_epochs"]
    trained = next(r for r in results if r["epoch"] == 10)
    assert trained["table10"] == [{
        "dataset": "ViTeX-Bench", "exact_ocr_match": True, "n": 1,
        "release_correct": 1, "epoch10_correct": 0, "change_pp": -100,
    }]
