import json
from argparse import Namespace

import pytest

from cove.evaluation import paper_tables
from cove.evaluation.paper_tables import COHORTS, tables


def test_match_uses_original_and_repetition_uses_separate_denominators(
    tmp_path, capsys, monkeypatch
):
    calls = []
    score = paper_tables.scored_rows

    def track(rows, cohort):
        calls.append((rows[0]["method"], rows[0]["epoch"]))
        return score(rows, cohort)

    monkeypatch.setattr(paper_tables, "scored_rows", track)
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
    assert sorted(calls) == [("full", 4), ("full", 5), ("lora", 10), ("release", 0)]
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
        "id": "text/1",
        "task": "replace_text",
        "dataset": "ViTeX-Bench",
        "model": "qwen3.5-9b",
        "revision": "sha",
        "protocol": "paper",
        "original_answer": "12",
        "rotation": 0,
        "options": None,
    }
    predictions = []
    for epoch, method, condition in (
        (0, "release", "release"),
        (10, "lora", "video_eval_qa"),
    ):
        for side, answer in (("original", "12"), ("edited", "05")):
            response = "12" if epoch == 10 else answer
            predictions.append(
                dict(
                    base,
                    epoch=epoch,
                    method=method,
                    condition=condition,
                    version=side,
                    expected=answer,
                    raw=response,
                )
            )
    path = tmp_path / "predictions.jsonl"
    path.write_text("\n".join(map(json.dumps, predictions)))
    ocr = tmp_path / "ocr.jsonl"
    ocr.write_text(json.dumps({"id": base["id"], "edited_ocr": "05!"}))
    tables(Namespace(cohort=None, predictions=[path], text_ocr=ocr))
    results = json.loads(capsys.readouterr().out)["fixed_epochs"]
    trained = next(r for r in results if r["epoch"] == 10)
    assert trained["table10"] == [
        {
            "dataset": "ViTeX-Bench",
            "exact_ocr_match": True,
            "n": 1,
            "release_correct": 1,
            "epoch10_correct": 0,
            "change_pp": -100,
        }
    ]


def test_scoring_checks_prediction_inputs_and_unique_manifest_ids(tmp_path):
    pair = {
        "id": "example",
        "task": "replace_text",
        "dataset": "ViTeX-Bench",
        "question": "What number?",
        "edit": {},
        "original": {"clip": "a.mp4", "answer": "12"},
        "edited": {"clip": "b.mp4", "answer": "05"},
    }
    file = tmp_path / "predictions.jsonl"
    cohort = tmp_path / "pairs.jsonl"
    predictions = []
    for epoch in (0, 10):
        for version in ("original", "edited"):
            view = pair[version]
            predictions.append(
                {
                    "id": pair["id"],
                    "task": pair["task"],
                    "dataset": pair["dataset"],
                    "version": version,
                    "clip": view["clip"],
                    "expected": view["answer"],
                    "original_answer": "12",
                    "question": pair["question"],
                    "options": None,
                    "model": "model",
                    "revision": "sha",
                    "protocol": "paper",
                    "method": "lora" if epoch else "release",
                    "epoch": epoch,
                    "condition": "video_eval_qa" if epoch else "release",
                    "raw": view["answer"],
                    "rotation": 0,
                }
            )
    file.write_text("\n".join(map(json.dumps, predictions)))
    cohort.write_text((json.dumps(pair) + "\n") * 2)
    with pytest.raises(ValueError, match="Duplicate pair ID"):
        paper_tables.build_tables([file], cohort)
    cohort.write_text(json.dumps(pair))
    assert len(paper_tables.build_tables([file], cohort)["fixed_epochs"]) == 2
    predictions[-1]["clip"] = "different.mp4"
    file.write_text("\n".join(map(json.dumps, predictions)))
    with pytest.raises(ValueError, match="disagrees with cohort"):
        paper_tables.build_tables([file], cohort)
    with pytest.raises(ValueError, match="trained inputs differ"):
        paper_tables.build_tables([file])
    with pytest.raises(ValueError, match="Unexpected prediction version"):
        paper_tables.scored_rows(
            [*predictions[:2], dict(predictions[-1], version="test")]
        )
