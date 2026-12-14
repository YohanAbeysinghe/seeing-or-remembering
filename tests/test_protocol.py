import json
from itertools import repeat

import numpy as np
import pytest

from cove.controls.pad_video import pad
from cove.controls.reorder_segments import reorder
from cove.controls.rotate_options import rotations
from cove.data import load_pairs, validate_pair
from cove.evaluation.paper_tables import COHORTS, summarize
from cove.evaluation.score import is_correct
from cove.training.exposure import training_examples


def test_holdout_and_qa_only(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for name in ("a", "b"):
        (data / name).write_text(name)
    r = dict(
        id="1",
        dataset="MVBench",
        task="add_object",
        question="Count?",
        edit={},
        original=dict(clip="a", answer="1"),
        edited=dict(clip="b", answer="2"),
        options=["2", "1"],
    )
    file = tmp_path / "pairs"
    file.write_text(json.dumps(r))
    rows = load_pairs(file, tmp_path)
    (ex,) = training_examples(rows, tmp_path, "video_eval_qa")
    assert ex["video"] == data / "a" and ex["target"] == "B" and "edit" not in ex
    assert training_examples(rows, tmp_path, "qa_only")[0]["video"] is None
    with pytest.raises(ValueError):
        training_examples(rows, tmp_path, "video_other_qa")
    alt = {
        "1": {
            "original_clip": "a",
            "source": "pool item 4",
            "question": "Color?",
            "answer": "brown",
        }
    }
    assert (
        training_examples(rows, tmp_path, "video_other_qa", alt)[0]["target"] == "brown"
    )
    (data / "alias").symlink_to(data / "b")
    r["original"]["clip"] = "alias"
    file.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="edited asset"):
        load_pairs(file, tmp_path)
    (data / "copy").write_bytes((data / "b").read_bytes())
    r["original"]["clip"] = "copy"
    file.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="edited asset"):
        load_pairs(file, tmp_path)


def test_remapping():
    video = list(repeat(np.ones((2, 2, 3)), 40))
    frames, label = pad(video, 1, [[10, 13]])
    assert len(frames) == 42 and label == [[12, 15]] and not frames[0].any()
    out, answer = reorder(
        [1, 2, 3, 4],
        1,
        [{"seconds": [0, 2], "event": "a"}, {"seconds": [2, 4], "event": "b"}],
        [1, 0],
        [{"sequence": ["b", "a"], "answer": "b then a"}],
    )
    assert out == [3, 4, 1, 2] and answer == "b then a"
    assert [o.index(a) for _, o, a in rotations(["a", "b", "c"], "a")] == [0, 2, 1]
    assert is_correct({"raw": "[10, 13]", "task": "pad_video"}, [[0, 1], [10, 14]])
    assert not is_correct({"raw": "[10, 12]", "task": "pad_video"}, [[10, 14]])


def test_weighting():
    rows = []
    for task, dataset in COHORTS:
        for i in range(9 if dataset == "ViTeX-Bench" else 1):
            for version in ("original", "edited"):
                rows.append(
                    dict(
                        id=f"{task}-{dataset}-{i}",
                        version=version,
                        task=task,
                        dataset=dataset,
                        expected="yes",
                        original_answer="no",
                        raw="no" if dataset == "ViTeX-Bench" else "yes",
                        rotation=0,
                        options=None,
                    )
                )
    summary = summarize(rows)["edited"]
    assert summary["table2"]["replace_text"]["percent"] == 10
    assert summary["table3_percent"] == pytest.approx(600 / 7)
    assert summary["figure3_percent"] == pytest.approx(82)
    assert summary["answer_changes"]["repeat"] == 9


def test_rotation_requires_every_answer():
    base = dict(
        id="1",
        dataset="MVBench",
        task="rotate_options",
        expected="one",
        original_answer="one",
    )
    rows = [
        dict(base, version="original", options=["one", "two"], rotation=0, raw="A"),
        dict(base, version="edited", options=["one", "two"], rotation=0, raw="A"),
        dict(base, version="edited", options=["two", "one"], rotation=1, raw="A"),
    ]
    assert summarize(rows)["edited"]["table2"]["rotate_options"]["correct"] == 0
    with pytest.raises(ValueError, match="rotations"):
        summarize(rows[:-1])
    with pytest.raises(ValueError, match="rotations"):
        summarize([rows[0], dict(rows[1], options=["one"])])
    assert summarize(rows) == summarize(list(reversed(rows)))


@pytest.mark.parametrize(
    "interval", [[2, 1], [1, 1], [False, True], [-1, 2], [0, float("inf")], [1], []]
)
def test_grounding_rejects_invalid_spans_in_predictions_and_labels(interval):
    assert not is_correct({"task": "pad_video", "raw": json.dumps(interval)}, [[0, 1]])
    pair = {
        "id": "grounding",
        "dataset": "NExT-GQA",
        "task": "pad_video",
        "question": "When?",
        "edit": {"prefix_seconds": 1},
        "original": {"clip": "a.mp4", "answer": interval},
        "edited": {"clip": "b.mp4", "answer": [t + 1 for t in interval]},
    }
    with pytest.raises(ValueError, match="grounding intervals"):
        validate_pair(pair)


def test_pair_enforces_question_answer_and_grounding_shift():
    pair = {
        "id": "test",
        "dataset": "MVBench",
        "task": "add_object",
        "question": "How many?",
        "edit": {},
        "original": {"clip": "source.mp4", "answer": "ONE"},
        "edited": {"clip": "edit.mp4", "answer": "two", "question": "What color?"},
    }
    with pytest.raises(ValueError, match="same question"):
        validate_pair(pair)
    pair["edited"] = {"clip": "edit.mp4", "answer": " one "}
    with pytest.raises(ValueError, match="change the correct answer"):
        validate_pair(pair)
    pair.update(task="pad_video", edit={"prefix_seconds": 2})
    pair["original"]["answer"] = [[10, 13], [14, 15]]
    pair["edited"]["answer"] = [[12, 15], [16, 17]]
    validate_pair(pair)
    pair["edited"]["answer"][1][0] = 14
    with pytest.raises(ValueError, match="black prefix"):
        validate_pair(pair)


def test_video_only_excludes_normalized_qa_from_other_cohorts(tmp_path):
    pair = {
        "id": "source",
        "question": "How many?",
        "task": "add_object",
        "original": {"clip": "source.mp4", "answer": "one"},
        "edited": {"clip": "edit.mp4", "answer": "two"},
    }
    other = {
        "question": "What material?",
        "original": {"answer": "gold foil"},
        "edited": {"answer": "silver foil"},
    }
    alternatives = {
        "source": {
            "source": "separate manifest",
            "original_clip": "source.mp4",
            "question": " What material? ",
            "answer": "Silver  foil",
        }
    }
    with pytest.raises(ValueError, match="overlaps"):
        training_examples(
            [pair], tmp_path, "video_other_qa", alternatives, [pair, other]
        )
