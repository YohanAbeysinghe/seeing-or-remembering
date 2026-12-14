import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cove.data import file_hash, records
from cove.evaluation.predict import write_predictions
from cove.video import decode, sample


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "cove.cli", *args],
        check=True,
        text=True,
        capture_output=True,
    )


def test_cpu_quick_start_and_replay(tmp_path, monkeypatch):
    root = tmp_path / "demo assets"
    monkeypatch.setenv("COVE_ROOT", str(root))
    first = cli("demo")
    pairs = Path(first.stdout.strip())
    assert "Original  Red   1/1" in first.stderr
    assert "Edited    Blue  1/1" in first.stderr
    assert json.loads(cli("check", "--pairs", pairs).stdout) == {
        "pairs": 1,
        "pairs_sha256": file_hash(pairs),
        "cohorts": {"reorder_segments/Synthetic": 1},
    }
    (pair,) = records(pairs)
    for version, colors in (("original", [2, 0]), ("edited", [0, 2])):
        clip = root / "data" / pair[version]["clip"]
        frames, fps = decode(clip)
        assert fps == 4 and len(frames) == 8
        # OpenCV decodes in BGR order. The two halves must actually swap.
        assert [int(frame.mean((0, 1)).argmax()) for frame in frames] == [
            colors[i // 4] for i in range(8)
        ]
        sampled, meta = sample(clip, 16, 128 * 128)
        assert meta["frames_indices"] == [i // 2 for i in range(16)]
        np.testing.assert_array_equal(sampled, np.repeat(frames, 2, axis=0)[..., ::-1])

    predictions = pairs.parent / "predictions.jsonl"
    scores = (pairs.parent / "scores.json").read_text()
    assert cli("tables", predictions, "--cohort", pairs).stdout == scores
    spec = pairs.parent.parent / "spec.json"
    replay = Path(cli("edit", "--spec", spec, "--output", "replay").stdout.strip())
    assert records(replay)[0]["edited"]["answer"] == "Blue"
    second = Path(cli("demo").stdout.strip())
    assert second != pairs and pairs.is_file()
    assert (second.parent / "scores.json").read_text() == scores


def test_interrupted_prediction_is_retryable_and_preserves_completed_files(tmp_path):
    output = tmp_path / "run" / "epoch-1.jsonl"

    def interrupted():
        yield {"id": "1"}
        assert not output.exists()
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        write_predictions(output, interrupted())
    assert not list(output.parent.iterdir())
    completed = [{"id": "1"}, {"id": "2"}]
    write_predictions(output, completed)
    with pytest.raises(FileExistsError):
        write_predictions(output, [{"id": "3"}])
    assert records(output) == completed
