import numpy as np
import pytest

from cove.evaluation.quality_features import clip_metrics
from cove.evaluation.edit_quality import frechet, seq_accuracy


def test_frozen_features():
    keys = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    embedded = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]])
    assert (
        clip_metrics({"source_keys": keys, "edited_keys": keys}, {"DINO"})["DINO"] == 0
    )
    assert (
        clip_metrics(
            {"object_embeddings": embedded, "visible": [1, 1, 0, 1, 1]}, {"Subject"}
        )["Subject"]
        == 1
    )
    image = np.ones((1, 2, 2, 3), dtype=np.uint8) * 255
    assert (
        clip_metrics(
            {"withheld_middle": image, "interpolated_middle": np.zeros_like(image)},
            {"Motion"},
        )["Motion"]
        == 0
    )
    assert frechet([[0], [1]], [[1], [2]]) == pytest.approx(1)
    score = seq_accuracy(
        [
            {"source_detectable": True, "edited_ocr": "05!"},
            {"source_detectable": False, "edited_ocr": ""},
        ],
        "05",
    )
    assert score == 1


def test_source_flow():
    x = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    moved = np.roll(x, 1, axis=1)
    flow = np.zeros((1, 2, 2, 2), dtype=np.float32)
    flow[..., 0] = 1
    bundle = {
        "edited": np.stack((x, moved)),
        "source_flow": flow,
        "eligible": np.ones((1, 2, 2), bool),
    }
    assert clip_metrics(bundle, {"Warp_c"}) == {"Warp_c": 0}
