from itertools import zip_longest

import numpy as np
import pytest

from cove.editing.add_object import render_insertion
from cove.editing.sam import propagate_masks


def test_insertion_preserves_geometry_timestamps_and_outside_pixels(tmp_path):
    av = pytest.importorskip("av")
    source = tmp_path / "source.mp4"
    edited = tmp_path / "edited.mp4"
    with av.open(str(source), "w") as container:
        stream = container.add_stream("libx264rgb", rate=4)
        stream.width, stream.height, stream.pix_fmt = 64, 32, "bgr24"
        for index in range(8):
            pixels = np.full((32, 64, 3), index * 20, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="bgr24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    spec = {"temporal": {
        "window_start_seconds": 0.5, "window_duration_seconds": 1.0,
        "sampling_fps": 2, "num_frames": 2,
    }}
    generated = [np.full((24, 24, 3), 240, dtype=np.uint8)] * 2
    alpha = np.zeros((24, 24), dtype=np.float32)
    alpha[8:16, 8:16] = 1
    render_insertion(source, edited, spec, generated, [alpha, alpha])
    with av.open(str(source)) as a, av.open(str(edited)) as b:
        for x, y in zip_longest(a.decode(video=0), b.decode(video=0)):
            assert (x.time, x.width, x.height) == (y.time, y.width, y.height)
            old, new = [f.to_ndarray(format="bgr24") for f in (x, y)]
            different = np.any(old != new, axis=-1)
            assert different.any() == (0.5 <= x.time < 1.5)
            assert not different[:, :20].any()


def test_sam_selects_prompted_mask_and_propagates_in_both_directions():
    target = np.zeros((12, 16), dtype=bool)
    target[2:7, 3:8] = True
    distractor = np.ones_like(target)
    requests = []

    class Predictor:
        def handle_request(self, request):
            requests.append(request)
            if request["type"] == "start_session":
                return {"session_id": "s"}
            if request["type"] == "add_prompt":
                return {"outputs": {"out_obj_ids": [3, 7], "out_binary_masks": [distractor, target]}}

        def handle_stream_request(self, request):
            assert request["propagation_direction"] == "both"
            yield {"frame_index": 2, "outputs": {"out_obj_ids": [7], "out_binary_masks": [target]}}
            yield {"frame_index": 0, "outputs": {"out_obj_ids": [3], "out_binary_masks": [distractor]}}

    (track,) = propagate_masks(Predictor(), "/sample", 3, target.shape, 1, [(3, 2, 8, 7)], None)
    assert not track[0].any()
    assert np.array_equal(track[1], target) and np.array_equal(track[2], target)
    assert requests[1]["bounding_boxes"] == [[3 / 16, 2 / 12, 5 / 16, 5 / 12]]
    assert requests[-1]["type"] == "close_session"
