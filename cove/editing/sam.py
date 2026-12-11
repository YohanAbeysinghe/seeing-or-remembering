import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def track_masks(frames, reference, device, *, boxes=(), seed_mask=None):
    import torch

    if (
        not frames or not 0 <= reference < len(frames)
        or bool(boxes) == (seed_mask is not None)
    ):
        raise ValueError("SAM 3.1 requires a valid reference frame and either boxes or one seed mask")
    repo = os.getenv("SAM3_REPO")
    if repo:
        repo = str(Path(repo).expanduser().resolve(strict=True))
        if repo not in sys.path:
            sys.path.insert(0, repo)
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    checkpoint = Path(os.environ["SAM3_CHECKPOINT"]).expanduser().resolve(strict=True)
    with torch.cuda.device(device), TemporaryDirectory(prefix="cove-sam-") as directory:
        predictor = build_sam3_multiplex_video_predictor(
            checkpoint_path=str(checkpoint), use_fa3=False, async_loading_frames=False
        )
        for index, frame in enumerate(frames):
            if not cv2.imwrite(str(Path(directory) / f"{index:07d}.jpg"), frame):
                raise OSError(f"Could not write SAM 3.1 frame {index}")
        return propagate_masks(
            predictor, directory, len(frames), frames[0].shape[:2], reference, boxes, seed_mask
        )


def propagate_masks(predictor, directory, count, shape, reference, boxes, seed_mask):
    h, w = shape
    prompts = []
    for box in boxes:
        x0, y0, x1, y1 = np.asarray(box, dtype=int).clip([0, 0, 0, 0], [w, h, w, h])
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"Empty SAM box: {box}")
        extent = np.zeros(shape, dtype=bool)
        extent[y0:y1, x0:x1] = True
        prompt = {
            "bounding_boxes": [[x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h]],
            "bounding_box_labels": [1],
        }
        prompts.append((extent, prompt))
    if seed_mask is not None:
        extent = np.asarray(seed_mask, dtype=bool)
        if extent.shape != shape or not extent.any():
            raise ValueError("SAM seed mask must be nonempty and match the video frame")
        distance = cv2.distanceTransform(extent.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = np.unravel_index(np.argmax(distance), shape)
        prompt = {"points": [[x / w, y / h]], "point_labels": [1], "obj_id": 1}
        prompts.append((extent, prompt))

    tracks = []
    for extent, prompt in prompts:
        session = predictor.handle_request({
            "type": "start_session", "resource_path": directory
        })["session_id"]
        try:
            outputs = predictor.handle_request({
                "type": "add_prompt", "session_id": session, "frame_index": reference, **prompt
            })["outputs"]
            matching = []
            for object_id, mask in zip(outputs["out_obj_ids"], outputs["out_binary_masks"]):
                mask = np.asarray(mask, dtype=bool).reshape(shape)
                overlap = np.count_nonzero(extent & mask)
                if overlap:
                    matching.append((overlap / np.count_nonzero(extent | mask), int(object_id), mask))
            if not matching:
                raise ValueError("SAM 3.1 failed to segment the reference object")
            _, object_id, seed = max(matching, key=lambda item: item[0])
            masks = [np.zeros(shape, dtype=np.uint8) for _ in range(count)]
            masks[reference] = seed.astype(np.uint8)
            for prediction in predictor.handle_stream_request({
                "type": "propagate_in_video", "session_id": session, "start_frame_index": reference,
                "propagation_direction": "both" if reference else "forward",
            }):
                outputs = prediction["outputs"]
                for current_id, mask in zip(outputs["out_obj_ids"], outputs["out_binary_masks"]):
                    if int(current_id) == object_id and np.any(mask):
                        index = prediction["frame_index"]
                        masks[index] = np.asarray(mask, dtype=np.uint8).reshape(shape)
            tracks.append(masks)
        finally:
            predictor.handle_request({"type": "close_session", "session_id": session})
    return tracks
