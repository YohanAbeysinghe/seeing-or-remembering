"""Mask geometry adapted from the archived ViTeX 07_run_vitex_batch.py."""

from typing import Any

import cv2
import numpy as np

from cove.editing.add_object import composite


def mask_bbox(mask: Any) -> tuple[int, int, int, int]:
    import cv2

    coordinates = cv2.findNonZero(mask)
    if coordinates is None:
        raise ValueError("Mask frame is empty")
    x, y, width, height = cv2.boundingRect(coordinates)
    return x, y, x + width, y + height


def geometry(mask: Any, reference_axis: Any | None = None) -> tuple[Any, Any, Any]:
    import numpy as np

    ys, xs = np.nonzero(mask > 0)
    if len(xs) < 4:
        raise ValueError("Mask contains fewer than four foreground pixels")
    points = np.column_stack((xs, ys)).astype(np.float64)
    centroid = points.mean(axis=0)
    covariance = np.cov(points - centroid, rowvar=False)
    values, vectors = np.linalg.eigh(covariance)
    primary = vectors[:, int(values.argmax())]
    if reference_axis is not None and float(primary @ reference_axis) < 0:
        primary = -primary
    secondary = np.array([-primary[1], primary[0]], dtype=np.float64)
    basis = np.column_stack((primary, secondary))
    projections = (points - centroid) @ basis
    lower = projections.min(axis=0)
    upper = projections.max(axis=0)
    center = centroid + basis @ ((lower + upper) / 2.0)
    spans = np.maximum(upper - lower, 1.0)
    return center, basis, spans


def affine_from_masks(anchor_mask: Any, destination_mask: Any, method: str) -> Any:
    import numpy as np

    if method == "axis_aligned":
        ax1, ay1, ax2, ay2 = mask_bbox(anchor_mask)
        dx1, dy1, dx2, dy2 = mask_bbox(destination_mask)
        scale_x = (dx2 - dx1) / max(1, ax2 - ax1)
        scale_y = (dy2 - dy1) / max(1, ay2 - ay1)
        return np.array(
            [[scale_x, 0.0, dx1 - scale_x * ax1], [0.0, scale_y, dy1 - scale_y * ay1]],
            dtype=np.float32,
        )
    anchor_center, anchor_basis, anchor_spans = geometry(anchor_mask)
    destination_center, destination_basis, destination_spans = geometry(
        destination_mask, anchor_basis[:, 0]
    )
    linear = (
        destination_basis @ np.diag(destination_spans / anchor_spans) @ anchor_basis.T
    )
    translation = destination_center - linear @ anchor_center
    matrix = np.column_stack((linear, translation)).astype(np.float32)
    if not np.isfinite(matrix).all():
        raise ValueError("Mask-derived affine transform is non-finite")
    return matrix


def transfer_anchor(source, data, settings):
    from cove.video import decode

    frames, fps = decode(source)
    masks, mask_fps = decode(data / settings["tracking_masks"])
    if len(frames) != len(masks) or abs(fps - mask_fps) > 0.001:
        raise ValueError("Text mask timeline differs from the source")
    index = settings.get("anchor_frame", 0)
    anchor = cv2.imread(str(data / settings["edited_anchor"]))
    if anchor is None or anchor.shape != frames[index].shape:
        raise ValueError("Need a full-frame edited anchor in source coordinates")
    h, w = anchor.shape[:2]
    tracking = [
        np.uint8(cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY) > 127) for mask in masks
    ]
    alpha = cv2.imread(str(data / settings["anchor_alpha"]), cv2.IMREAD_GRAYSCALE)
    if alpha is None or alpha.shape != (h, w):
        raise ValueError("Need the anchor edit mask, distinct from the tracking mask")

    def blended():
        for i, (frame, mask) in enumerate(zip(frames, tracking)):
            if mask.sum() < 4:
                yield frame
                continue
            if i == index:
                yield anchor
                continue
            matrix = affine_from_masks(
                tracking[index], mask, settings.get("transform", "pca_affine")
            )
            patch = cv2.warpAffine(anchor, matrix, (w, h))
            weight = cv2.warpAffine(alpha, matrix, (w, h)).astype(np.float32) / 255.0
            radius = settings.get("feather", 3)
            if radius:
                weight = cv2.GaussianBlur(
                    weight, (2 * radius + 1, 2 * radius + 1), radius / 2
                )
            yield composite(frame, patch, weight)

    return blended(), fps
