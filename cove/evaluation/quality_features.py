"""Table 12 metrics on aligned, independently defined crops and extractor outputs."""

from functools import lru_cache

import cv2
import numpy as np


def normalized(features):
    features = np.asarray(features, dtype=np.float64)
    lengths = np.linalg.norm(features, axis=-1, keepdims=True)
    if not np.all(np.isfinite(lengths)) or np.any(lengths == 0):
        raise ValueError("Invalid or zero feature vector")
    return features / lengths


def dino_distance(source_keys, edited_keys):
    if source_keys.shape != edited_keys.shape or source_keys.ndim != 3:
        raise ValueError("Expected corresponding [frames, patches, channels] DINO keys")
    source, edited = normalized(source_keys), normalized(edited_keys)
    gram = lambda features: features @ features.transpose(0, 2, 1)
    return np.sqrt(np.mean((gram(source) - gram(edited)) ** 2, axis=(1, 2))).mean()


def subject_consistency(features, visible):
    if features.ndim != 2 or len(visible) != len(features):
        raise ValueError("Expected one object embedding and visibility flag per frame")
    scores = []
    first = None
    for i, seen in enumerate(visible):
        if not seen:
            first = None
            continue
        if first is None:
            first = i
        else:
            anchor, previous, current = normalized(features[[first, i - 1, i]])
            scores.append(
                (max(0.0, anchor @ current) + max(0.0, previous @ current)) / 2
            )
    return np.mean(scores) if scores else None


def warp_error(edited, flow, eligible):
    if edited.dtype != np.uint8 or edited.ndim != 4 or edited.shape[-1] != 3:
        raise ValueError("Expected an RGB uint8 clip")
    t, h, w, _ = edited.shape
    if flow.shape != (t - 1, h, w, 2) or eligible.shape != (t - 1, h, w):
        raise ValueError(
            "Expected source forward flow and source-defined eligibility per transition"
        )
    y, x = np.indices((h, w), dtype=np.float32)
    errors = []
    for i, field in enumerate(flow.astype(np.float32)):
        xx, yy = x + field[..., 0], y + field[..., 1]
        valid = (
            eligible[i].astype(bool)
            & (xx >= 0)
            & (xx <= w - 1)
            & (yy >= 0)
            & (yy <= h - 1)
        )
        if valid.any():
            warped = cv2.remap(
                edited[i + 1].astype(np.float32), xx, yy, cv2.INTER_LINEAR
            )
            errors.append(np.abs(warped[valid] - edited[i][valid]).mean())
    return np.mean(errors) if errors else None


@lru_cache(maxsize=2)
def perceptual_model(metric):
    if metric == "DreamSim_loc":
        from dreamsim import dreamsim

        return dreamsim(pretrained=True, device="cpu")
    import lpips

    return lpips.LPIPS(net="alex").eval(), None


def locality(source, edited, mask, metric):
    import torch
    from PIL import Image

    if source.shape != edited.shape or mask.shape != source.shape[:3]:
        raise ValueError(
            "Locality requires two aligned RGB clips and one edit envelope per frame"
        )
    if (
        source.dtype != np.uint8
        or edited.dtype != np.uint8
        or not np.isin(mask, [0, 1]).all()
    ):
        raise ValueError("Use uint8 RGB and a binary independently fixed envelope")
    model, preprocess = perceptual_model(metric)
    scores = []
    with torch.inference_mode():
        for x, y, m in zip(source, edited, mask):
            restored = np.where(m[..., None], x, y)
            if preprocess:
                a, b = [preprocess(Image.fromarray(img)) for img in (x, restored)]
            else:
                a, b = [
                    torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float() / 127.5
                    - 1
                    for img in (x, restored)
                ]
            scores.append(model(a, b).item())
    return np.mean(scores)


def clip_metrics(bundle, requested):
    result = {}
    if "source_keys" in bundle:
        result["DINO"] = dino_distance(bundle["source_keys"], bundle["edited_keys"])
    if "object_embeddings" in bundle:
        result["Subject"] = subject_consistency(
            bundle["object_embeddings"], bundle["visible"]
        )
    if "source_flow" in bundle:
        (key,) = set(requested) & {"Warp_c", "Warp_e"}
        result[key] = warp_error(
            bundle["edited"], bundle["source_flow"], bundle["eligible"]
        )
    if "interpolated_middle" in bundle:
        true, predicted = bundle["withheld_middle"], bundle["interpolated_middle"]
        if (
            true.shape != predicted.shape
            or true.dtype != np.uint8
            or predicted.dtype != np.uint8
        ):
            raise ValueError(
                "Use corresponding RGB uint8 withheld frames and interpolation results"
            )
        result["Motion"] = 1 - np.abs(true.astype(float) - predicted).mean() / 255.0
    if "edit_envelope" in bundle:
        (key,) = set(requested) & {"DreamSim_loc", "LPIPS_loc"}
        result[key] = locality(
            bundle["source"], bundle["edited"], bundle["edit_envelope"], key
        )
    if not set(result) <= set(requested):
        raise ValueError("Supplied features are incompatible with the requested task")
    return {key: val for key, val in result.items() if val is not None}
