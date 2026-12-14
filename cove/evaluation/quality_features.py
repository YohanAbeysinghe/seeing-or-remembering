"""Table 12 metrics on aligned, independently defined crops and extractor outputs."""

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from cove.video import reader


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

    def gram(features):
        return features @ features.transpose(0, 2, 1)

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


def indexed_frames(path, indices):
    if not indices or any(type(index) is not int or index < 0 for index in indices):
        raise ValueError("Use nonnegative frame indices")
    frames = []
    with reader(path) as cap:
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            success, frame = cap.read()
            if not success:
                raise ValueError(f"Cannot decode frame {index} of {path}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return np.stack(frames)


@lru_cache(maxsize=2)
def raft_model(path, device):
    import torch
    from torchvision.models.optical_flow import raft_large

    model = raft_large(weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().to(device)


def source_flow(frames, path, device):
    import torch
    import torch.nn.functional as F

    model = raft_model(path, device)
    height, width = frames.shape[1:3]
    pad_h = max(128, (height + 7) // 8 * 8) - height
    pad_w = max(128, (width + 7) // 8 * 8) - width
    flows = []
    with torch.inference_mode():
        for first, second in zip(frames, frames[1:]):
            pair = torch.from_numpy(np.stack([first, second])).permute(0, 3, 1, 2)
            pair = pair.to(device=device, dtype=torch.float32) / 127.5 - 1
            pair = F.pad(pair, (0, pad_w, 0, pad_h), mode="replicate")
            flow = model(pair[:1], pair[1:])[-1][0, :, :height, :width]
            flows.append(flow.permute(1, 2, 0).cpu().numpy())
    return np.stack(flows)


@lru_cache(maxsize=2)
def dino_model(repo, name, checkpoint, device):
    import torch

    model = torch.hub.load(repo, name, source="local", pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval().to(device)


def dino_features(frames, model, device, keys):
    import torch

    images = torch.from_numpy(np.stack([cv2.resize(frame, (224, 224)) for frame in frames]))
    images = images.to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255
    shift = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    scale = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    with torch.inference_mode():
        inputs = (images - shift) / scale
        if not keys:
            return model(inputs).cpu().numpy()
        tokens = model.prepare_tokens(inputs)
        for block in model.blocks[:-1]:
            tokens = block(tokens)
        block = model.blocks[-1]
        _, key, _ = block.attn.qkv(block.norm1(tokens)).chunk(3, dim=-1)
        return key[:, 1:].cpu().numpy()


@lru_cache(maxsize=2)
def motion_model(config, weights, device):
    from vbench.motion_smoothness import MotionSmoothness

    return MotionSmoothness(config, weights, device)


def motion_score(frames, config, weights, device):
    model = motion_model(config, weights, device)
    with TemporaryDirectory(prefix="cove-motion-") as name:
        path = Path(name)
        for index, frame in enumerate(frames):
            if not cv2.imwrite(str(path / f"{index:06d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Could not write motion frame {index}")
        return model.motion_score(str(path))


def metrics_from_clips(base, row, requested):
    original = indexed_frames(base / row["source_clip"], row["source_frames"])
    edited = indexed_frames(base / row["edited_clip"], row.get("edited_frames", row["source_frames"]))
    masks = indexed_frames(base / row["edit_envelope_clip"], row["source_frames"])
    masks = masks[..., 0] > 127
    (locality_metric,) = set(requested) & {"DreamSim_loc", "LPIPS_loc"}
    observations = {locality_metric: locality(original, edited, masks, locality_metric)}
    if not masks.any():
        raise ValueError("The quality edit envelope is empty on all selected frames")
    x, y, width, height = cv2.boundingRect(masks.any(axis=0).astype(np.uint8))
    region = np.s_[:, y:y + height, x:x + width]
    device = row.get("device", "cpu")
    if "raft_checkpoint" in row and len(original) >= 2:
        (metric,) = set(requested) & {"Warp_c", "Warp_e"}
        checkpoint = str((base / row["raft_checkpoint"]).resolve(strict=True))
        flow = source_flow(original, checkpoint, device)[region]
        eligibility = np.ones(flow.shape[:3], dtype=bool)
        observations[metric] = warp_error(edited[region], flow, eligibility)
    if "dino_checkpoint" in row:
        (metric,) = set(requested) & {"DINO", "Subject"}
        checkpoint = str((base / row["dino_checkpoint"]).resolve(strict=True))
        repo = str((base / row["dino_repo"]).resolve(strict=True))
        model = dino_model(repo, row.get("dino_arch", "dino_vitb16"), checkpoint, device)
        visible = masks.any(axis=(1, 2))
        if metric == "DINO":
            a = dino_features(original[region][visible], model, device, keys=True)
            b = dino_features(edited[region][visible], model, device, keys=True)
            observations[metric] = dino_distance(a, b)
        else:
            masked = np.where(masks[..., None], edited, 0)
            features = dino_features(masked[region], model, device, keys=False)
            observations[metric] = subject_consistency(features, visible)
    if "amt_checkpoint" in row and len(edited) >= 3:
        config = str((base / row["amt_config"]).resolve(strict=True))
        weights = str((base / row["amt_checkpoint"]).resolve(strict=True))
        observations["Motion"] = motion_score(edited[region], config, weights, device)
    return {metric: score for metric, score in observations.items() if score is not None}


@lru_cache(maxsize=2)
def ocr_model(directory, name):
    from paddleocr import TextRecognition

    return TextRecognition(model_name=name, model_dir=directory, device="cpu")


def clip_ocr(base, row):
    from cove.evaluation.edit_quality import normalize_ocr

    indices = row["source_frames"]
    original = indexed_frames(base / row["source_clip"], indices)
    edited = indexed_frames(base / row["edited_clip"], row.get("edited_frames", indices))
    if original.shape != edited.shape or len(row["ocr_boxes"]) != len(original):
        raise ValueError("Text OCR requires aligned clips and one source text box per frame")
    directory = str((base / row["ocr_model_directory"]).resolve(strict=True))
    model = ocr_model(directory, row["ocr_model_name"])
    source_text = normalize_ocr(row["source_text"])
    if not source_text:
        raise ValueError("Text OCR requires a nonempty source string")
    height, width = original.shape[1:3]
    readings = []
    for box, source, candidate in zip(row["ocr_boxes"], original, edited):
        if box is None:
            readings.append({"source_detectable": False, "edited_ocr": ""})
            continue
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"Invalid OCR box: {box}")
        crops = [cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_RGB2BGR) for img in (source, candidate)]
        source_reading, edited_reading = (result["rec_text"] for result in model.predict(crops, batch_size=2))
        readings.append({
            "source_detectable": source_text in normalize_ocr(source_reading),
            "edited_ocr": edited_reading,
        })
    return readings


@lru_cache(maxsize=2)
def cd_model(checkpoint, device):
    from cdfvd import fvd

    return fvd.cdfvd("videomae", ckpt_path=checkpoint, n_fake=1, compute_feats=True, device=device)


def cd_feature(base, row):
    from cdfvd.utils.metric_utils import FeatureStats

    frames = indexed_frames(base / row["edited_clip"], row["cd_frames"])
    if len(frames) != 16:
        raise ValueError("CD-FVD VideoMAE requires 16 explicitly selected frames")
    checkpoint = str((base / row["cd_checkpoint"]).resolve(strict=True))
    model = cd_model(checkpoint, row.get("cd_device", "cpu"))
    stats = FeatureStats(max_items=1, capture_all=True)
    model.feature_fn(stats, model.model, frames[None], device=model.device, model_dtype=model.model_dtype)
    return stats.get_all()[0]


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
