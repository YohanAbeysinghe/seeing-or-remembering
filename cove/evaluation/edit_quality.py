"""Aggregate raw editing-quality observations (Supplement E.2, Table 12)."""

import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


METRICS = {
    "replace_text": ("SeqAcc", "Warp_c", "CD-FVD", "DreamSim_loc"),
    "recolor_object": ("DINO", "Warp_e", "CD-FVD", "LPIPS_loc"),
    "add_object": ("Subject", "CD-FVD", "LPIPS_loc"),
    "remove_object": ("Motion", "CD-FVD", "LPIPS_loc"),
    "change_material": ("Motion", "CD-FVD", "LPIPS_loc"),
}
BASELINES = {
    "replace_text": ("Qwen-Image-Edit", "TextCtrl", "Aurora"),
    "recolor_object": ("Qwen-Image-Edit", "TokenFlow", "Aurora"),
    "add_object": ("Qwen-Image-Edit", "Wan2.1-VACE-14B", "Aurora"),
    "remove_object": ("Qwen-Image-Edit", "ProPainter", "SVOR"),
    "change_material": ("Qwen-Image-Edit", "AnyV2V", "Aurora"),
}


def seq_accuracy(frames, target):
    def norm(value):
        return "".join(
            c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum()
        )

    needle = norm(target)
    if not needle:
        raise ValueError("Empty normalized text target")
    supported = [f for f in frames if f["source_detectable"]]
    if supported:
        return np.mean([needle in norm(f["edited_ocr"]) for f in supported])
    return None


def frechet(reference, edited):
    a, b = np.asarray(reference, dtype=float), np.asarray(edited, dtype=float)
    if (
        min(len(a), len(b)) < 2
        or a.ndim != 2
        or b.ndim != 2
        or a.shape[1] != b.shape[1]
    ):
        raise ValueError(
            "Need two compatible feature distributions with at least two clips each"
        )
    ca, cb = (
        np.atleast_2d(np.cov(a, rowvar=False)),
        np.atleast_2d(np.cov(b, rowvar=False)),
    )
    values, vectors = np.linalg.eigh(ca)
    root = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
    product = root @ cb @ root
    trace = np.sqrt(np.maximum(np.linalg.eigvalsh((product + product.T) / 2), 0)).sum()
    return max(
        0.0,
        float(
            ((a.mean(0) - b.mean(0)) ** 2).sum()
            + np.trace(ca)
            + np.trace(cb)
            - 2 * trace
        ),
    )


def quality(args):
    path = Path(args.manifest)
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row["cohort"] != "raw" or not row.get("measurement_source"):
                raise ValueError(
                    "Need raw-cohort measurements with extractor/run provenance"
                )
            groups[row["task"], row["editor"]].append(row)
    result = []
    for (task, editor), rows in groups.items():
        if len({(r["dataset"], r["id"]) for r in rows}) != len(rows):
            raise ValueError("Duplicate clip in editor cohort")
        values = defaultdict(list)
        features = []
        for r in rows:
            observations = dict(r.get("metrics", {}))
            if "feature_bundle" in r:
                from cove.evaluation.quality_features import clip_metrics

                with np.load(
                    path.parent / r["feature_bundle"], allow_pickle=False
                ) as bundle:
                    computed = clip_metrics(bundle, METRICS[task])
                if computed.keys() & observations.keys():
                    raise ValueError("Duplicate clip metric")
                observations.update(computed)
            for metric, score in observations.items():
                if (
                    metric not in METRICS[task]
                    or metric in ("CD-FVD", "SeqAcc")
                    or not np.isfinite(score)
                ):
                    raise ValueError(f"Invalid clip score {metric}")
                values[metric].append(score)
            if "ocr_frames" in r:
                v = seq_accuracy(r["ocr_frames"], r["target"])
                if v is not None:
                    values["SeqAcc"].append(v)
            if "cd_features" in r:
                features.append(
                    np.load(path.parent / r["cd_features"], allow_pickle=False)
                )
        metrics = {
            k: {"mean": float(np.mean(v)), "n": len(v)} for k, v in values.items()
        }
        if features and len(features) == len(rows):
            refs = {r["cd_reference_features"] for r in rows}
            if len(refs) != 1:
                raise ValueError("Specify one common CD-FVD reference distribution")
            metrics["CD-FVD"] = {
                "value": frechet(
                    np.load(path.parent / refs.pop(), allow_pickle=False), features
                ),
                "n": len(features),
            }
        result.append(
            {
                "task": task,
                "datasets": dict(Counter(r["dataset"] for r in rows)),
                "editor": editor,
                "baselines": BASELINES[task],
                "clips": len(rows),
                "measured": metrics,
                "missing": [m for m in METRICS[task] if m not in metrics],
            }
        )
    if not result:
        raise ValueError("Empty editing-quality manifest")
    print(json.dumps(result, indent=2))
