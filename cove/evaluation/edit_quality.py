"""Aggregate raw editing-quality observations for Table 4."""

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
ABLATIONS = {
    "replace_text": ("w/o OCR", "w/o anchor mask", "w/o patch transfer"),
    "recolor_object": ("w/o LocateAnything", "w/o SAM3", "w/o Omnimatte"),
    "add_object": ("w/o SAM3 seg.", "w/o DepthAny. V2", "w/o optical flow"),
    "remove_object": ("w/o LocateAnything", "w/o SAM3", "w/o Omnimatte"),
    "change_material": ("w/o LocateAnything", "w/o SAM3", "w/o Omnimatte"),
}
RAW_COUNTS = {
    "replace_text": {"ViTeX-Bench": 157, "NewsVideoQA": 75},
    "recolor_object": {"CoVE": 441},
    "add_object": {"MVBench": 213},
    "remove_object": {"CoVE": 364},
    "change_material": {"FiVE": 100},
}


def normalize_ocr(value):
    return "".join(
        c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum()
    )


def seq_accuracy(frames, target):
    needle = normalize_ocr(target)
    if not needle:
        raise ValueError("Empty normalized text target")
    supported = [f for f in frames if f["source_detectable"]]
    if supported:
        return np.mean([needle in normalize_ocr(f["edited_ocr"]) for f in supported])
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
        np.atleast_2d(np.cov(a, rowvar=False, ddof=0)),
        np.atleast_2d(np.cov(b, rowvar=False, ddof=0)),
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
    paper = getattr(args, "paper", False)
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            if row["cohort"] != "raw" or not row.get("measurement_source"):
                raise ValueError(
                    "Need raw-cohort measurements with extractor/run provenance"
                )
            groups[row["task"], row["editor"]].append(row)
    if paper:
        expected = {
            (task, editor)
            for task in METRICS
            for editor in ("CoVE", *BASELINES[task], *ABLATIONS[task])
        }
        if groups.keys() != expected:
            raise ValueError(f"Table 4 editor groups differ: {sorted(groups.keys() ^ expected)}")
        references = defaultdict(set)
        for (task, editor), rows in groups.items():
            counts = Counter(row["dataset"] for row in rows)
            ids = {(row["dataset"], row["id"]) for row in rows}
            reference = {(row["dataset"], row["id"]) for row in groups[task, "CoVE"]}
            if counts != RAW_COUNTS[task] or ids != reference:
                raise ValueError(f"{task} {editor}: expected the same complete Table 4 raw cohort as CoVE")
            references[task].update(row.get("cd_reference_features") for row in rows)
        if any(len(refs) != 1 or None in refs for refs in references.values()):
            raise ValueError("Table 4 uses one shared CD-FVD reference distribution per task")
    result = []
    for (task, editor), rows in groups.items():
        if len({(r["dataset"], r["id"]) for r in rows}) != len(rows):
            raise ValueError("Duplicate clip in editor cohort")
        values = defaultdict(list)
        features = []
        seq_frames = 0
        seq_clips = 0
        seq_correct = 0.0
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
            if "edit_envelope_clip" in r:
                from cove.evaluation.quality_features import metrics_from_clips

                computed = metrics_from_clips(path.parent, r, METRICS[task])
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
            ocr_frames = r.get("ocr_frames")
            if "ocr_model_directory" in r:
                if ocr_frames is not None:
                    raise ValueError("Duplicate clip OCR measurements")
                from cove.evaluation.quality_features import clip_ocr

                ocr_frames = clip_ocr(path.parent, r)
            if ocr_frames is not None:
                if "SeqAcc" not in METRICS[task]:
                    raise ValueError("SeqAcc is a text replacement metric")
                v = seq_accuracy(ocr_frames, r["target"])
                if v is not None:
                    eligible = sum(bool(frame["source_detectable"]) for frame in ocr_frames)
                    seq_frames += eligible
                    seq_clips += 1
                    seq_correct += v * eligible
            if "cd_features" in r:
                features.append(
                    np.load(path.parent / r["cd_features"], allow_pickle=False)
                )
            elif "cd_frames" in r:
                from cove.evaluation.quality_features import cd_feature

                features.append(cd_feature(path.parent, r))
        metrics = {
            k: {"mean": float(np.mean(v)), "n": len(v)} for k, v in values.items()
        }
        if seq_frames:
            metrics["SeqAcc"] = {"mean": seq_correct / seq_frames, "n": seq_clips, "frames": seq_frames}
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
        missing = [m for m in METRICS[task] if m not in metrics]
        if paper and missing:
            raise ValueError(f"{task} {editor}: missing Table 4 metrics {missing}")
        result.append(
            {
                "task": task,
                "datasets": dict(Counter(r["dataset"] for r in rows)),
                "editor": editor,
                "baselines": BASELINES[task],
                "clips": len(rows),
                "measured": metrics,
                "missing": missing,
            }
        )
    if not result:
        raise ValueError("Empty editing-quality manifest")
    print(json.dumps(result, indent=2))
