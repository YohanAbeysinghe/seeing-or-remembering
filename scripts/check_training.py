"""Audit saved one-step video pilots on CPU, including the reloaded predictions."""

import argparse
import json
import math
from pathlib import Path

from safetensors import safe_open

from cove.data import file_hash, records
from cove.evaluation.paper_tables import scored_rows
from cove.models.checkpoints import download


# Stable suffixes across release and native Transformers checkpoint key prefixes.
FULL_WEIGHTS = {
    "qwen": (
        "layers.0.linear_attn.in_proj_qkv",
        "visual.patch_embed.proj",
        "visual.merger.linear_fc1",
    ),
    "internvl": (
        "layers.0.self_attn.q_proj",
        "embeddings.patch_embeddings.projection",
        "multi_modal_projector.linear_1",
    ),
    "molmo": (
        "blocks.0.self_attn.att_proj",
        "image_vit.patch_embedding",
        "image_projector.w1",
    ),
}


def weight_rows(directory, suffix):
    index = directory / "model.safetensors.index.json"
    if index.exists():
        mapping = json.loads(index.read_text())["weight_map"]
    else:
        name = "model.safetensors"
        with safe_open(directory / name, framework="pt") as weights:
            mapping = dict.fromkeys(weights.keys(), name)
    keys = [k for k in mapping if k.endswith(suffix + ".weight")]
    if len(keys) != 1:
        raise ValueError(f"Expected one {suffix} in {directory}, found {keys}")
    key = keys[0]
    with safe_open(directory / mapping[key], framework="pt") as weights:
        return weights.get_slice(key)[:32]


def audit(root, run, pairs):
    info = json.loads((run / "run.json").read_text())
    params = json.loads((run / "parameters.json").read_text())
    ckpt = run / "checkpoint-1"
    saved = json.loads((ckpt / "cove.json").read_text())
    if (
        any(saved.get(k) != v for k, v in info.items())
        or info["settings"]["name"] != "pilot"
        or saved["step"] != 1
        or info["pairs_sha256"] != file_hash(pairs)
    ):
        raise ValueError(f"Incompatible pilot, checkpoint or paired cohort in {run}")
    spec = info["model"]
    delta = saved["tracked_max_abs_change"]
    changes = {}
    if info["method"] == "lora":
        adapter = json.loads((ckpt / "adapter_config.json").read_text())
        if (
            adapter["base_model_name_or_path"],
            adapter["revision"],
            adapter["r"],
            adapter["lora_alpha"],
            adapter["lora_dropout"],
        ) != (spec["id"], spec["revision"], 16, 32, 0.05):
            raise ValueError(f"Unexpected adapter identity or settings in {ckpt}")
        key = params["tracked_parameter"].replace(".default.weight", ".weight")
        with safe_open(ckpt / "adapter_model.safetensors", framework="pt") as weights:
            keys = weights.keys()
            count = sum(math.prod(weights.get_slice(k).get_shape()) for k in keys)
            if count != params["trainable"] or any(
                not k.endswith((".lora_A.weight", ".lora_B.weight")) for k in keys
            ):
                raise ValueError(
                    f"Saved adapter tensors disagree with trainable parameters in {run}"
                )
            # LoRA B starts at zero in the configured PEFT initializer.
            changes["adapter"] = (
                weights.get_tensor(key).flatten()[:65536].float().abs().max().item()
            )
        if changes["adapter"] != delta:
            raise ValueError(
                f"Saved adapter differs from the tensor measured at training in {run}"
            )
    else:
        if params["trainable"] != params["total"]:
            raise ValueError(
                f"Some model parameters were frozen during full tuning in {run}"
            )
        base = download(spec, root, offline=True)
        for group, suffix in zip(
            ("language", "vision", "projector"), FULL_WEIGHTS[spec["family"]]
        ):
            trained = weight_rows(ckpt, suffix)
            original = weight_rows(base, suffix).to(trained.dtype)
            changes[group] = (trained.float() - original.float()).abs().max().item()
    if not all(math.isfinite(x) and x > 0 for x in [delta, *changes.values()]):
        raise ValueError(
            f"Missing measurable weight update in {run}: {changes}, tracked={delta}"
        )
    cohort = {r["id"]: r for r in records(pairs)}
    blank_answers = {}
    for checkpoint, method, condition, epoch in [
        ("release", "release", "release", 0),
        (str(ckpt), info["method"], info["condition"], saved["epoch"]),
    ]:
        rows = records(run / (Path(checkpoint).name + ".jsonl"))
        scored_rows(rows, cohort)
        if not rows or any(
            (
                r["checkpoint"],
                r["method"],
                r["condition"],
                r["epoch"],
                r["revision"],
                r["protocol"],
            )
            != (checkpoint, method, condition, epoch, spec["revision"], "pilot")
            or not isinstance(r["raw"], str)
            for r in rows
        ):
            raise ValueError(f"Missing or inconsistent predictions for {checkpoint}")
        blank_answers[Path(checkpoint).name] = sum(not r["raw"].strip() for r in rows)
    return {
        "run": run.name,
        "model": spec["id"],
        "method": info["method"],
        "trainable": params["trainable"],
        "pairs": len(cohort),
        "weight_changes": changes,
        "blank_answers": blank_answers,
        "peak_allocated_GiB": [
            round(n / 2**30, 2) for n in saved["gpu_peak_allocated_bytes"].values()
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("runs", nargs="+", help="Run names under ROOT/runs")
    args = parser.parse_args()
    for name in args.runs:
        print(
            json.dumps(
                audit(args.root, args.root.resolve() / "runs" / name, args.pairs)
            )
        )
