"""Check the language adapter target shapes against each pinned release index."""

import argparse
import json
from pathlib import Path

from safetensors import safe_open

from cove.data import config
from cove.models.checkpoints import download


def analyze(name, root):
    spec = config("models/" + name)
    release = download(spec, root, True)
    mapping = json.loads((release / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    from cove.models.checkpoints import projection_name

    selected = [
        (k, shard)
        for k, shard in mapping.items()
        if k.endswith(".weight")
        and projection_name(k.removesuffix(".weight"), spec["family"])
    ]
    total = 0
    for shard in sorted({s for _, s in selected}):
        with safe_open(str(release / shard), framework="numpy") as f:
            for key, s in selected:
                if s == shard:
                    outputs, inputs = f.get_slice(key).get_shape()
                    total += 16 * (inputs + outputs)
    if not total:
        raise ValueError(f"No attention projections for {name}")
    print(
        json.dumps(
            {
                "model": name,
                "revision": spec["revision"],
                "shards": len(set(mapping.values())),
                "weight_bytes": spec["weight_bytes"],
                "target_layers": len(selected),
                "lora_trainable": total,
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("models", nargs="+")
    args = p.parse_args()
    for model in args.models:
        analyze(model, args.root)
