import json
from pathlib import Path

from cove.data import asset_root, config, load_pairs, prompt, views
from cove.models.checkpoints import download, load_model
from cove.models.inputs import prepare


def predict(args):
    import torch
    from peft import PeftModel

    root = asset_root(args)
    spec = config("models/" + args.model)
    rows = load_pairs(args.pairs, root)
    settings = config("experiments/" + args.protocol)
    base = download(spec, root, args.offline)
    condition, epoch, method = "release", 0, "release"
    path = base
    adapter = None
    if args.checkpoint != "release":
        path = Path(args.checkpoint)
        info = json.loads((path / "cove.json").read_text())
        if info["model"] != spec or info["settings"] != settings:
            raise ValueError("Checkpoint model or protocol differs from evaluation")
        condition, epoch, method = info["condition"], info["epoch"], info["method"]
        if method == "lora":
            adapter, path = path, base
    model, processor = load_model(
        spec, path, "balanced" if args.distribute else None, base
    )
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    model.config.use_cache = True
    model.eval()
    if not args.distribute:
        model.to("cuda")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream, torch.inference_mode():
        for row in rows:
            for version in ("original", "edited"):
                view = row[version]
                for rotation, options, expected in views(row, version):
                    query = {
                        "video": root / "data" / view["clip"],
                        "prompt": prompt(
                            view.get("question", row["question"]), options, row["task"]
                        ),
                    }
                    inputs = prepare(processor, spec["family"], query, settings).to(
                        model.device
                    )
                    generated = model.generate(
                        **inputs,
                        max_new_tokens=settings["max_new_tokens"],
                        do_sample=False,
                    )
                    raw = processor.tokenizer.decode(
                        generated[0, inputs.input_ids.shape[-1] :],
                        skip_special_tokens=True,
                    )
                    record = {
                        "id": row["id"],
                        "dataset": row["dataset"],
                        "task": row["task"],
                        "model": args.model,
                        "revision": spec["revision"],
                        "condition": condition,
                        "epoch": epoch,
                        "checkpoint": args.checkpoint,
                        "method": method,
                        "protocol": args.protocol,
                        "version": version,
                        "rotation": rotation,
                        "options": options,
                        "question": view.get("question", row["question"]),
                        "prompt": query["prompt"],
                        "raw": raw,
                        "expected": expected,
                        "original_answer": row["original"]["answer"],
                        "clip": view["clip"],
                        "edit": row["edit"],
                    }
                    from cove.evaluation.score import parse_answer

                    record["predicted"] = parse_answer(record)
                    stream.write(json.dumps(record) + "\n")
                    stream.flush()
