"""Generate and save answers for both versions of each video question."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from cove.data import asset_root, config, load_pairs, prompt, views
from cove.evaluation.score import parse_answer
from cove.models.checkpoints import download, load_model


def prediction_rows(rows, root, answer, metadata):
    """The answer function sees only the clip path and formatted question."""
    for row in rows:
        for version in ("original", "edited"):
            view = row[version]
            question = view.get("question", row["question"])
            for rotation, options, expected in views(row, version):
                query = {
                    "video": root / "data" / view["clip"],
                    "prompt": prompt(question, options, row["task"]),
                }
                record = {
                    **metadata,
                    "id": row["id"],
                    "dataset": row["dataset"],
                    "task": row["task"],
                    "version": version,
                    "rotation": rotation,
                    "options": options,
                    "question": question,
                    "prompt": query["prompt"],
                    "raw": answer(query),
                    "expected": expected,
                    "original_answer": row["original"]["answer"],
                    "clip": view["clip"],
                    "edit": row["edit"],
                }
                record["predicted"] = parse_answer(record)
                yield record


def write_predictions(output, predictions):
    """Publish a complete JSONL in one step, preserving any concurrent output."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "predictions.jsonl"
        with staged.open("w", encoding="utf-8") as stream:
            for record in predictions:
                stream.write(json.dumps(record) + "\n")
        output.hardlink_to(staged)


def predict(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)

    import torch
    from peft import PeftModel

    from cove.models.inputs import prepare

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

    def answer(query):
        inputs = prepare(processor, spec["family"], query, settings).to(model.device)
        generated = model.generate(
            **inputs,
            max_new_tokens=settings["max_new_tokens"],
            do_sample=False,
        )
        return processor.tokenizer.decode(
            generated[0, inputs.input_ids.shape[-1] :],
            skip_special_tokens=True,
        )

    metadata = {
        "model": args.model,
        "revision": spec["revision"],
        "condition": condition,
        "epoch": epoch,
        "checkpoint": args.checkpoint,
        "method": method,
        "protocol": args.protocol,
    }
    with torch.inference_mode():
        write_predictions(output, prediction_rows(rows, root, answer, metadata))
