import json
import os
import subprocess
import sys

from cove.data import asset_root, config, load_pairs, records
from cove.training.exposure import exposure_data, training_examples


def experiment(args):
    root = asset_root(args)
    protocol = config("experiments/" + args.experiment)
    settings = config("experiments/paper")
    for value, key in [
        (args.model, "models"),
        (args.method, "methods"),
        (args.condition, "conditions"),
    ]:
        if value not in protocol[key]:
            raise ValueError(f"{value} is outside the {args.experiment} {key}")
    rows = load_pairs(args.pairs, root)
    if any(r.get("cohort") == "raw" for r in rows):
        raise ValueError("The exposure experiment requires QA-selected pairs")
    if len({r["task"] for r in rows}) != 1 or rows[0]["task"] not in protocol["tasks"]:
        raise ValueError("Select one task covered by this experiment")
    if args.experiment == "exposure" and len({r["dataset"] for r in rows}) != 1:
        raise ValueError(
            "Exposure ablations train separately for each task–dataset pair"
        )
    _, alternatives, evaluation = exposure_data(args, rows, require_full_cohort=True)
    training_examples(rows, root, args.condition, alternatives, evaluation)
    run = root / "runs" / args.run
    if run.name != args.run or args.run in ("", ".", ".."):
        raise ValueError("Use a single run name")
    if run.exists() and not args.resume:
        raise FileExistsError(run)
    env = dict(os.environ, COVE_ROOT=str(root))
    base = [sys.executable, "-m", "cove.cli"]
    common = ["--model", args.model, "--pairs", str(args.pairs), "--protocol", "paper"]
    download = [*base, "download", "--model", args.model]
    if args.offline:
        download.append("--offline")
    subprocess.run(download, env=env, check=True)
    launcher = (
        base
        if args.shard_model
        else [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={settings['workers']}",
            "--module",
            "--",
            "cove.cli",
        ]
    )
    train = [
        *launcher,
        "train",
        *common,
        "--offline",
        "--run",
        args.run,
        "--condition",
        args.condition,
        "--method",
        args.method,
    ]
    if args.shard_model:
        train.append("--shard-model")
    if args.alternatives:
        train.extend(["--alternatives", str(args.alternatives)])
    if args.evaluation_cohort:
        train.extend(["--evaluation-cohort", str(args.evaluation_cohort)])
    if args.resume:
        train.append("--resume")
    subprocess.run(train, env=env, check=True)
    checkpoints = {0: "release"}
    for path in run.glob("checkpoint-*/cove.json"):
        info = json.loads(path.read_text())
        epoch = float(info["epoch"])
        if epoch.is_integer():
            checkpoints[int(epoch)] = str(path.parent)
    revision = config("models/" + args.model)["revision"]
    for epoch in protocol["epochs"]:
        if epoch not in checkpoints:
            raise ValueError(
                f"Expected a completed checkpoint for epoch {epoch} in {run}"
            )
        output = run / f"epoch-{epoch}.jsonl"
        if args.resume and output.exists():
            from cove.evaluation.paper_tables import scored_rows

            previous = records(output)
            expected = {
                "checkpoint": checkpoints[epoch],
                "model": args.model,
                "revision": revision,
                "protocol": "paper",
                "method": args.method if epoch else "release",
                "condition": args.condition if epoch else "release",
                "epoch": epoch,
            }
            if previous and all(
                all(r.get(k) == v for k, v in expected.items()) for r in previous
            ):
                scored_rows(previous, {r["id"]: r for r in rows})
                continue
            raise ValueError(f"Inspect incompatible partial predictions in {output}")
        subprocess.run(
            [
                *base,
                "predict",
                *common,
                "--distribute",
                "--offline",
                "--checkpoint",
                checkpoints[epoch],
                "--output",
                str(output),
            ],
            env=env,
            check=True,
        )
