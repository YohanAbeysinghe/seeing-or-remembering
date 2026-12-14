import json
from argparse import Namespace
from pathlib import Path

import pytest

from cove.data import config, records
from cove.demo import demo
from cove.evaluation.paper_tables import build_tables
from cove.evaluation.predict import write_predictions
from cove.training import experiment


def test_main_runs_requested_epochs_and_reuses_verified_predictions(
    tmp_path, monkeypatch
):
    pairs = demo(tmp_path)
    args = Namespace(
        root=tmp_path,
        pairs=pairs,
        experiment="main",
        model="qwen3.5-9b",
        method="lora",
        condition="video_eval_qa",
        run="test",
        offline=True,
        alternatives=None,
        evaluation_cohort=None,
        resume=False,
        shard_model=False,
    )
    run = tmp_path / "runs" / args.run
    epochs = config("experiments/main")["epochs"]
    revision = config("models/" + args.model)["revision"]
    generated = []

    def launch(command, *, env, check):
        # Exercise the experiment launcher on CPU using the demo's real answers.
        assert check and env["COVE_ROOT"] == str(tmp_path)
        assert "--offline" in command
        if "download" in command:
            return
        if "train" in command:
            workers = config("experiments/paper")["workers"]
            assert f"--nproc-per-node={workers}" in command
            if args.resume:
                assert "--resume" in command
                return
            for epoch in epochs[1:]:
                folder = run / f"checkpoint-{epoch}"
                folder.mkdir(parents=True)
                (folder / "cove.json").write_text(json.dumps({"epoch": epoch}))
            return
        assert "predict" in command
        checkpoint = command[command.index("--checkpoint") + 1]
        output = Path(command[command.index("--output") + 1])
        epoch = 0 if checkpoint == "release" else int(checkpoint.rsplit("-", 1)[1])
        generated.append(epoch)
        assert output == run / f"epoch-{epoch}.jsonl"
        rows = records(pairs.parent / "predictions.jsonl")
        for row in rows:
            row.update(
                model=args.model,
                revision=revision,
                protocol="paper",
                epoch=epoch,
                checkpoint=checkpoint,
                method=args.method if epoch else "release",
                condition=args.condition if epoch else "release",
            )
        write_predictions(output, rows)

    monkeypatch.setattr(experiment.subprocess, "run", launch)
    experiment.experiment(args)
    assert generated == epochs
    result = build_tables(run.glob("epoch-*.jsonl"), pairs)
    assert sorted(entry["epoch"] for entry in result["fixed_epochs"]) == epochs

    args.resume = True
    generated.clear()
    (run / "epoch-10.jsonl").unlink()
    experiment.experiment(args)
    assert generated == [10]
    release = run / "epoch-0.jsonl"
    release.write_text(release.read_text().replace(revision, "other-revision"))
    with pytest.raises(ValueError, match="incompatible"):
        experiment.experiment(args)
