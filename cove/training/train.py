import hashlib
import json
import platform
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from cove.data import asset_root, config, file_hash, load_pairs
from cove.models.checkpoints import attention_projections, download, load_model
from cove.models.inputs import prepare
from cove.training.exposure import exposure_data, training_examples


def software_versions():
    packages = {}
    for name in (
        "torch",
        "torchvision",
        "transformers",
        "peft",
        "accelerate",
        "numpy",
        "opencv-python-headless",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    return packages


def train(args):
    import fcntl

    import torch
    from accelerate import PartialState
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    state = PartialState()
    root = asset_root(args)
    settings = config("experiments/" + args.protocol)
    spec = config("models/" + args.model)
    accumulate = settings["accumulate"]
    if args.shard_model:
        if state.num_processes != 1 or torch.cuda.device_count() < 2:
            raise ValueError(
                "--shard-model requires one process with two or more visible GPUs"
            )
        accumulate *= settings["workers"]
    elif state.num_processes != settings["workers"]:
        raise ValueError(
            f"{args.protocol} requires {settings['workers']} data-parallel workers"
        )
    if args.weights_only and args.resume:
        raise ValueError("Weights-only checkpoints cannot resume optimizer state")
    rows = load_pairs(args.pairs, root)
    if args.protocol == "paper" and any(r.get("cohort") == "raw" for r in rows):
        raise ValueError("Paper training requires QA-selected pairs")
    if len({r["task"] for r in rows}) != 1:
        raise ValueError("Supply one task cohort per training run (Supplement B.3)")
    if args.condition != "video_eval_qa" and spec["family"] != "qwen":
        raise ValueError("Exposure ablations use the two Qwen sizes")
    if (
        args.protocol == "paper"
        and args.condition != "video_eval_qa"
        and len({r["dataset"] for r in rows}) != 1
    ):
        raise ValueError(
            "Exposure ablations train separately for each task–dataset pair"
        )
    if args.method == "full" and args.model not in {
        "qwen3.5-9b",
        "internvl3.5-8b",
        "molmo2-8b",
    }:
        raise ValueError("The full tuning comparison covers the three smaller releases")
    pool, alternatives, evaluation = exposure_data(
        args, rows, require_full_cohort=args.protocol == "paper"
    )
    examples = training_examples(rows, root, args.condition, alternatives, evaluation)
    run = root / "runs" / args.run
    if not args.run or Path(args.run).name != args.run or args.run in (".", ".."):
        raise ValueError("Use a single run name")
    clips = {
        str(
            p.relative_to(root / "data") if p.is_relative_to(root / "data") else p
        ): file_hash(p)
        for p in {ex["video"] for ex in examples if ex["video"] is not None}
    }
    signature = {
        "model": spec,
        "condition": args.condition,
        "method": args.method,
        "settings": settings,
        "training_format": 1,
        "source_hashes": clips,
        "pairs_sha256": file_hash(Path(args.pairs)),
        "alternatives_sha256": hashlib.sha256(
            json.dumps(pool, sort_keys=True).encode()
        ).hexdigest(),
    }
    if args.shard_model:
        signature["model_parallel_gpus"] = torch.cuda.device_count()
    if evaluation is not None:
        signature["evaluation_cohort_sha256"] = file_hash(Path(args.evaluation_cohort))
    if args.weights_only:
        signature["weights_only"] = True
    with ExitStack() as stack:
        if state.is_main_process:
            run.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context((run / ".lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = run / "run.json"
            if manifest.exists():
                if not args.resume or json.loads(manifest.read_text()) != signature:
                    raise ValueError(
                        "Run exists. Resume its exact configuration or use a new run name"
                    )
            elif args.resume or any(p.name != ".lock" for p in run.iterdir()):
                raise ValueError("Missing compatible run manifest")
            else:
                manifest.write_text(json.dumps(signature, indent=2))
        state.wait_for_everyone()
        resume = None
        if args.resume:
            checkpoints = [
                p for p in run.glob("checkpoint-*") if (p / "cove.json").is_file()
            ]
            if not checkpoints:
                raise ValueError("No completed checkpoint available for resume")
            resume = str(max(checkpoints, key=lambda p: int(p.name.split("-")[-1])))
            saved = json.loads((Path(resume) / "cove.json").read_text())
            if any(saved.get(key) != value for key, value in signature.items()):
                raise ValueError("Checkpoint and run manifests disagree")
            for filename in ("trainer_state.json", "optimizer.pt", "scheduler.pt"):
                if not (Path(resume) / filename).is_file():
                    raise ValueError(f"Missing training state {filename} in {resume}")
        set_seed(settings["seed"])
        base = download(spec, root, args.offline)
        model, processor = load_model(
            spec, base, "balanced" if args.shard_model else None
        )
        if args.shard_model:
            devices = set(model.hf_device_map.values())
            if len(devices) < 2 or devices.intersection({"cpu", "disk"}):
                raise ValueError(
                    f"Training needs a GPU-only model split, got {devices}"
                )
        targets = []
        if args.method == "lora":
            targets = attention_projections(model, spec["family"])
            model = get_peft_model(
                model,
                LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.05,
                    target_modules=targets,
                    bias="none",
                    task_type="CAUSAL_LM",
                    revision=spec["revision"],
                ),
            )
            model.peft_config["default"].base_model_name_or_path = spec["id"]
        else:
            model.requires_grad_(True)
        model.config.use_cache = False
        trainable = [
            (name, p) for name, p in model.named_parameters() if p.requires_grad
        ]
        if args.method == "lora":
            tracked_name, tracked = next((n, p) for n, p in trainable if "lora_B" in n)
        else:
            tracked_name = attention_projections(model, spec["family"])[0] + ".weight"
            tracked = model.get_parameter(tracked_name)
        before = tracked.detach().flatten()[:65536].float().cpu().clone()
        if state.is_main_process:
            environment = {
                "python": platform.python_version(),
                "cuda": torch.version.cuda,
                "packages": software_versions(),
            }
            (run / "parameters.json").write_text(
                json.dumps(
                    {
                        "targets": targets,
                        "trainable": sum(p.numel() for _, p in trainable),
                        "total": sum(p.numel() for p in model.parameters()),
                        "tracked_parameter": tracked_name,
                    },
                    indent=2,
                )
            )

        class SaveIdentity(TrainerCallback):
            def on_step_end(self, training_args, state, control, **kwargs):
                if args.save_every and state.global_step % args.save_every == 0:
                    control.should_save = True
                if args.stop_after and state.global_step >= args.stop_after:
                    control.should_save = True
                    control.should_training_stop = True
                return control

            def on_save(self, training_args, state, control, **kwargs):
                if state.is_world_process_zero:
                    path = run / f"checkpoint-{state.global_step}"
                    delta = (
                        (
                            tracked.detach().flatten()[: before.numel()].float().cpu()
                            - before
                        )
                        .abs()
                        .max()
                        .item()
                    )
                    marker = path / "cove.json.tmp"
                    marker.write_text(
                        json.dumps(
                            {
                                **signature,
                                "environment": environment,
                                "epoch": state.epoch,
                                "step": state.global_step,
                                "tracked_max_abs_change": delta,
                                "gpu_peak_allocated_bytes": {
                                    str(i): torch.cuda.max_memory_allocated(i)
                                    for i in (
                                        range(torch.cuda.device_count())
                                        if args.shard_model
                                        else [training_args.device.index or 0]
                                    )
                                },
                            },
                            indent=2,
                        )
                    )
                    marker.replace(path / "cove.json")

        def collate(batch):
            if len(batch) != 1:
                raise ValueError("Each worker processes one video per microbatch")
            return prepare(
                processor, spec["family"], batch[0], settings, supervise=True
            )

        options = TrainingArguments(
            output_dir=str(run),
            num_train_epochs=settings["epochs"],
            per_device_train_batch_size=1,
            gradient_accumulation_steps=accumulate,
            learning_rate=1e-4 if args.method == "lora" else 1e-5,
            bf16=True,
            optim="adamw_torch_fused" if args.method == "full" else "adamw_torch",
            weight_decay=0.01,
            adam_beta1=0.9,
            adam_beta2=0.999,
            adam_epsilon=1e-8,
            max_grad_norm=1.0,
            lr_scheduler_type="cosine",
            warmup_ratio=settings["warmup"],
            seed=settings["seed"],
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            ddp_find_unused_parameters=True,
            remove_unused_columns=False,
            save_strategy="epoch",
            save_only_model=args.weights_only,
            logging_steps=1,
            report_to=[],
            dataloader_pin_memory=False,
            label_names=["labels"],
        )
        trainer = Trainer(
            model=model,
            args=options,
            train_dataset=examples,
            data_collator=collate,
            callbacks=[SaveIdentity()],
        )
        trainer.train(resume_from_checkpoint=resume)
