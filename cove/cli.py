import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        prog="cove",
        description="Counterfactual video editing and paired video QA evaluation.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        help="Asset directory (default COVE_ROOT or current directory)",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands.add_parser(
        "demo",
        help="Edit and score two synthetic clips on CPU",
        description="Create a video, reverse its two segments, and score the first "
        "frame of each clip. Prints the paired manifest path to stdout.",
    )
    cohort = commands.add_parser("prepare", help="Build a paired evaluation cohort")
    datasets = cohort.add_subparsers(dest="dataset", required=True)
    for name, source_help in (
        ("vitex", "ViTeX evaluation directory containing metadata.jsonl"),
        ("news-raw", "NewsVideoQA samples directory"),
        ("five", "FiVE dataset directory"),
        (
            "nextgqa",
            "Test parquet and nextgqa_videos directory (default: data/nextgqa-source under the asset root)",
        ),
    ):
        dataset = datasets.add_parser(name, help=source_help)
        dataset.add_argument(
            "--source", type=Path, required=name != "nextgqa", help=source_help
        )
        if name in ("vitex", "news-raw"):
            dataset.add_argument(
                "--edits",
                type=Path,
                required=True,
                help="Directory containing the saved per-example edits",
            )
    edit = commands.add_parser(
        "add-object", help="Build a paired example from a saved PISCO run"
    )
    edit.add_argument("--spec", required=True)
    edit.add_argument("--original", type=Path, required=True)
    edit.add_argument("--saved-run", type=Path, required=True)
    edit.add_argument("--mode", choices=["replay", "composite"], default="composite")
    other = commands.add_parser(
        "edit", help="Apply a semantic intervention or temporal/presentation control"
    )
    other.add_argument("--spec", required=True, help="JSON edit specification")
    other.add_argument("--output", required=True, help="New directory under data/")
    check = commands.add_parser(
        "check", help="Validate a paired manifest and its video paths"
    )
    check.add_argument(
        "--pairs", type=Path, required=True, help="Paired JSONL manifest"
    )
    for name, description in (
        ("download", "Cache and verify a pinned model revision"),
        ("train", "Fine-tune on the original examples"),
        ("predict", "Generate answers for both versions of each pair"),
        ("experiment", "Run training and evaluation at the paper checkpoints"),
    ):
        sub = commands.add_parser(name, help=description, description=description)
        sub.add_argument("--model", required=True, help="Model ID from the Model Zoo")
        sub.add_argument(
            "--offline", action="store_true", help="Use the local model cache"
        )
        if name != "download":
            sub.add_argument("--pairs", required=True, help="Paired JSONL manifest")
        if name in ("train", "predict"):
            sub.add_argument("--protocol", choices=["paper", "pilot"], default="paper")
        if name == "experiment":
            sub.add_argument("experiment", choices=["main", "exposure", "tuning"])
        if name in ("train", "experiment"):
            sub.add_argument(
                "--shard-model",
                action="store_true",
                help="Split one model across this process's GPUs",
            )
            sub.add_argument("--run", required=True, help="Directory name under runs/")
            sub.add_argument(
                "--condition",
                choices=["video_eval_qa", "qa_only", "video_other_qa"],
                default="video_eval_qa",
            )
            sub.add_argument("--alternatives")
            sub.add_argument(
                "--evaluation-cohort",
                help="Complete evaluation QA manifest for video-only exposure",
            )
            sub.add_argument("--method", choices=["lora", "full"], default="lora")
            sub.add_argument(
                "--resume",
                action="store_true",
                help="Resume the latest complete checkpoint",
            )
        if name == "train":
            sub.add_argument(
                "--weights-only",
                action="store_true",
                help="Save inference checkpoints without optimizer or resume state",
            )
            sub.add_argument(
                "--save-every", type=int, help="Also checkpoint every N optimizer steps"
            )
            sub.add_argument(
                "--stop-after", type=int, help="Stop after saving this optimizer step"
            )
        if name == "predict":
            sub.add_argument(
                "--distribute",
                action="store_true",
                help="Shard inference across allocated GPUs",
            )
            sub.add_argument(
                "--checkpoint",
                required=True,
                help="release or a complete checkpoint directory",
            )
            sub.add_argument(
                "--output", required=True, help="New JSONL predictions file"
            )
    table = commands.add_parser(
        "tables", help="Score paired predictions and compare checkpoints"
    )
    table.add_argument(
        "predictions", nargs="+", help="One or more JSONL prediction files"
    )
    table.add_argument(
        "--cohort", help="Paired JSONL manifest for completeness checking"
    )
    table.add_argument(
        "--text-ocr", help="JSONL of sampled-frame text OCR readings for Table 10"
    )
    ratings = commands.add_parser(
        "ratings", help="Summarize the Table 9 paired edit ratings"
    )
    ratings.add_argument("csv", type=Path)
    ratings.add_argument("--cohort", help="Paired JSONL manifest to verify rated IDs")
    quality = commands.add_parser(
        "quality", help="Aggregate edit quality metrics for Table 4"
    )
    quality.add_argument("manifest")
    quality.add_argument(
        "--paper",
        action="store_true",
        help="Require all Table 4 editor groups and raw cohorts",
    )
    args = parser.parse_args()
    if args.command == "demo":
        from cove.data import asset_root
        from cove.demo import demo

        print(demo(asset_root(args)))
    elif args.command == "check":
        import json
        from collections import Counter

        from cove.data import asset_root, file_hash, load_pairs

        rows = load_pairs(args.pairs, asset_root(args))
        counts = Counter(f"{r['task']}/{r['dataset']}" for r in rows)
        print(
            json.dumps(
                {
                    "pairs": len(rows),
                    "pairs_sha256": file_hash(args.pairs),
                    "cohorts": dict(sorted(counts.items())),
                },
                indent=2,
            )
        )
    elif args.command == "prepare":
        from cove.cohorts import prepare_cohort

        prepare_cohort(args)
    elif args.command == "add-object":
        from cove.editing.add_object import add_object

        add_object(args)
    elif args.command == "edit":
        from cove.editing.intervene import edit

        edit(args)
    elif args.command == "download":
        from cove.data import asset_root, config
        from cove.models.checkpoints import download

        print(download(config("models/" + args.model), asset_root(args), args.offline))
    elif args.command == "train":
        from cove.training.train import train

        train(args)
    elif args.command == "experiment":
        from cove.training.experiment import experiment

        experiment(args)
    elif args.command == "predict":
        from cove.evaluation.predict import predict

        predict(args)
    elif args.command == "tables":
        from cove.evaluation.paper_tables import tables

        tables(args)
    elif args.command == "quality":
        from cove.evaluation.edit_quality import quality

        quality(args)
    elif args.command == "ratings":
        from cove.evaluation.ratings import ratings

        ratings(args)


if __name__ == "__main__":
    main()
