import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="cove")
    parser.add_argument(
        "--root", type=Path, help="Directory containing data/, models/, and runs/"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    cohort = commands.add_parser("prepare", help="Recover a paired evaluation cohort")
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
        dataset = datasets.add_parser(name)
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
    other.add_argument("--spec", required=True)
    other.add_argument("--output", required=True)
    for name in ("download", "train", "predict", "experiment"):
        sub = commands.add_parser(name)
        sub.add_argument("--model", required=True)
        sub.add_argument("--offline", action="store_true")
        if name != "download":
            sub.add_argument("--pairs", required=True)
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
            sub.add_argument("--run", required=True)
            sub.add_argument(
                "--condition",
                choices=["video_eval_qa", "qa_only", "video_other_qa"],
                default="video_eval_qa",
            )
            sub.add_argument("--alternatives")
            sub.add_argument("--evaluation-cohort", help="Complete evaluation QA manifest for video-only exposure")
            sub.add_argument("--method", choices=["lora", "full"], default="lora")
            sub.add_argument("--resume", action="store_true")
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
            sub.add_argument("--output", required=True)
    table = commands.add_parser("tables")
    table.add_argument("predictions", nargs="+")
    table.add_argument(
        "--cohort", help="Paired JSONL manifest for completeness checking"
    )
    table.add_argument("--text-ocr", help="JSONL of sampled-frame text OCR readings for Table 10")
    ratings = commands.add_parser("ratings", help="Summarize the Table 9 paired edit ratings")
    ratings.add_argument("csv", type=Path)
    ratings.add_argument("--cohort", help="Paired JSONL manifest to verify rated IDs")
    quality = commands.add_parser("quality")
    quality.add_argument("manifest")
    quality.add_argument("--paper", action="store_true", help="Require all Table 4 editor groups and raw cohorts")
    args = parser.parse_args()
    if args.command == "prepare":
        from cove.cohorts import prepare_cohort

        prepare_cohort(args)
    elif args.command == "add-object":
        from cove.editing.add_object import add_object

        add_object(args)
    elif args.command == "edit":
        from cove.editing.intervene import edit

        edit(args)
    elif args.command == "download":
        from cove.models.checkpoints import download
        from cove.data import config, asset_root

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
