import hashlib
import json
from collections import defaultdict
import os
from importlib.resources import files
from pathlib import Path

import yaml


def config(name):
    try:
        path = files("cove.configs").joinpath(name + ".yaml")
    except ModuleNotFoundError:
        path = Path(__file__).resolve().parents[1] / "configs" / (name + ".yaml")
    return yaml.safe_load(path.read_text())


def asset_root(args):
    value = args.root or os.getenv("COVE_ROOT")
    return Path(value or ".").expanduser().resolve()


def file_hash(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def records(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_pairs(path, root):
    rows = records(path)
    seen = set()
    sources = defaultdict(set)
    changed = defaultdict(set)
    for row in rows:
        key = row["id"]
        if key in seen:
            raise ValueError(f"Duplicate pair ID {key}")
        seen.add(key)
        for field in ("dataset", "task", "question", "edit", "original", "edited"):
            if field not in row:
                raise ValueError(f"{key}: missing {field}")
        for version in ("original", "edited"):
            view = row[version]
            clip = (root / "data" / view["clip"]).resolve(strict=True)
            size = clip.stat().st_size
            if version == "original":
                sources[size].add(clip)
            elif row["task"] != "rotate_options":
                changed[size].add(clip)
            if "answer" not in view:
                raise ValueError(f"{key}: missing {version} answer")
        if row["task"] == "rotate_options":
            if row["edited"]["clip"] != row["original"]["clip"]:
                raise ValueError(f"{key}: rotation must reuse the source clip")
    # Size-indexed hashing also detects copied edits, without reading every video.
    for size in changed.keys() & sources.keys():
        originals, edits = sources[size], changed[size]
        if originals & edits or {file_hash(p) for p in originals} & {
            file_hash(p) for p in edits
        }:
            raise ValueError(
                "An edited asset appears among the original training paths"
            )
    if not rows:
        raise ValueError("Empty paired cohort")
    return rows


def prompt(question, options=None, task=None):
    if task == "pad_video":
        return (
            question
            + "\nGive the time interval supporting the answer in seconds as [start, end]."
        )
    if not options:
        return question
    choices = [f"{chr(65 + i)}. {option}" for i, option in enumerate(options)]
    return "\n".join([question, *choices, "Answer with the option letter."])


def target(answer, options):
    if options:
        return chr(65 + options.index(answer))
    if isinstance(answer, list) and answer and isinstance(answer[0], list):
        answer = answer[0]
    return answer if isinstance(answer, str) else json.dumps(answer)


def views(row, version):
    view = row[version]
    options = view.get("options", row.get("options"))
    if version == "edited" and row["task"] == "rotate_options":
        from cove.controls.rotate_options import rotations

        yield from rotations(options, view["answer"])
    else:
        yield 0, options, view["answer"]
