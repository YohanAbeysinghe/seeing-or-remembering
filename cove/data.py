import hashlib
import json
import math
import os
import unicodedata
from collections import defaultdict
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


def normalize(value):
    return " ".join(
        unicodedata.normalize("NFKC", str(value)).casefold().strip().split()
    )


def validate_pair(row):
    key = row["id"]
    for field in ("dataset", "task", "question", "edit", "original", "edited"):
        if field not in row:
            raise ValueError(f"{key}: missing {field}")
    original, edited = row["original"], row["edited"]
    for name, view in (("original", original), ("edited", edited)):
        if "answer" not in view:
            raise ValueError(f"{key}: missing {name} answer")
        question = normalize(view.get("question", row["question"]))
        if not question or question != normalize(row["question"]):
            raise ValueError(f"{key}: both videos must use the same question")
        options = view.get("options", row.get("options"))
        if options and (
            view["answer"] not in options
            or len(options) != len(set(map(normalize, options)))
        ):
            raise ValueError(f"{key}: {name} requires distinct options including its answer")
    same_answer = normalize(original["answer"]) == normalize(edited["answer"])
    if row["task"] == "rotate_options":
        if edited["clip"] != original["clip"]:
            raise ValueError(f"{key}: rotation must reuse the source clip")
        options = original.get("options", row.get("options"))
        if (
            not same_answer or not options
            or edited.get("options", row.get("options")) != options
        ):
            raise ValueError(
                f"{key}: rotation requires the same semantic answer and starting option order"
            )
    elif row["task"] == "pad_video":
        offset = row["edit"].get("prefix_seconds")
        a, b = (view["answer"] for view in (original, edited))
        a = a if a and isinstance(a[0], list) else [a]
        b = b if b and isinstance(b[0], list) else [b]
        if (
            not isinstance(offset, (int, float)) or not math.isfinite(offset)
            or offset <= 0 or len(a) != len(b)
            or any(
                len(source) != 2 or len(padded) != 2
                or any(not math.isclose(s + offset, p, abs_tol=1e-8) for s, p in zip(source, padded))
                for source, padded in zip(a, b)
            )
        ):
            raise ValueError(f"{key}: all grounding intervals must shift by the black prefix duration")
    elif same_answer:
        raise ValueError(f"{key}: the edit must change the correct answer")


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
        validate_pair(row)
        for version in ("original", "edited"):
            view = row[version]
            clip = (root / "data" / view["clip"]).resolve(strict=True)
            size = clip.stat().st_size
            if version == "original":
                sources[size].add(clip)
            elif row["task"] != "rotate_options":
                changed[size].add(clip)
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
