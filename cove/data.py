import hashlib
import json
import math
import os
import sys
import unicodedata
from collections import defaultdict
from functools import cache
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
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def index_pairs(rows):
    """Preserve manifest order and reject ambiguous joins on pair IDs."""
    pairs = {}
    for row in rows:
        key = row.get("id")
        if type(key) not in (str, int) or not str(key).strip():
            raise ValueError("Each pair needs a nonempty ID")
        if key in pairs:
            raise ValueError(f"Duplicate pair ID {key}")
        pairs[key] = row
    if not pairs:
        raise ValueError("Empty paired cohort")
    return pairs


def normalize(value):
    return " ".join(
        unicodedata.normalize("NFKC", str(value)).casefold().strip().split()
    )


def valid_interval(interval):
    """Accept two finite timestamps in increasing order, in seconds."""
    return (
        isinstance(interval, list)
        and len(interval) == 2
        and all(type(t) in (int, float) for t in interval)
        and 0 <= interval[0] < interval[1] <= sys.float_info.max
    )


def _intervals(answer):
    if valid_interval(answer):
        return [answer]
    if isinstance(answer, list) and answer and all(map(valid_interval, answer)):
        return answer
    return []


def validate_pair(row):
    key = row["id"]
    for field in ("dataset", "task", "question", "edit", "original", "edited"):
        if field not in row:
            raise ValueError(f"{key}: missing {field}")
    original, edited = row["original"], row["edited"]
    for name, view in (("original", original), ("edited", edited)):
        if view.get("answer") is None or not normalize(view["answer"]):
            raise ValueError(f"{key}: expected a nonempty {name} answer")
        question = view.get("question", row["question"])
        if (
            not isinstance(question, str)
            or not question.strip()
            or normalize(question) != normalize(row["question"])
        ):
            raise ValueError(f"{key}: both videos must use the same question")
        options = view.get("options", row.get("options"))
        if options and (
            not isinstance(options, list)
            or not 2 <= len(options) <= 26
            or view["answer"] not in options
            or len(options) != len(set(map(normalize, options)))
        ):
            raise ValueError(
                f"{key}: {name} requires distinct options including its answer"
            )
    same_answer = normalize(original["answer"]) == normalize(edited["answer"])
    if row["task"] == "rotate_options":
        if edited["clip"] != original["clip"]:
            raise ValueError(f"{key}: rotation must reuse the source clip")
        options = original.get("options", row.get("options"))
        if (
            not same_answer
            or not options
            or edited.get("options", row.get("options")) != options
        ):
            raise ValueError(
                f"{key}: rotation requires the same semantic answer and starting option order"
            )
    elif row["task"] == "pad_video":
        offset = row["edit"].get("prefix_seconds")
        a, b = (_intervals(view["answer"]) for view in (original, edited))
        if (
            type(offset) not in (int, float)
            or not 0 < offset <= sys.float_info.max
            or not a
            or len(a) != len(b)
            or any(
                not math.isclose(s + offset, p, abs_tol=1e-8)
                for source, padded in zip(a, b)
                for s, p in zip(source, padded)
            )
        ):
            raise ValueError(
                f"{key}: all grounding intervals must shift by the black prefix duration"
            )
    elif same_answer:
        raise ValueError(f"{key}: the edit must change the correct answer")


def load_pairs(path, root):
    @cache
    def resolve_clip(name):
        clip = (root / "data" / name).resolve(strict=True)
        if not clip.is_file():
            raise ValueError(f"Expected a video file at {clip}")
        return clip, clip.stat().st_size

    rows = index_pairs(records(path))
    sources = defaultdict(set)
    changed = defaultdict(set)
    for row in rows.values():
        validate_pair(row)
        for version in ("original", "edited"):
            clip, size = resolve_clip(row[version]["clip"])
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
    return list(rows.values())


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
