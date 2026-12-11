"""Build paired manifests from the archived evaluation annotations."""

import json
import os
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from cove.data import asset_root, file_hash, records, validate_pair


def vitex(source, edits):
    for item in records(source / "metadata.jsonl"):
        key = item["id"]
        run = edits / key
        meta = json.loads((run / "metadata.json").read_text())
        clip = source / item["file_name"]
        if file_hash(clip) != meta["checksums"]["source_video_sha256"] or (
            meta["answer"],
            meta["target"],
        ) != (item["source_text"], item["target_text"]):
            raise ValueError(f"ViTeX source mismatch {key}")
        (run / "edited.mp4").resolve(strict=True)
        yield {
            "id": "vitex/" + key,
            "dataset": "ViTeX-Bench",
            "task": "replace_text",
            "question": meta["question"],
            "original": {"clip": str(clip), "answer": meta["answer"]},
            "edited": {"clip": str(run / "edited.mp4"), "answer": meta["target"]},
            "edit": {
                "instruction": item["instruction"],
                "record": str(run / "metadata.json"),
                "anchor_passed": meta["anchor"]["quality_gate_passed"],
            },
        }


def news_raw(source, edits):
    for path in sorted(edits.glob("*/metadata.json")):
        m = json.loads(path.read_text())
        original = source / m["video_id"]
        annotations = json.loads((original / "annotations.json").read_text())
        (item,) = [
            r
            for r in annotations
            if all(
                str(r[k]).strip() == str(m[k]).strip()
                for k in ("answer", "target", "question")
            )
        ]
        yield {
            "id": f"news/{item['id']}",
            "dataset": "NewsVideoQA",
            "task": "replace_text",
            "question": m["question"],
            "cohort": "raw",
            "original": {
                "clip": str((original / "video.mp4").resolve(strict=True)),
                "answer": str(m["answer"]),
            },
            "edited": {
                "clip": str((path.parent / "edited.mp4").resolve(strict=True)),
                "answer": str(m["target"]),
            },
            "edit": {
                "record": str(path),
                "video_id": m["video_id"],
                "anchor": m["anchor"],
            },
        }


def five(base):
    annotations = json.loads((base / "edit_prompt/edit4_FiVE.json").read_text())
    configs = json.loads((base / "five_material_config.json").read_text())
    by_id = {a["id"]: a for a in annotations}
    for settings in configs:
        key = Path(settings["seq_dir"]).name
        a = by_id[key]
        lines = a["multiple_choice_question"].strip().splitlines()
        options = [
            re.sub(r"^\s*[a-zA-Z][).:]\s*", "", line).strip()
            for line in lines[1:]
            if line.strip()
        ]
        if len(options) < 2:
            raise ValueError(
                f"Need FiVE source and target material options for {key}: {lines}"
            )
        clip = (base / "sequences" / key / "input_video.mp4").resolve(strict=True)
        edited = (base / "output/color_transfer" / f"{key}_color_transfer.mp4").resolve(
            strict=True
        )
        original_answer, edited_answer = options[:2]
        random.Random(f"42:FiVE:{key}").shuffle(options)
        yield {
            "id": "five/" + key,
            "dataset": "FiVE",
            "task": "change_material",
            "question": lines[0],
            "options": options,
            "original": {"clip": str(clip), "answer": original_answer},
            "edited": {"clip": str(edited), "answer": edited_answer},
            "edit": {
                "instruction": a["instruction"],
                "source": "edit4_FiVE.json",
                "option_order_seed": 42,
            },
        }


def pad_grounding_clip(rel, source, data):
    import av
    import imageio_ffmpeg

    clip = source / "nextgqa_videos" / rel
    with av.open(str(clip)) as container:
        stream = container.streams.video[0]
        fps = stream.average_rate
        pixel_format = "yuv444p" if stream.width % 2 or stream.height % 2 else "yuv420p"
        count = stream.frames
        if count <= 0:
            count = sum(1 for _ in container.decode(stream))
    prefix = max(1, round(count * 0.05))
    output = data / "nextgqa-padded" / rel
    output.parent.mkdir(parents=True, exist_ok=True)
    identity = {
        "source_sha256": file_hash(clip),
        "prefix_frames": prefix,
        "fps": str(fps),
    }
    marker = output.with_suffix(".json")
    if not (
        output.exists()
        and marker.exists()
        and json.loads(marker.read_text()) == identity
    ):
        with TemporaryDirectory(dir=output.parent) as tmp:
            work = Path(tmp) / "video.mp4"
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-nostdin",
                    "-v",
                    "error",
                    "-threads",
                    "1",
                    "-i",
                    str(clip),
                    "-vf",
                    f"fps={fps},tpad=start={prefix}:start_mode=add:color=black",
                    "-an",
                    "-threads",
                    "1",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    pixel_format,
                    str(work),
                ],
                check=True,
            )
            work.replace(output)
            staged = Path(tmp) / "identity.json"
            staged.write_text(json.dumps(identity))
            staged.replace(marker)
    return output, float(prefix / fps), prefix


def nextgqa(source, data):
    import pyarrow.parquet as pq

    rows = pq.read_table(source / "test-00000-of-00001.parquet").to_pylist()
    clips = list(dict.fromkeys(row["video"] for row in rows))
    workers = int(os.environ.get("COVE_VIDEO_WORKERS", "1"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            rel: pool.submit(pad_grounding_clip, rel, source, data)
            for rel in reversed(clips)
        }
        timelines = {rel: f.result() for rel, f in futures.items()}
    for i, row in enumerate(rows):
        rel = row["video"]
        clip = source / "nextgqa_videos" / rel
        edited, offset, prefix = timelines[rel]
        intervals = [[float(s), float(e)] for s, e in row["solution"]]
        if not intervals or any(e <= s for s, e in intervals):
            raise ValueError(f"Invalid original grounding annotation {i}")
        yield {
            "id": f"nextgqa/test/{i}",
            "dataset": "NExT-GQA",
            "task": "pad_video",
            "question": row["question"],
            "original": {"clip": str(clip), "answer": intervals},
            "edited": {
                "clip": str(edited),
                "answer": [[s + offset, e + offset] for s, e in intervals],
            },
            "edit": {
                "prefix_frames": prefix,
                "prefix_seconds": offset,
                "source_row": i,
            },
        }


def prepare_cohort(args):
    data = asset_root(args) / "data"
    data.mkdir(parents=True, exist_ok=True)
    source = (args.source or data / "nextgqa-source").expanduser().resolve()
    if args.dataset == "nextgqa":
        rows = nextgqa(source, data)
    elif args.dataset == "five":
        rows = five(source)
    else:
        reader = vitex if args.dataset == "vitex" else news_raw
        rows = reader(source, args.edits.expanduser().resolve())
    final = data / (args.dataset + ".jsonl")
    with TemporaryDirectory(dir=data) as tmp:
        staged = Path(tmp) / "pairs.jsonl"
        ids = set()
        with staged.open("w") as stream:
            for row in rows:
                validate_pair(row)
                if row["id"] in ids:
                    raise ValueError(f"Duplicate {row['id']}")
                ids.add(row["id"])
                stream.write(json.dumps(row) + "\n")
        expected = {"vitex": 157, "five": 100, "nextgqa": 5553, "news-raw": 75}[
            args.dataset
        ]
        if len(ids) != expected:
            raise ValueError(f"Expected {expected} IDs, got {len(ids)}")
        staged.replace(final)
    print(f"{len(ids)} paired questions in {final}")
