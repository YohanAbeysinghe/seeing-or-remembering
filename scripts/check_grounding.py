"""Check output timebases and transformed annotations against the NExT-GQA source."""

import argparse
import json
from collections import Counter
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

from cove.data import load_pairs


def check(root, source):
    manifest = root / "data/nextgqa.jsonl"
    pairs = load_pairs(manifest, root)
    official = pq.read_table(source / "test-00000-of-00001.parquet").to_pylist()
    videos = source / "nextgqa_videos"
    if len(official) != len(pairs):
        raise ValueError("Manifest and test split differ")
    seen = set()
    frame_deltas = Counter()
    largest_offset_error = 0.0
    timing_errors = []
    for i, (pair, item) in enumerate(zip(pairs, official)):
        original = Path(pair["original"]["clip"])
        edited = Path(pair["edited"]["clip"])
        labels = np.asarray(item["solution"], dtype=float)
        offset = pair["edit"]["prefix_seconds"]
        count = pair["edit"]["prefix_frames"]
        if (
            pair["id"] != f"nextgqa/test/{i}"
            or pair["question"] != item["question"]
            or not original.is_relative_to(videos)
            or original.relative_to(videos).as_posix() != item["video"]
            or not np.allclose(labels, pair["original"]["answer"])
            or not np.allclose(labels + offset, pair["edited"]["answer"])
        ):
            raise ValueError(f"Annotation mismatch at row {i}")
        if edited in seen:
            continue
        seen.add(edited)
        with av.open(str(original)) as src, av.open(str(edited)) as dst:
            a, b = src.streams.video[0], dst.streams.video[0]
            if abs(float(count / a.average_rate) - offset) > 1e-8:
                raise ValueError(f"Timebase mismatch for {edited}")
            if (a.width, a.height) != (b.width, b.height):
                raise ValueError(f"Frame geometry changed for {edited}")
            decoded = dst.decode(b)
            if np.max(next(decoded).to_ndarray(format="rgb24")) > 2:
                raise ValueError(f"Nonblack prefix in {edited}")
            # A nonzero source start PTS can change the container's reported average
            # rate. Compare corresponding content timestamps on the two streams.
            for _ in range(count):
                first_content = next(decoded)
            source_frames = src.decode(a)
            source_start = next(source_frames).time
            error = abs(first_content.time - source_start - offset)
            largest_offset_error = max(largest_offset_error, error)
            if error > float(1 / a.average_rate) + 1e-5:
                timing_errors.append(
                    {"clip": item["video"], "offset_error_seconds": error}
                )
            source_count = a.frames or 1 + sum(1 for _ in source_frames)
            frame_deltas[b.frames - source_count - count] += 1
    print(
        json.dumps(
            {
                "questions": len(pairs),
                "source_videos": len(seen),
                "encoded_frame_count_minus_source_and_prefix": dict(frame_deltas),
                "max_first_content_offset_error_seconds": largest_offset_error,
                "offset_errors_over_one_frame": timing_errors,
            }
        )
    )
    if timing_errors:
        raise ValueError("Some encoded clips failed the presentation timestamp audit")
    if any(delta != 0 for delta in frame_deltas):
        raise ValueError("Encoded clip frame counts differ from source plus prefix")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--source", type=Path, help="Source directory used by cove prepare nextgqa"
    )
    args = parser.parse_args()
    check(
        args.root.resolve(),
        (args.source or args.root / "data/nextgqa-source").resolve(),
    )
