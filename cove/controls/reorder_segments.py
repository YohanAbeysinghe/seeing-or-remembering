def reorder(frames, fps, segments, order, answers):
    if sorted(order) != list(range(len(segments))) or order == list(
        range(len(segments))
    ):
        raise ValueError(
            "Expected a non-identity permutation of all annotated segments"
        )
    clips = []
    for i in order:
        start, end = segments[i]["seconds"]
        lo, hi = round(start * fps), round(end * fps)
        if not 0 <= lo < hi <= len(frames):
            raise ValueError(f"Invalid frame interval {lo}, {hi}")
        clips.extend(frames[lo:hi])
    event_order = [segments[i]["event"] for i in order]
    matches = [r["answer"] for r in answers if r["sequence"] == event_order]
    if len(matches) != 1:
        raise ValueError(
            f"Need exactly one annotated answer for reordered events {event_order}"
        )
    return clips, matches[0]
