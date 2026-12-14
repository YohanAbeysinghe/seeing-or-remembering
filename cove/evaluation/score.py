import json
import re

from cove.data import normalize, valid_interval


def parse_answer(row):
    text = row["raw"].split("</think>")[-1].strip()
    if row["task"] == "pad_video":
        try:
            pair = json.loads(text)
            if valid_interval(pair):
                return pair
        except (ValueError, TypeError):
            pass
        return None
    options = row.get("options")
    if options:
        letter = re.fullmatch(
            r"(?:answer\s*:\s*)?\(?([a-z])\)?[.\s]*", text, re.IGNORECASE | re.ASCII
        )
        if letter:
            i = ord(letter[1].upper()) - 65
            if i < len(options):
                return options[i]
        return next((o for o in options if normalize(o) == normalize(text)), None)
    return text


def is_correct(row, expected):
    pred = parse_answer(row)
    if pred is None:
        return False
    if row["task"] == "pad_video":
        intervals = expected if isinstance(expected[0], list) else [expected]
        for s, e in intervals:
            overlap = max(0.0, min(e, pred[1]) - max(s, pred[0]))
            if overlap / (max(e, pred[1]) - min(s, pred[0])) >= 0.7:
                return True
        return False
    return normalize(pred) == normalize(expected)
