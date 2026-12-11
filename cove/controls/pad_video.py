import numpy as np


def pad(frames, fps, intervals, fraction=0.05):
    if fraction <= 0:
        raise ValueError("Padding fraction must be positive")
    count = max(1, round(len(frames) * fraction))
    offset = count / fps
    if any(not 0 <= s < e <= len(frames) / fps for s, e in intervals):
        raise ValueError("Grounding interval lies outside the source")
    return [np.zeros_like(frames[0])] * count + frames, [
        [s + offset, e + offset] for s, e in intervals
    ]
