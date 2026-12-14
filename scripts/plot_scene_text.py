"""Render the README chart from the percentages reported in Table 2."""

import csv
from decimal import Decimal
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
MODELS = (
    "Qwen3.5-9B",
    "Qwen3.5-27B",
    "InternVL3.5-8B",
    "InternVL3.5-14B",
    "InternVL3.5-38B",
    "Molmo2-8B",
)
SERIES = (("Original", "#17648a"), ("Edited", "#b54a21"))


def chart():
    with (DOCS / "results/table2.csv").open(newline="") as stream:
        scores = {
            (r["model"], r["epoch"]): r
            for r in csv.DictReader(stream)
            if r["task"] == "replace_text"
        }

    yield '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 444" role="img" aria-labelledby="title desc">'
    yield '<title id="title">Scene-text accuracy after exposure</title>'
    yield '<desc id="desc">Change in percentage points from release to LoRA epoch 10 for six video-language models.</desc>'
    yield '<rect width="1040" height="444" rx="14" fill="#f7f9fc"/>'
    yield '<g font-family="Arial, DejaVu Sans, sans-serif" font-size="17" fill="#172c41">'
    yield '<text x="30" y="40" font-weight="bold" font-size="25">Scene-text replacement</text>'
    yield '<text x="30" y="68" fill="#425872">Accuracy change from release to LoRA epoch 10 (percentage points)</text>'
    for i, (label, color) in enumerate(SERIES):
        x = 745 + 150 * i
        yield f'<rect x="{x}" y="33" width="24" height="12" rx="2" fill="{color}"/>'
        yield f'<text x="{x + 32}" y="46">{label}</text>'

    zero = 560
    for tick in range(-30, 41, 10):
        x = zero + 10 * tick
        stroke = "#8192a4" if tick == 0 else "#dae2ec"
        label = f"{tick:+d}" if tick else "0"
        yield f'<path d="M{x} 112 V426" stroke="{stroke}" stroke-width="1.5"/>'
        yield f'<text x="{x}" y="101" fill="#425872" text-anchor="middle">{label}</text>'

    for i, model in enumerate(MODELS):
        y = 138 + 52 * i
        yield f'<text x="30" y="{y + 6}" font-weight="bold">{model}</text>'
        before, after = (scores[model.lower(), epoch] for epoch in ("0", "10"))
        for j, (label, color) in enumerate(SERIES):
            field = label.lower() + "_percent"
            delta = Decimal(after[field]) - Decimal(before[field])
            width = int(abs(delta) * 10)
            x = zero if delta >= 0 else zero - width
            top = y - 15 + 18 * j
            tx, anchor = (zero + width + 8, "start") if delta >= 0 else (x - 8, "end")
            yield f'<rect x="{x}" y="{top}" width="{width}" height="12" rx="2" fill="{color}"/>'
            yield f'<text x="{tx}" y="{top + 12}" text-anchor="{anchor}" fill="{color}" font-weight="bold">{delta:+.1f}</text>'
    yield "</g></svg>"


if __name__ == "__main__":
    (DOCS / "figures/scene-text.svg").write_text(
        "\n".join(chart()) + "\n", encoding="utf-8"
    )
