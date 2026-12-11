#!/usr/bin/env python3
"""Run AnyText2 on one prepared NewsVideoQA anchor crop."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from cove.editing.anytext2 import edit_anchor, load_session


LOGGER = logging.getLogger("run_anytext2_anchor")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Edit one prepared anchor crop with the local AnyText2 model."
    )
    parser.add_argument("--prepared-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--anytext2-root", required=True, type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--cuda-device",
        default=None,
        help=(
            "Optional CUDA_VISIBLE_DEVICES selector, preferably a GPU UUID. "
            "The physical --gpu index remains in metadata."
        ),
    )
    parser.add_argument("--seed", type=int, default=2043)
    parser.add_argument("--ddim-steps", type=int, default=20)
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--attnx-scale", type=float, default=1.0)
    parser.add_argument("--cfg-scale", type=float, default=7.5)
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="Run in full precision; validated for this installation without xformers.",
    )
    parser.add_argument("--disable-font-mimic", action="store_true")
    parser.add_argument(
        "--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING")
    )
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error("--gpu must be non-negative")
    if args.ddim_steps <= 0:
        parser.error("--ddim-steps must be positive")
    if not 0 < args.cfg_scale <= 30:
        parser.error("--cfg-scale must be in (0, 30]")
    if not 0 <= args.strength <= 2 or not 0 <= args.attnx_scale <= 2:
        parser.error("--strength and --attnx-scale must be in [0, 2]")
    return args


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


def run(args: argparse.Namespace) -> tuple[Path, dict[str, object]]:
    selector = args.cuda_device or str(args.gpu)
    session = load_session(
        anytext2_root=args.anytext2_root,
        physical_gpu_index=args.gpu,
        cuda_device_selector=selector,
        fp16=not args.fp32,
    )
    return edit_anchor(
        session=session,
        prepared_dir=args.prepared_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        ddim_steps=args.ddim_steps,
        strength=args.strength,
        attnx_scale=args.attnx_scale,
        cfg_scale=args.cfg_scale,
        disable_font_mimic=args.disable_font_mimic,
        optimized=True,
        candidate_count=3,
    )


def main() -> int:
    args = parse_args()
    configure_logging(args.log_level)
    try:
        output_dir, metadata = run(args)
    except Exception as exc:
        LOGGER.exception("Anchor edit failed: %s", exc)
        return 2
    runtime = metadata["runtime"]
    LOGGER.info("AnyText2 anchor artifacts written to %s", output_dir)
    LOGGER.info(
        "Inference %.2fs; peak allocated VRAM %.2f GiB",
        runtime["inference_seconds"],
        runtime["peak_allocated_vram_bytes"] / (1024**3),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
