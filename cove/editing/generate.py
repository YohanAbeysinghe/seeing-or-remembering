"""Run the external neural editors on one annotated source clip."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2

from cove.editing.pisco import letterbox_resize
from cove.video import decode, encode


def generate_layers(source, stage, row):
    settings = row["edit"]
    repo = Path(os.environ["COVE_LAYER_REPO"]).expanduser().resolve(strict=True)
    seq = stage / "sequence"
    seq.mkdir()
    fps = settings["fps"]
    size = settings.get("sample_size", "384x672")

    def run(env_key, script, *args):
        executable = shutil.which(os.path.expanduser(os.environ[env_key]))
        if executable is None:
            raise FileNotFoundError(f"Python executable configured by {env_key} was not found")
        subprocess.run(
            [os.path.abspath(executable), str(repo / script), *map(str, args)],
            cwd=repo,
            check=True,
        )

    (seq / "prompt.json").write_text(
        json.dumps({"bg": settings["background_description"]})
    )
    run(
        "COVE_OMNI_PYTHON",
        "trim_video.py",
        "--input",
        source,
        "--output",
        seq / "input_video.mp4",
        "--fps",
        fps,
    )
    input_video = seq / "input_video.mp4"
    if settings.get("tracking_masks"):
        reference = settings.get("reference_frame", 0)
        masks, _ = decode(settings["tracking_masks"])
        masks = [cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY) > 127 for mask in masks]
        frames, _ = decode(input_video)
    else:
        from cove.editing.sam import track_masks

        grounding = stage / "boxes.json"
        run(
            "COVE_LOCATE_PYTHON",
            "locate_grounding.py",
            "--task",
            "ground_single",
            "--video",
            input_video,
            "--prompt",
            settings["detect_phrase"],
            "--output",
            grounding,
            "--max-frames",
            24,
            "--top-k",
            5,
        )
        best = json.loads(grounding.read_text())[0]
        reference = int(best["frame"])
        frames, _ = decode(input_video)
        (masks,) = track_masks(frames, reference, settings.get("device", "cuda:0"), boxes=[best["bbox"]])
    if len(masks) != len(frames) or any(mask.shape != frame.shape[:2] for frame, mask in zip(frames, masks)):
        raise ValueError("Layer extraction requires one source-aligned mask per frame")
    if not 0 <= reference < len(frames) or not masks[reference].any():
        raise ValueError("Layer extraction requires a nonempty reference mask")
    height, width = map(int, size.split("x"))
    if frames[0].shape[:2] != (height, width):
        encoded = seq / "input_video_prelb.mp4"
        input_video.rename(encoded)
        encode(input_video, (letterbox_resize(frame, width, height) for frame in frames), fps)
    masks = (letterbox_resize(mask.astype("uint8") * 255, width, height, nearest=True) for mask in masks)
    encode(seq / "mask_00.mp4", (cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) for mask in masks), fps)
    common = [
        "--config.experiment.run_seqs=sequence",
        f"--config.data.data_rootdir={stage}",
        f"--config.data.sample_size={size}",
        f"--config.data.fps={fps}",
    ]
    weights = Path(os.environ["COVE_CASPER_TRANSFORMER"]).expanduser().resolve(strict=True)
    run(
        "COVE_OMNI_PYTHON",
        "inference/cogvideox_fun/predict_v2v.py",
        "--config",
        "config/default_cogvideox.py",
        *common,
        f"--config.experiment.save_path={stage / 'casper'}",
        f"--config.video_model.model_name={os.environ['COVE_CASPER_BASE']}",
        f"--config.video_model.transformer_path={weights}",
    )
    run(
        "COVE_OMNI_PYTHON",
        "inference/reconstruct_omnimatte.py",
        "--config",
        "config/default_omnimatte.py",
        *common,
        f"--config.experiment.save_path={stage / 'omnimatte'}",
        f"--config.omnimatte.source_video_dir={stage / 'casper'}",
    )
    layers = stage / "omnimatte/sequence"
    if row["task"] == "remove_object":
        return layers / "bg", None, None
    ref = layers / "ref_edited.png"
    if settings.get("edited_reference"):
        shutil.copyfile(settings["edited_reference"], ref)
    else:
        run(
            "COVE_QWEN_EDIT_PYTHON",
            "qwen_edit.py",
            "--input",
            layers / "dt_fg00" / f"{reference:05d}.png",
            "--prompt",
            settings["instruction"],
            "--output",
            ref,
        )
    run(
        "COVE_QWEN_EDIT_PYTHON",
        "qwen_batch_edit.py",
        "--fg_dir",
        layers / "dt_fg00",
        "--bg_dir",
        layers / "bg",
        "--ref_image",
        ref,
        "--prompt",
        settings["batch_prompt"],
        "--save_path",
        stage / "appearance",
        "--seq_name",
        "sequence",
        "--fps",
        fps,
    )
    return (
        layers / "bg",
        layers / "dt_fg00",
        stage / "appearance/sequence_edited_frames",
    )


def generate_text(source, data, stage, row):
    from cove.editing.anytext2 import edit_anchor, load_session
    from cove.editing.text_anchor import deterministic_seed, prepare_anchor

    root = Path(os.environ["ANYTEXT2_ROOT"])
    settings = row["edit"]
    video_id = settings.get("video_id", row["id"].split("/")[-1])
    record = {
        "video_id": video_id,
        "video_path": str(source),
        "mask_video_path": str(data / settings["tracking_masks"]),
        "question": row["question"],
        "answer": row["original"]["answer"],
        "target": row["edited"]["answer"],
    }
    prepare_anchor(record, stage / "prepared", 0.15, root)
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    session = load_session(
        anytext2_root=root,
        physical_gpu_index=0,
        cuda_device_selector=device,
        fp16=False,
    )
    _, meta = edit_anchor(
        session=session,
        prepared_dir=stage / "prepared",
        output_dir=stage / "anchor",
        seed=settings.get("seed", deterministic_seed(video_id)),
        ddim_steps=20,
        strength=1.0,
        attnx_scale=1.0,
        cfg_scale=7.5,
        optimized=True,
        candidate_count=3,
        target_glyph_height=48,
        text_size_scale=1.0,
    )
    return {
        **settings,
        "edited_anchor": str(stage / "anchor/anchor_edited.png"),
        "anchor_alpha": str(stage / "prepared/anchor_mask.png"),
    }, meta["optimization"]["quality_gate_passed"]
