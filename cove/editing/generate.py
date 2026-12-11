"""Run the external neural editors on one annotated source clip."""

import json
import os
import subprocess
from pathlib import Path


def generate_layers(source, stage, row):
    settings = row["edit"]
    repo = Path(os.environ["COVE_LAYER_REPO"]).resolve()
    seq = stage / "sequence"
    seq.mkdir()
    fps = settings["fps"]
    size = settings.get("sample_size", "384x672")

    def run(env_key, script, *args):
        subprocess.run(
            [os.environ[env_key], str(repo / script), *map(str, args)],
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
    grounding = stage / "boxes.json"
    run(
        "COVE_LOCATE_PYTHON",
        "locate_grounding.py",
        "--task",
        "ground_single",
        "--video",
        seq / "input_video.mp4",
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
    bbox = ",".join(str(int(x)) for x in best["bbox"])
    run(
        "COVE_OMNI_PYTHON",
        "generate_masks.py",
        "--seq_dir",
        seq,
        "--ref_frame",
        best["frame"],
        "--bbox",
        bbox,
        "--fps",
        fps,
        "--sample_size",
        size,
    )
    common = [
        "--config.experiment.run_seqs=sequence",
        f"--config.data.data_rootdir={stage}",
        f"--config.data.sample_size={size}",
        f"--config.data.fps={fps}",
    ]
    weights = Path(os.environ["COVE_CASPER_TRANSFORMER"]).resolve(strict=True)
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
    run(
        "COVE_QWEN_EDIT_PYTHON",
        "qwen_edit.py",
        "--input",
        layers / "dt_fg00" / f"{int(best['frame']):05d}.png",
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
