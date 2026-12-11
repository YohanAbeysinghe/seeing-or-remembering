<h1 align="center">Seeing or Remembering? Counterfactual Video Edits Reveal the Effects of Data Contamination on Video-LLMs</h1>
<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#model-zoo">Model Zoo</a> ·
  <a href="docs/reproduction.md">Reproduction guide</a>
</p>

## Abstract

A video-language model can achieve higher accuracy on benchmark questions previously seen during fine-tuning while becoming less accurate when the visual evidence needed to answer them changes. We study this behavior through controlled benchmark exposure and counterfactual video editing. We introduce CoVE (Counterfactual Video Editing), a set of workflows for modifying answer-critical objects, appearance, and scene text while aiming to preserve unrelated content. We evaluate models before and after fine-tuning on the original video–question–answer examples, using both the originals and edited counterparts. Across six configurations of Qwen3.5, Molmo2, and InternVL3.5, exposure improves performance on original examples but often reduces it on edited counterparts. After ten epochs of exposure, Qwen3.5-9B’s accuracy increases by 29.1 percentage points on original scene-text examples but decreases by 15.5 percentage points on edited counterparts. For Qwen3.5-9B and Qwen3.5-27B, exposure to evaluation questions and answers without the corresponding videos itself reduces edited accuracy by 13.4 and 12.9 percentage points, respectively. These findings show that better benchmark scores do not necessarily mean better understanding of the video.

![The same speaker wears a grey sweater in the original video and a blue sweater in the edited video. The model’s answers are shown before and after fine-tuning.](docs/figures/sweater-recoloring.png)

**Figure 1.** The model identifies both sweater colors before training. After training on the grey sweater, it answers “grey” for both clips.

## Quick start

### Install

For Qwen or InternVL, run these commands from the repository root in a Python 3.11 environment with CUDA-compatible PyTorch.

```bash
python -m pip install -e '.[train,editing,test]'
export COVE_ROOT="${COVE_ROOT:-$HOME/cove-assets}"
```

For Molmo2, use `python -m pip install -e '.[molmo,editing,test]'` in a separate environment. For CPU-only compositing and scoring, use `python -m pip install -e '.[editing]'`. Under `$COVE_ROOT`, clips go in `data/`, weights in `models/`, and outputs in `runs/`.

### Build the edited clip

Set `SOURCE_MP4` to the MVBench clip `video_12406.mp4` and `PISCO_RUN` to its archived run containing `adaptive_pisco_spec.json`, `pisco_roi_raw.mp4`, `conditioning/full_clean.mp4`, and `masking/dynamic_masks/`. Compositing the saved edit changes the count of stationary brown objects from one to two. [Frame comparison](examples/object_addition/timeline.jpg)

```bash
spec=examples/object_addition/q0019_video_12406.json
cove add-object --spec "$spec" --original "$SOURCE_MP4" --saved-run "$PISCO_RUN" --mode composite
pairs="$COVE_ROOT/data/q0019_video_12406-composite/pairs.jsonl"
```

For your own clips, set `pairs` to a JSONL manifest with one entry per QA pair. Relative clip paths resolve under `$COVE_ROOT/data/`. [Example entry](examples/object_addition/q0019_video_12406.json)

### Train and compare answers

Download the pinned checkpoint once, then run a four-frame LoRA pilot on the original clip.

```bash
model=qwen3.5-9b
cove download --model "$model"
run="qwen9-pilot-$(date +%Y%m%d-%H%M%S)"
out="$COVE_ROOT/runs/$run"
cove train --model "$model" --method lora --protocol pilot --offline --pairs "$pairs" --run "$run"
```

Evaluate both clips before and after training. The single-pair pilot writes `checkpoint-1`. For a larger manifest, select the checkpoint you want to score.

```bash
checkpoint="$out/checkpoint-1"
for ckpt in release "$checkpoint"; do
    cove predict --model "$model" --protocol pilot --offline --pairs "$pairs" \
        --checkpoint "$ckpt" --output "$out/$(basename "$ckpt").jsonl"
done
cove tables "$out/release.jsonl" "$out/$(basename "$checkpoint").jsonl" --cohort "$pairs" > "$out/comparison.json"
```

`comparison.json` reports original and edited scores. The two JSONL files contain the raw answers.

## Model Zoo

Use the model ID with `--model`. Each row links the pinned base weights and lists the methods tested through training, saving, and reloading on one video pair.

| Base checkpoint | Config / CLI model ID | Verified training | Tested LoRA GPUs |
|---|---|---|---|
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) | [`qwen3.5-9b`](configs/models/qwen3.5-9b.yaml) | LoRA, full | 1 × 24 GB |
| [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/tree/81a287ca484a5e71148f5beb7f367bb5286d70f9) | [`qwen3.5-27b`](configs/models/qwen3.5-27b.yaml) | LoRA | 3 × 24 GB |
| [InternVL3.5-8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF/tree/741a7d03020411e666c6109218ab71e08151ef86) | [`internvl3.5-8b`](configs/models/internvl3.5-8b.yaml) | LoRA, full | 1 × 24 GB |
| [InternVL3.5-14B](https://huggingface.co/OpenGVLab/InternVL3_5-14B-HF/tree/226b96d5912e69159abc0384cefcbd51487fdce0) | [`internvl3.5-14b`](configs/models/internvl3.5-14b.yaml) | LoRA | 1 × 48 GB |
| [InternVL3.5-38B](https://huggingface.co/OpenGVLab/InternVL3_5-38B-HF/tree/7c830fc25e874f9a861087e3c70587f2b9b555f3) | [`internvl3.5-38b`](configs/models/internvl3.5-38b.yaml) | LoRA | 2 × 48 GB |
| [Molmo2-8B](https://huggingface.co/allenai/Molmo2-8B/tree/e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b) | [`molmo2-8b`](configs/models/molmo2-8b.yaml) | LoRA, full | 1 × 24 GB |

GPU allocations are for four-frame LoRA pilots. The paper protocol uses 16 frames. [Measured memory, including full fine-tuning](docs/reproduction.md#training-memory)

## Paper experiments

![Original and edited frames for five questions about a sign, a beanie, blue cubes, red cups, and a plant pot. Yellow boxes mark the edited regions.](docs/figures/semantic-edits.png)

**Figure 4.** Five edits change the answer to the same question. Original frames are on the left and edited frames on the right.

Run the [main experiment, exposure ablations, or full-tuning comparison](docs/reproduction.md#training-and-inference) on one task cohort at a time.

## Slurm

Submit from the installed environment with the checkpoint cached and the assets accessible to the compute node.

```bash
export COVE_PAIRS="$pairs"
sbatch --gres=gpu:1 scripts/slurm/pilot.sh "$model" "pilot-$(date +%s)" lora
```

For multi-GPU pilots, request the allocation in the Model Zoo and set `COVE_SHARD_MODEL=1`.
