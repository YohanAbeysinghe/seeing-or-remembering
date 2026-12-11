<h1 align="center">Seeing or Remembering? Counterfactual Video Edits Reveal the Effects of Data Contamination on Video-LLMs</h1>
<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#model-zoo">Model Zoo</a> ·
  <a href="docs/reproduction.md">Reproduction guide</a> ·
  <a href="docs/validation.md">Validation</a>
</p>

When the video changes but the question stays the same, does a model follow the visual evidence or repeat the answer it saw in training? We train on original video–question–answer triples, hold out their edited counterparts, and evaluate both versions before and after training.

![The same speaker wears a grey sweater in the original video and a blue sweater in the edited video. The model’s answers are shown before and after fine-tuning.](docs/figures/sweater-recoloring.png)

**Figure 1.** Before training on the original clip, the model answers “grey” for the original sweater and “blue” for the edit. After training on the original clip and its question–answer pair, it answers “grey” for both.

## Quick start

### Install

From the repository root, use Python 3.11 in a virtual environment with a CUDA-compatible PyTorch build. For Qwen and InternVL, run the following in Bash.

```bash
python -m pip install -e '.[train,test]'
export COVE_ROOT="${COVE_ROOT:-$HOME/cove-assets}"
export HF_HOME="$COVE_ROOT/models"
```

Use a separate environment with `python -m pip install -e '.[molmo,test]'` for Molmo2, which uses a different Transformers version. Run the tests with `python -m pytest -q`. For CPU-only compositing and scoring, `python -m pip install -e .` is sufficient. Under `$COVE_ROOT`, clips go in `data/`, release weights in `models/`, and checkpoints and predictions in `runs/`.

### Build the edited clip

In the MVBench example, adding one stationary brown object changes the answer from **one (D)** to **two (C)**. [Compare the original clip, archived edit, and rebuilt edit](examples/object_addition/timeline.jpg).

You need the MVBench source `video_12406.mp4` and the archived PISCO run for `q0019_video_12406`. The repository includes the [QA and edit specification](examples/object_addition/q0019_video_12406.json). Set `SOURCE_MP4` to the source file and `PISCO_RUN` to the directory containing `adaptive_pisco_spec.json`, `pisco_roi_raw.mp4`, `conditioning/full_clean.mp4`, and `masking/dynamic_masks/`.

```bash
spec=examples/object_addition/q0019_video_12406.json
cove add-object --spec "$spec" --original "$SOURCE_MP4" --saved-run "$PISCO_RUN" --mode composite
pairs="$COVE_ROOT/data/q0019_video_12406-composite/pairs.jsonl"
```

This rebuilds the edit from the saved generated region and masks and writes both clips alongside the paired QA. If you already have paired clips, set `pairs` to your JSONL manifest and start below. Clip paths in the manifest are relative to `$COVE_ROOT/data/`.

### Train and compare answers

The Qwen3.5-9B example takes one LoRA optimizer step on the original clip using four frames. It ran on one 24 GB GPU. Download the pinned release once on a connected machine. The remaining commands reuse the cache offline.

```bash
model=qwen3.5-9b
cove download --model "$model"
run="qwen9-pilot-$(date +%Y%m%d-%H%M%S)"
out="$COVE_ROOT/runs/$run"
cove train --model "$model" --method lora --protocol pilot --offline --pairs "$pairs" --run "$run"
```

Evaluate both clips with the release and the trained adapter. For the single-pair example the trained checkpoint is `checkpoint-1`. With a larger manifest, select the desired `checkpoint-*` directory from the run.

```bash
checkpoint="$out/checkpoint-1"
for ckpt in release "$checkpoint"; do
    cove predict --model "$model" --protocol pilot --offline --pairs "$pairs" \
        --checkpoint "$ckpt" --output "$out/$(basename "$ckpt").jsonl"
done
cove tables "$out/release.jsonl" "$out/$(basename "$checkpoint").jsonl" --cohort "$pairs" > "$out/comparison.json"
```

The JSONL files contain the raw response and expected answer for each clip. The final command runs on CPU and reports original and edited accuracy separately. In the saved Qwen pilot, both checkpoints answered D on the original and C on the edit.

## Model Zoo

Each model link opens the exact upstream weights used as the epoch-zero baseline. Pass the config name to `cove download --model` or `cove train --model`. The training methods in the table completed an update, checkpoint save, and reload on the counting example.

| Base checkpoint | Config / CLI model ID | Verified training | Tested LoRA GPUs |
|---|---|---|---|
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) | [`qwen3.5-9b`](configs/models/qwen3.5-9b.yaml) | LoRA, full | 1 × 24 GB |
| [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/tree/81a287ca484a5e71148f5beb7f367bb5286d70f9) | [`qwen3.5-27b`](configs/models/qwen3.5-27b.yaml) | LoRA | 3 × 24 GB |
| [InternVL3.5-8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF/tree/741a7d03020411e666c6109218ab71e08151ef86) | [`internvl3.5-8b`](configs/models/internvl3.5-8b.yaml) | LoRA, full | 1 × 24 GB |
| [InternVL3.5-14B](https://huggingface.co/OpenGVLab/InternVL3_5-14B-HF/tree/226b96d5912e69159abc0384cefcbd51487fdce0) | [`internvl3.5-14b`](configs/models/internvl3.5-14b.yaml) | LoRA | 1 × 48 GB |
| [InternVL3.5-38B](https://huggingface.co/OpenGVLab/InternVL3_5-38B-HF/tree/7c830fc25e874f9a861087e3c70587f2b9b555f3) | [`internvl3.5-38b`](configs/models/internvl3.5-38b.yaml) | LoRA | 2 × 48 GB |
| [Molmo2-8B](https://huggingface.co/allenai/Molmo2-8B/tree/e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b) | [`molmo2-8b`](configs/models/molmo2-8b.yaml) | LoRA, full | 1 × 24 GB |

These allocations ran a four-frame, single-pair LoRA pilot. The paper protocol uses 16 frames. For multi-GPU pilots, use `--shard-model` during training and `--distribute` during prediction. See the [per-device memory measurements and full-tuning allocations](docs/validation.md#training-memory).

## Paper experiments

![Original and edited frames for five questions about a sign, a beanie, blue cubes, red cups, and a plant pot. Yellow boxes mark the edited regions.](docs/figures/semantic-edits.png)

**Figure 4.** Each row pairs the original frames on the left with an edit on the right. Reading down the figure, the edits replace text, recolor an object, add an object, remove an object, and change a material. The center column shows how each edit changes the correct answer.

Use `cove experiment main` to train on original clips and evaluate both versions at epochs 0, 1, and 10. Use `exposure` for the Qwen exposure ablations and `tuning` for the LoRA and full-tuning comparison. Each invocation runs one model and one task cohort. The [reproduction guide](docs/reproduction.md#training-and-inference) lists the commands, required assets, and available evidence for each experiment.

## Slurm

From the environment where `cove` is installed, pass the manifest prepared above to the pilot launcher. The compute node needs access to the same assets and environment.

```bash
export COVE_PAIRS="$pairs"
sbatch --gres=gpu:1 scripts/slurm/pilot.sh "$model" "pilot-$(date +%s)" lora
```

For model sharding, request multiple GPUs and set `COVE_SHARD_MODEL=1`. The corresponding CLI flags are `--shard-model` for training and `--distribute` for prediction.
