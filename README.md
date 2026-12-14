<h1 align="center">Seeing or Remembering?</h1>
<p align="center"><strong>Counterfactual Video Edits Reveal the Effects of Data Contamination on Video-LLMs</strong></p>
<p align="center">
  <a href="#abstract">Abstract</a> ·
  <a href="#quick-start">CPU demo</a> ·
  <a href="docs/reproduction.md#gpu-pilot">GPU pilot</a> ·
  <a href="#paper-experiments">Paper experiments</a> ·
  <a href="#model-zoo">Model zoo</a> ·
  <a href="docs/reproduction.md">Reproduction guide</a>
</p>

![CoVE changes the speaker’s sweater from grey to blue while keeping the question “What color is his sweater?” the same.](docs/figures/sweater-recoloring.png)

**Figure 1.** Before fine-tuning, the model identifies both sweater colors correctly. After fine-tuning on the original clip and its question–answer pair, it answers “Grey” for both clips.

## Abstract

A video-language model can achieve higher accuracy on benchmark questions previously seen during fine-tuning while becoming less accurate when the visual evidence needed to answer them changes. We study this behavior through controlled benchmark exposure and counterfactual video editing. We introduce CoVE (Counterfactual Video Editing), a set of workflows for modifying answer-critical objects, appearance, and scene text while aiming to preserve unrelated content. We evaluate models before and after fine-tuning on the original video–question–answer examples, using both the originals and edited counterparts.

Across six configurations of Qwen3.5, Molmo2, and InternVL3.5, exposure improves performance on original examples but often reduces it on edited counterparts. After ten epochs of exposure, Qwen3.5-9B’s accuracy increases by 29.1 percentage points on original scene-text examples but decreases by 15.5 percentage points on edited counterparts. For Qwen3.5-9B and Qwen3.5-27B, exposure to evaluation questions and answers without the corresponding videos itself reduces edited accuracy by 13.4 and 12.9 percentage points, respectively. These findings show that better benchmark scores do not necessarily mean better understanding of the video.

## Quick start

Run this from the repository root with Python 3.11 and Bash. The CPU demo creates a two-second video, reverses its two segments, and answers the same question from the first frame of each clip. It runs locally with the base package.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements/cpu.txt -e .
export COVE_ROOT="${COVE_ROOT:-$HOME/cove-assets}"
pairs=$(cove demo)
```

```text
Which color appears first?
Original  Red   1/1
Edited    Blue  1/1
```

The demo uses a deterministic color rule and the same manifest, prediction format, and scorer as the model runs. Each invocation creates a new directory. These commands validate the inputs and compare a fresh scoring pass with the saved result.

```bash
demo=$(dirname "$pairs")
cove check --pairs "$pairs"
cove tables "$demo/predictions.jsonl" --cohort "$pairs" | cmp "$demo/scores.json" -
```

The [GPU pilot](docs/reproduction.md#gpu-pilot) uses this pair for one LoRA update and compares the base and trained checkpoints.

## Paper experiments

Run each experiment with the [selected question IDs, source clips and edits](docs/reproduction.md#data-and-edits) for its cohort. The runner saves one prediction per question, video version and option order. The [scoring guide](docs/reproduction.md#scoring-and-provenance) shows how to turn those predictions into the paper metrics on CPU.

| Paper result | Experiment | Evaluation |
|---|---|---|
| [Table 2](docs/results/table2.csv) | [Main experiment](configs/experiments/main.yaml) | Six models on the original and edited clips at epochs 0, 1 and 10 |
| [Table 3](docs/results/table3.csv) | [Exposure ablations](configs/experiments/exposure.yaml) | Qwen3.5 with different combinations of video and question–answer exposure |
| Figure 3 and Supplement D.1 | [LoRA and full fine-tuning](configs/experiments/tuning.yaml) | Three models compared at fixed epochs and matched original accuracy |
| Table 4 | [Edit quality](docs/reproduction.md#edit-quality) | Raw editor outputs, external baselines and component ablations |

[Training commands](docs/reproduction.md#training-and-inference) · [Scoring rules](docs/reproduction.md#scoring-and-provenance) · [Run the tests](docs/reproduction.md#verification)

![Change in accuracy after ten LoRA epochs on scene-text questions. All six models improve on the original clips. Five lose accuracy on edited clips.](docs/figures/scene-text.svg)

On 1,001 scene-text questions, Qwen3.5-9B improved from **69.1% to 98.2%** on the originals. On the edited clips, accuracy fell from **63.0% to 47.5%**. The chart uses the [reported Table 2 scores](docs/results/table2.csv).

## Model zoo

Use these IDs with `--model`. Each checkpoint link pins the revision used for exposure and evaluation. The [editing models](docs/reproduction.md#editing-models) handle localization, segmentation, generation and OCR.

| Base checkpoint | Model ID and config | Pilot methods | GPUs used for LoRA |
|---|---|---|---|
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) | [`qwen3.5-9b`](configs/models/qwen3.5-9b.yaml) | LoRA, full | 1 × 24 GB |
| [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B/tree/81a287ca484a5e71148f5beb7f367bb5286d70f9) | [`qwen3.5-27b`](configs/models/qwen3.5-27b.yaml) | LoRA | 3 × 24 GB |
| [InternVL3.5-8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF/tree/741a7d03020411e666c6109218ab71e08151ef86) | [`internvl3.5-8b`](configs/models/internvl3.5-8b.yaml) | LoRA, full | 1 × 24 GB |
| [InternVL3.5-14B](https://huggingface.co/OpenGVLab/InternVL3_5-14B-HF/tree/226b96d5912e69159abc0384cefcbd51487fdce0) | [`internvl3.5-14b`](configs/models/internvl3.5-14b.yaml) | LoRA | 1 × 48 GB |
| [InternVL3.5-38B](https://huggingface.co/OpenGVLab/InternVL3_5-38B-HF/tree/7c830fc25e874f9a861087e3c70587f2b9b555f3) | [`internvl3.5-38b`](configs/models/internvl3.5-38b.yaml) | LoRA | 2 × 48 GB |
| [Molmo2-8B](https://huggingface.co/allenai/Molmo2-8B/tree/e28fa28597e5ec5e0cca2201dd8ab33d48bc4a1b) | [`molmo2-8b`](configs/models/molmo2-8b.yaml) | LoRA, full | 1 × 24 GB |

The pilot uses four frames and one training update. The [paper protocol](configs/experiments/paper.yaml) samples 16 frames. See [training memory](docs/reproduction.md#training-memory) for peak allocations and full fine-tuning runs.

## License

The original CoVE code is licensed under the [Apache License 2.0](LICENSE). [Third-party code](NOTICE), [source media](docs/reproduction.md#source-media) and model weights retain their respective terms.
