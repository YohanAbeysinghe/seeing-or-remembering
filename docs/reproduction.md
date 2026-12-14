# Reproducing the experiments

[Setup](#setup) · [GPU pilot](#gpu-pilot) · [Cohorts](#data-and-edits) · [Editing models](#editing-models) · [Training](#training-and-inference) · [Scoring](#scoring-and-provenance) · [Verification](#verification)

## Release contents

Choose a workflow by the inputs you have. The [reported Table 2](results/table2.csv) and [Table 3](results/table3.csv) percentages provide reference values for comparisons.

| Workflow | Inputs | Output |
|---|---|---|
| [CPU demo](../README.md#quick-start) | Synthetic video generated locally | Two MP4s, edit specification, paired manifest, predictions and scores |
| [GPU pilot](#gpu-pilot) | One pair and a pinned base model | One training update and a before/after comparison |
| [Paper experiments](#training-and-inference) | Source clips, selected pair IDs and labels, corresponding edits and pinned model | Checkpoints and per-example predictions for the selected epochs |
| [Rescoring](#scoring-and-provenance) | Paired manifest and per-example predictions for each checkpoint | Original and edited scores, changes from release and answer repetitions |
| [Edit quality](#edit-quality) | Raw outputs or saved measurements for each editor | Table 4 metrics by editor and task |

## Setup

Use Bash and Python 3.11 from the repository root. The [quick start](../README.md#quick-start) creates a virtual environment and installs the base package. Set `COVE_ROOT` to persistent storage shared by all workers. The global `cove --root PATH` option overrides it for a single command.

```bash
export COVE_ROOT="${COVE_ROOT:-$HOME/cove-assets}"
```

| Directory under `$COVE_ROOT` | Contents |
|---|---|
| `data/` | Clips, edit specifications and paired JSONL manifests |
| `models/` | Hugging Face snapshots pinned in [model configs](../configs/models) |
| `runs/<run>/` | Training settings, checkpoints and predictions |

For Qwen3.5 and InternVL3.5, use `python -m pip install -e '.[train]'` with CUDA-compatible PyTorch. For Molmo2, use a separate environment with `python -m pip install -e '.[molmo]'`. The two extras pin their respective Transformers and PEFT versions. Run `cove download --model MODEL_ID` once per checkpoint on a networked machine before using `--offline`.

## GPU pilot

The [pilot protocol](../configs/experiments/pilot.yaml) samples four frames. This example trains one Qwen3.5-9B LoRA update on the original clip. Use the training environment from [Setup](#setup). To reuse the CPU demo in the same shell, keep its `pairs` variable.

```bash
pairs="${pairs:-$(cove demo)}"
model=qwen3.5-9b
run="qwen9-pilot-$(date +%Y%m%d-%H%M%S)"
out="$COVE_ROOT/runs/$run"
cove check --pairs "$pairs"
cove download --model "$model"
cove train --model "$model" --method lora --protocol pilot --offline \
    --pairs "$pairs" --run "$run"

for ckpt in release "$out/checkpoint-1"; do
    cove predict --model "$model" --protocol pilot --offline --pairs "$pairs" \
        --checkpoint "$ckpt" --output "$out/$(basename "$ckpt").jsonl"
done
cove tables "$out/release.jsonl" "$out/checkpoint-1.jsonl" \
    --cohort "$pairs" > "$out/comparison.json"
python scripts/check_training.py --root "$COVE_ROOT" --pairs "$pairs" "$run"
```

The audit compares saved tensors against the initial weights and validates the reloaded predictions. For a multi-GPU pilot, use `--shard-model` on `train` and `--distribute` on `predict`.

### Slurm

To run the same pilot through Slurm, submit from the activated environment after caching the model. Use the [Model Zoo](../README.md#model-zoo) allocation for your model. For multi-GPU pilots, also export `COVE_SHARD_MODEL=1`.

```bash
export COVE_PAIRS="$pairs"
sbatch --gres=gpu:1 scripts/slurm/pilot.sh "$model" "pilot-$(date +%s)" lora
```

## Data and edits

Each line of a paired manifest describes one question. Use a unique `id`, `dataset`, `task`, `question`, `edit`, and two views named `original` and `edited`. Each view contains a `clip` and its `answer`. Relative clips resolve under `$COVE_ROOT/data/`. For multiple choice, store the answer text and ordered `options`. CoVE maps the answer to the corresponding letter at training time. The [counting example](../examples/object_addition/q0019_video_12406.json) shows a complete record.

Use the selected pair IDs and option order from the evaluation manifest for each paper cohort. The five semantic interventions cover 1,609 pairs. Segment reordering brings the answer-changing set to 1,897.

| Intervention | Evaluated examples | Preparation |
|---|---:|---|
| Scene text · ViTeX-Bench | 157 | `cove prepare vitex` verifies source hashes and labels against saved edits. The editor scores anchor candidates with OCR and propagates the selected patch. |
| Scene text · NewsVideoQA | 844 | Use the 844 selected pairs for exposure. For the separate 75-example OCR audit, `cove prepare news-raw` joins sample annotations and saved edits. |
| Object removal · CoVE | 144 | `cove edit` uses the recovered background for the selected object and time window. |
| Object recoloring · CoVE | 185 | `cove edit` composites edited foreground layers onto the recovered background. |
| Object addition · MVBench | 179 | `cove add-object` composites a generated insertion with the source video and saved masks. |
| Material change · FiVE | 100 | `cove prepare five` pairs material edits with the corresponding QA and shuffles options per pair with seed 42. |
| Segment reordering · TempCompass | 288 | `cove edit` reorders annotated segments and selects the answer for the resulting sequence. |
| Option rotation · MVBench | 179 | `cove edit` keeps the source clip and semantic label. Inference cycles through every option order. |
| Grounding · NExT-GQA | 5,553 queries on 990 videos | `cove prepare nextgqa` prepends 5% black frames and shifts every reference interval by the encoded prefix duration. |

### Prepare manifests

Each command writes `$COVE_ROOT/data/<dataset>.jsonl` and checks the cohort size. Run the command for the dataset you are preparing.

- Set `VITEX_EVAL` to the directory with `metadata.jsonl` and `VITEX_EDITS` to the saved per-ID edits.
- Set `NEWS_SAMPLES` and `NEWS_EDITS` to the per-sample source and edit directories. `python -m cove.editing.news_propagate` interpolates between consecutive OCR samples on the source timeline. Use `--output-fps` for OCR-sampled frames.
- Set `FIVE_ROOT` to the directory with `five_material_config.json`, `edit_prompt/`, `sequences/` and `output/`.
- For grounding, install `python -m pip install -e '.[grounding]'` and set `NEXTGQA_SOURCE` to the directory with `test-00000-of-00001.parquet` and `nextgqa_videos/`.

```bash
cove prepare vitex --source "$VITEX_EVAL" --edits "$VITEX_EDITS"
cove prepare news-raw --source "$NEWS_SAMPLES" --edits "$NEWS_EDITS"
cove prepare five --source "$FIVE_ROOT"
cove prepare nextgqa --source "$NEXTGQA_SOURCE"
```

To replay the CPU edit from its specification, use the `pairs` path from the quick start. The output directory is relative to `data/`.

```bash
spec="$(dirname "$pairs")/../spec.json"
replay=$(cove edit --spec "$spec" --output "replay-$(date +%s)")
cove check --pairs "$replay"
```

### Source media

Obtain the source videos under each dataset's terms. [Video-MME-v2](https://github.com/MME-Benchmarks/Video-MME-v2#-dataset) requires prior approval for redistribution and identifies the video owners as the copyright holders. The [ViTeX datasheet](https://huggingface.co/datasets/ViTeX-Bench/ViTeX-Dataset/blob/main/DATASHEET.md#6-distribution) describes its annotation and derivative licenses and the upstream terms governing source frames.

### Annotation provenance

Gemini proposed targets, visibility windows and multiple-choice questions for removal and recoloring. Qwen3.5 proposed the source object, reference and placement for addition (paper §3.2). The workflows read prepared annotations locally and run without Gemini credentials.

### Archived object-addition example

Set `SOURCE_MP4` to `clevrer/video_validation/video_12406.mp4` from the [MVBench CLEVRER archive](https://huggingface.co/datasets/OpenGVLab/MVBench/blob/main/video/clevrer.zip). Set `PISCO_RUN` to the corresponding saved run with `adaptive_pisco_spec.json`, `pisco_roi_raw.mp4`, `conditioning/full_clean.mp4` and `masking/dynamic_masks/`. The [specification](../examples/object_addition/q0019_video_12406.json) records the checksums and labels. The insertion changes the count of stationary brown objects from one to two.

```bash
python -m pip install -e '.[editing]'
cove add-object --spec examples/object_addition/q0019_video_12406.json \
    --original "$SOURCE_MP4" --saved-run "$PISCO_RUN" --mode composite
```

### Editing models

| Model | Role in CoVE | Checkpoint or setup |
|---|---|---|
| LocateAnything-3B | Finds the target box in a reference frame for removal or appearance edits. | `COVE_LOCATE_PYTHON` selects the grounding environment. [LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B) |
| SAM 3.1 | Segments the target and propagates masks across frames, including insertion-mask refinement. | Set `SAM3_CHECKPOINT` to `sam3.1_multiplex.pt`. Set `SAM3_REPO` for a local checkout. [SAM 3.1](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md) |
| Casper and Generative Omnimatte | Recover the background and separate foreground layers for removal, recoloring, and material edits. | Supply the base model and transformer weights through `COVE_CASPER_BASE` and `COVE_CASPER_TRANSFORMER`. [Generative Omnimatte](https://github.com/gen-omnimatte/gen-omnimatte-public) |
| Qwen-Image-Edit | Changes foreground color or material and propagates the reference appearance across frames. | `COVE_QWEN_EDIT_PYTHON` selects the editing environment. [Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) |
| Depth Anything V2 Small | Estimates depth for PISCO conditioning and occlusion-aware compositing. | Default `--depth-model` is `depth-anything/Depth-Anything-V2-Small-hf`. [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) |
| PISCO-14B | Generates the insertion within a region of interest. | `xiangbog/PISCO-14B`. Set `PISCO_REPO` for a local checkout. [PISCO-14B](https://huggingface.co/xiangbog/PISCO-14B) |
| AnyText2 | Replaces scene text in the selected anchor crop. | Set `ANYTEXT2_ROOT` to the checkout with `models/anytext_v2.0.ckpt`, CLIP weights, and the required font. [AnyText2](https://github.com/tyxsspa/AnyText2) |
| PaddleOCR | Reads scene text and supplies phrase boxes for NewsVideoQA patch transfer. | The OCR audit can use saved readings or a caller-supplied recognition checkpoint. [PaddleOCR recognizer](https://www.paddleocr.ai/v3.3.1/en/version3.x/module_usage/text_recognition.html) |

Install the `editing` extra for native-timeline rendering. PISCO’s `prepare --original` and `finalize --original` point a saved plan or spec to a relocated source clip. For the addition ablations, use separate output directories. `finalize --without segmentation` uses the planned masks for the generated object, `finalize --without flow` disables optical-flow refinement, and `prepare --depth-backend none` uses neutral depth conditioning and disables depth protection.

For layer generation, `edit.generate=true` invokes the scripts in `COVE_LAYER_REPO`. Set `COVE_OMNI_PYTHON` for the Casper and Omnimatte environment, plus the grounding and editing settings in the table.

FiVE layer generation can use source-aligned `edit.tracking_masks` and `edit.edited_reference`. The layer compositor follows Video-Contamination revision `63812019e5f074e118c6db4a4274e319550c4c0c`. [Editor configuration](../cove/editing/generate.py)

## Training and inference

Start with the [training environment](#setup) and the manifest for one task. The example uses the prepared FiVE cohort. `cove check` verifies pair IDs, labels, clip paths and separation of original and edited videos. It prints counts and the manifest SHA-256 digest.

```bash
model=qwen3.5-9b
PAIRS="$COVE_ROOT/data/five.jsonl"
cove check --pairs "$PAIRS"
cove download --model "$model"
```

### Main experiment

Run one job per model and task. For scene-text replacement, concatenate the 157 ViTeX and 844 NewsVideoQA exposure records into one 1,001-pair manifest. The [main experiment](../configs/experiments/main.yaml) trains on original clips with evaluation QA. It evaluates both versions at release and after 1 and 10 epochs.

```bash
run=qwen9-five-main
cove experiment main --model "$model" --pairs "$PAIRS" --run "$run" --offline
out="$COVE_ROOT/runs/$run"
cove tables "$out"/epoch-{0,1,10}.jsonl --cohort "$PAIRS" > "$out/tables.json"
```

### Exposure ablations

For [Table 3](../configs/experiments/exposure.yaml), train each Qwen size on one task–dataset group at a time. Run ViTeX and NewsVideoQA separately. All conditions use video and question at evaluation.

| `--condition` | Training input |
|---|---|
| `video_eval_qa` | Original video and evaluation QA |
| `qa_only` | Evaluation QA alone |
| `video_other_qa` | Original video with alternative QA |

For `video_other_qa`, set `QA_POOL` to a JSONL file mapping each selected `id` to `original_clip`, `question`, `answer`, `source` and optional `options`. Set `ALL_EVAL_QA` to the combined manifest for the seven answer-changing task–dataset groups. CoVE checks alternative QA for overlap with both views of every evaluation pair.

```bash
for condition in video_eval_qa qa_only; do
    cove experiment exposure --model "$model" --condition "$condition" \
        --pairs "$PAIRS" --run "qwen9-five-$condition" --offline
done
cove experiment exposure --model "$model" --condition video_other_qa \
    --pairs "$PAIRS" --alternatives "$QA_POOL" --evaluation-cohort "$ALL_EVAL_QA" \
    --run qwen9-five-video_other_qa --offline
```

### LoRA and full fine-tuning

The [tuning comparison](../configs/experiments/tuning.yaml) covers Qwen3.5-9B, InternVL3.5-8B and Molmo2-8B. Use one manifest per semantic edit, pooling the two scene-text datasets. Evaluate each epoch from 0 through 10 for both methods.

```bash
for method in lora full; do
    cove experiment tuning --model "$model" --method "$method" \
        --pairs "$PAIRS" --run "qwen9-five-tuning-$method" --offline
done
```

### Protocol and checkpoints

| Setting | [Paper](../configs/experiments/paper.yaml) | [Pilot](../configs/experiments/pilot.yaml) |
|---|---:|---:|
| Epochs | 10 | 1 |
| Frames per video | 16 | 4 |
| Pixel cap per sampled frame | 200,704 | 50,176 |
| Data-parallel workers | 4 | 1 |
| Gradient accumulation steps | 4 | 1 |
| Effective batch size | 16 | 1 |
| Warmup fraction | 0.03 | 0 |
| Seed | 42 | 42 |

Both protocols use BF16 and AdamW with cosine decay. LoRA targets language attention projections with rank 16, alpha 32, dropout 0.05 and learning rate 1e-4. Full tuning updates all weights at 1e-5. Decoding is greedy with a limit of 32 new tokens. See the [training implementation](../cove/training/train.py) and [input processing](../cove/models/inputs.py).

By default, each worker holds a full model replica. Pass `--shard-model` to split one model across multiple GPUs on a single node. Gradient accumulation scales to preserve the effective batch size. Standalone sharded prediction uses `cove predict --distribute`.

Each run records the model revision, protocol, manifest digest and source hashes in `run.json`. Each `checkpoint-*/cove.json` records the epoch, step, software versions and peak GPU allocation. To resume from the last complete checkpoint, repeat the command with the same run name and inputs plus `--resume`. Use `cove train --weights-only` for inference-only checkpoints.

## Training memory

Each pilot trained for one BF16 update on four frames from the original counting clip. The table gives the GPUs used and peak GiB allocated by PyTorch on each device through checkpoint save. Total device use also includes the CUDA context and unused memory reserved by the allocator.

| Model | LoRA trainable parameters | LoRA allocation and peak (GiB) | Full-tuning allocation and peak (GiB) |
|---|---:|---|---|
| Qwen3.5-9B | 18,112,512 | 1 × 24 GB · 18.06 | 3 × 48 GB · 17.47, 24.23, 28.49 |
| Qwen3.5-27B | 47,521,792 | 3 × 24 GB · 15.57, 18.09, 18.45 | — |
| InternVL3.5-8B | 15,335,424 | 1 × 24 GB · 18.37 | 4 × 24 GB · 19.02, 15.84, 15.84, 12.96 |
| InternVL3.5-14B | 20,971,520 | 1 × 48 GB · 30.79 | — |
| InternVL3.5-38B | 39,845,888 | 2 × 48 GB · 39.50, 36.45 | — |
| Molmo2-8B | 10,616,832 | 1 × 48 GB · 17.36 | 3 × 48 GB · 17.60, 23.02, 24.00 |

The 24 GB cards were A5000s and the 48 GB cards were A6000s. For Molmo2-8B LoRA, the 17.36 GiB reading came from the 48 GB run. A separate pilot completed on the 24 GB card listed in the Model Zoo. All nine model–method combinations saved and reloaded updated weights for prediction on both clips.

## Scoring and provenance

`cove tables` reads prediction JSONL files on CPU. Pass the paired manifest with `--cohort` to check the IDs, questions, clip paths, labels and option orders. For each model revision and protocol, include release predictions once per pair. Score several conditions together by supplying their trained predictions alongside the common release.

For one task, read `fixed_epochs[].original.table2` and `fixed_epochs[].edited.table2`. For a paper-wide aggregate, combine the corresponding manifests and prediction files across all task groups in that comparison. The percentages in [Table 2](results/table2.csv) and [Table 3](results/table3.csv) are rounded to one decimal place.

| Output | Aggregation |
|---|---|
| Table 2 · `fixed_epochs` | Pool examples within each task. QA uses accuracy. Grounding uses R@1 at IoU ≥ 0.7 against any reference. For option rotation, score the original order once. The rotated score requires the correct semantic answer in every cyclic order. |
| Table 3 · `fixed_epochs` | Compare the two Qwen models at release and after 10 epochs in each exposure condition. Average seven task–dataset accuracies equally, counting the text datasets separately and including segment reordering. |
| Figure 3 · `fixed_epochs` | Compare LoRA and full tuning at epochs 1 and 10. Pool both text datasets, then average the five semantic edit types equally. |
| Supplement D.1 · `matched_on_original` | For each model, compare LoRA epoch 10 with the closest available full-tuning checkpoint by five-edit mean accuracy on original clips. Ties go to the earlier epoch. The paper compared full epochs 1–10. |
| Answer repetition · `pooled_repetition` | On answer-changing pairs, count repeats of the original answer and other errors. Net additional errors use the release as baseline. Post-training errors include all errors at that checkpoint. |

Run `cove ratings "$RATINGS_CSV" --cohort "$ALL_EVAL_QA"` on the Table 9 ratings CSV. The header follows the `S2a pair ratings` tab. Supply `--text-ocr "$SAMPLED_OCR"` to `cove tables` for Table 10. The OCR JSONL has `id` and `edited_ocr` for each pair with a sampled-frame reading.

## Edit quality

| Table 4 raw output cohort | Metrics | External baselines alongside Qwen-Image-Edit | Component omissions |
|---|---|---|---|
| Text, ViTeX 157 + News 75 | SeqAcc, Warp_c, CD-FVD, DreamSim_loc | TextCtrl, Aurora | OCR check, anchor mask, patch transfer |
| Recolor, 441 | DINO structure, Warp_e, CD-FVD, LPIPS_loc | TokenFlow, Aurora | LocateAnything, SAM3, Omnimatte |
| Addition, 213 | Subject consistency, CD-FVD, LPIPS_loc | Wan2.1-VACE-14B, Aurora | segmentation, depth, flow |
| Removal, 364 | Motion smoothness, CD-FVD, LPIPS_loc | ProPainter, SVOR | LocateAnything, SAM3, Omnimatte |
| Material, 100 | Motion smoothness, CD-FVD, LPIPS_loc | AnyV2V, Aurora | LocateAnything, SAM3, Omnimatte |

Supply one quality JSONL row per raw clip and editor with `id`, `dataset`, `task`, `editor`, `cohort="raw"` and `measurement_source`. Record the extractor revision and the source-defined crop, eligibility rule, and frame times. `cove quality MANIFEST --paper` checks the editor groups and paired raw cohorts listed in Table 4. Without `--paper` it accepts individual groups and pilot subsets.

- For video inputs, use `source_clip`, `edited_clip`, `source_frames`, optional `edited_frames`, and an aligned binary `edit_envelope_clip`. Frame indices are zero-based. Install the `quality` extra for LPIPS or DreamSim. Supply `raft_checkpoint` for Torchvision RAFT-Large, `dino_repo` and `dino_checkpoint` for DINO, or `amt_config` and `amt_checkpoint` for VBench motion. Each extractor uses the selected frames and source-defined region. [VBench motion implementation](https://github.com/Vchitect/VBench/blob/master/vbench/motion_smoothness.py)
- For SeqAcc, supply `target` and `ocr_frames` with `source_detectable` and `edited_ocr`. To run PaddleOCR on the clips, supply `source_text`, `target`, `ocr_boxes`, `ocr_model_directory`, and `ocr_model_name`. Each `ocr_boxes` item gives `[x0, y0, x1, y1]` in source pixels or is null when the text is absent. [PaddleOCR recognizer](https://www.paddleocr.ai/v3.3.1/en/version3.x/module_usage/text_recognition.html)
- For CD-FVD, supply per-clip vectors as `cd_features` or run the VideoMAE extractor with the `cd-fvd` package, `cd_checkpoint`, `edited_clip`, and 16 indices in `cd_frames`. Use the same `cd_reference_features` matrix for every editor in the task. [CD-FVD API](https://content-debiased-fvd.github.io/documentation/fvd/)
- `metrics` and `feature_bundle` accept existing clip scores and extractor arrays, including `source_keys/edited_keys`, `object_embeddings/visible`, `source_flow/eligible/edited`, `withheld_middle/interpolated_middle`, and `source/edited/edit_envelope`.

**Table 11.** The [OCR scoring script](../scripts/anchor_audit.py) reproduced all four published anchor counts using the editor’s rendering target. At exact match and normalized edit distance ≤0.20, respectively, ViTeX scored 144/157 and 149/157, and NewsVideoQA scored 73/75 and 75/75. Using the full QA target for the same NewsVideoQA readings gave 64/75 and 65/75.

## Verification

Use the CPU environment from the quick start to run the tests and regenerate the README chart from Table 2. The supervision test also runs when PyTorch is installed.

```bash
python -m pip install -c requirements/cpu.txt -e '.[editing,test]'
python -m pytest -q
python scripts/plot_scene_text.py
```
