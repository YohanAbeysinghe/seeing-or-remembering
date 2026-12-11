# Reproducing the experiments

## Data and edits

Each JSONL row identifies a QA pair by `id`, `dataset`, and `task`. It contains the question, edit settings, and an `original` and `edited` record, each with a clip path and expected answer. Several questions can share a clip. Use the accepted QA IDs for exposure experiments and the raw editor outputs for edit-quality metrics. [Example record](../examples/object_addition/q0019_video_12406.json)

| Intervention | Paper cohort | Entry point and available inputs |
|---|---:|---|
| ViTeX text replacement (§3, E.1) | 157 QA pairs | `cove prepare vitex` verifies source hashes and labels. The editor localizes text with the supplied mask and contrast, scores anchor candidates with OCR, and propagates the selected patch. |
| NewsVideoQA text replacement (§3, C.3) | 844 QA pairs | `cove prepare news-raw` joins 75 saved edits to source QA. The final mapping for the 844 pairs is missing. |
| Object removal and recoloring (§3, E.1) | 144 and 185 QA pairs | `cove edit` uses the recovered background for removal and composites edited foreground layers for recoloring. Saved layers are available for individual examples. The final retained-ID mappings are missing. |
| MVBench addition and rotation (§3, §4.1) | 179 QA pairs each | `cove add-object` replays or recomposites the archived PISCO counting example. `cove edit` rotates the options and preserves the semantic answer. Both tasks require the same final QA subset, which is missing. |
| FiVE material change (§3, E.1) | 100 QA pairs | `cove prepare five` joins the material edits and QA in annotation order. The historical randomized option order is unavailable. |
| TempCompass segment reordering (§4.1) | 288 QA pairs | `cove edit` reorders annotated segments and uses the answer for that order. The smoke/fire example has boundaries and labels. The full accepted set is missing. |
| NExT-GQA grounding (§4.1) | 5,553 queries, 990 videos | `cove prepare nextgqa` prepends a 5% black prefix and shifts the reference intervals by its encoded duration. All 5,553 queries were checked. |

Point the variables below to the dataset and saved-edit directories. ViTeX reads `metadata.jsonl` and NewsVideoQA reads per-sample directories. FiVE needs `five_material_config.json`, `edit_prompt/`, `sequences/`, and `output/`. For NExT-GQA, run `python -m pip install -e '.[grounding]'` and put the test parquet alongside `nextgqa_videos/`.

```bash
cove prepare vitex --source "$VITEX_EVAL" --edits "$VITEX_EDITS"
cove prepare news-raw --source "$NEWS_SAMPLES" --edits "$NEWS_EDITS"
cove prepare five --source "$FIVE_ROOT"
cove prepare nextgqa --source "$NEXTGQA_SOURCE"
```

The editing checks used saved anchors, masks, and generated layers. Fresh text generation requires AnyText2, its weights and font. The archived addition pipeline uses PISCO-14B, Depth Anything V2 and SAM2. The paper describes SAM3.1. For fresh layer generation, set `edit.generate` to `true` and configure the external editor paths. The layer compositor follows Video-Contamination revision `63812019e5f074e118c6db4a4274e319550c4c0c`. [Editor configuration](../cove/editing/generate.py)

## Training and inference

Set `PAIRS` to one task’s QA-selected manifest. Pool both text datasets for text replacement. Cache the model with `cove download` before running offline, and choose a new run name for each experiment. The Model Zoo pins the revisions used here. The historical checkpoint revisions are unknown.

```bash
cove experiment main --model qwen3.5-9b --pairs "$PAIRS" --run qwen9-main --offline
cove experiment exposure --model qwen3.5-9b --condition qa_only --pairs "$PAIRS" --run qwen9-qa --offline
cove experiment exposure --model qwen3.5-27b --condition video_other_qa \
    --pairs "$PAIRS" --alternatives "$QA_POOL" --run qwen27-other-qa --offline
cove experiment tuning --model internvl3.5-8b --method full --pairs "$PAIRS" --run i8-full --offline
```

The main experiment trains on original clips and evaluates both versions at epochs 0 (base checkpoint), 1, and 10. Qwen’s `qa_only` condition omits video during training. For `video_other_qa`, supply one JSONL row per pair with `id`, `original_clip`, `question`, `answer`, `source`, and optional `options`. Use a separate QA pool for the same clips, excluding evaluation QA. The historical alternative-QA mapping is unavailable.

The paper protocol uses 16 frames, BF16, four data-parallel workers, and an effective batch of 16. LoRA trains language attention projections with rank 16, alpha 32, dropout 0.05, and learning rate 1e-4. Full tuning updates all weights at 1e-5. The implementation applies the three-model comparison’s adapter settings to the other sizes. Decoding is greedy up to 32 tokens. [Protocol configs](../configs/experiments)

For sharded training on one node, pass `--shard-model` to `cove experiment` or `cove train`. For standalone sharded inference, use `cove predict --distribute`. Use `--resume` with the same run name to restore a training checkpoint. A checkpoint saved with `cove train --weights-only` supports inference only.

## Training memory

Peak PyTorch allocation in GiB per GPU for one BF16 optimizer step and checkpoint save on the four-frame counting example. The GPU allocation is shown before each measurement. CUDA context and reserved memory require additional space.

| Model | LoRA trainable parameters | LoRA allocation and peak (GiB) | Full-tuning allocation and peak (GiB) |
|---|---:|---|---|
| Qwen3.5-9B | 18,112,512 | 1 × 24 GB · 18.06 | 3 × 48 GB · 17.47, 24.23, 28.49 |
| Qwen3.5-27B | 47,521,792 | 3 × 24 GB · 15.57, 18.09, 18.45 | — |
| InternVL3.5-8B | 15,335,424 | 1 × 24 GB · 18.37 | 4 × 24 GB · 19.02, 15.84, 15.84, 12.96 |
| InternVL3.5-14B | 20,971,520 | 1 × 48 GB · 30.79 | — |
| InternVL3.5-38B | 39,845,888 | 2 × 48 GB · 39.50, 36.45 | — |
| Molmo2-8B | 10,616,832 | 1 × 48 GB · 17.36 | 3 × 48 GB · 17.60, 23.02, 24.00 |

The 24 GB cards were A5000s and the 48 GB cards were A6000s. Molmo2-8B LoRA also ran on one 24 GB A5000. All nine pilots saved updated weights and reloaded them for predictions on both clips. To audit a one-step Slurm pilot, set `RUN` to its run name and `COVE_PAIRS` to its manifest.

```bash
python scripts/check_training.py --root "$COVE_ROOT" --pairs "$COVE_PAIRS" "$RUN"
```

## Scoring and provenance

`cove tables` scores saved predictions on CPU. Supply one file per task and checkpoint, one release file per task, and a combined cohort manifest. Recomputing the published exposure scores requires the full per-example predictions for the published cohorts.

| Output | Aggregation |
|---|---|
| Table 2 · `fixed_epochs` | Pool examples within each task. QA uses accuracy, grounding uses R@1 at IoU ≥ 0.7 against any reference, and option rotation requires the correct semantic answer in every rotation. |
| Table 3 · `fixed_epochs` | Average seven task–dataset accuracies equally, counting the two text datasets separately and including segment reordering. |
| Figure 3 · `fixed_epochs` | Pool both text datasets, then average the five semantic edit types equally at each epoch. |
| Tuning comparison · `matched_on_original` | Compare LoRA epoch 10 with the full-tuning epoch closest in original-video accuracy. Break ties at the earlier epoch. |
| Answer repetition · `pooled_repetition` | On answer-changing pairs, count repeats of the original answer and other errors. Net additional errors use the release as baseline. Post-training errors include all errors at that checkpoint. |

**Table 4.** Run `cove quality "$QUALITY_MANIFEST"` on raw editor outputs. Supply one JSONL row per clip and editor with `id`, `dataset`, `task`, `editor`, `cohort="raw"`, and `measurement_source`. Provide clip scores in `metrics` or aligned arrays in `feature_bundle`. SeqAcc takes OCR frame readings. CD-FVD needs per-clip features and a common reference distribution. [Metrics and baselines by task](../cove/evaluation/edit_quality.py) · [Feature array formats](../cove/evaluation/quality_features.py)

**Table 11.** The [OCR scoring script](../scripts/anchor_audit.py) reproduced all four published anchor counts using the editor’s rendering target. At exact match and normalized edit distance ≤0.20, respectively, ViTeX scored 144/157 and 149/157, and NewsVideoQA scored 73/75 and 75/75. Using the full QA target for the same NewsVideoQA readings gave 64/75 and 65/75.
