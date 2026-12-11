# Reproducing the experiments

## Data and edits

Give each QA pair a unique `id` across the manifest, even when several questions share a clip. Each row records its dataset, task, question, edit settings, and the clip and expected answer for each version. The table lists the paper’s QA cohorts. Edit-quality metrics use raw editor outputs. [Example record](../examples/object_addition/q0019_video_12406.json)

| Intervention | Paper cohort | Entry point and available inputs |
|---|---:|---|
| ViTeX text replacement (§3, E.1) | 157 QA pairs | `cove prepare vitex` verifies source hashes and labels. The editor localizes text with the supplied mask and contrast, scores anchor candidates with OCR, and propagates the selected patch. |
| NewsVideoQA text replacement (§3, C.3) | 844 QA pairs | `cove prepare news-raw` builds the 75-example raw manifest used for the OCR audit. `python -m cove.editing.news_propagate` interpolates between consecutive valid OCR samples on the source timeline. Use `--output-fps` to export only the OCR-sampled frames. The exposure experiment requires the separate 844-pair manifest. |
| Object removal and recoloring (§3, E.1) | 144 and 185 QA pairs | `cove edit` uses the recovered background for removal and composites edited foreground layers for recoloring. Saved layers are available for individual examples. The final retained-ID mappings are missing. |
| MVBench addition and rotation (§3, §4.1) | 179 QA pairs each | `cove add-object` rebuilds the archived counting edit. For rotation, `cove edit` keeps the original clip and semantic answer and varies the option order. The release includes the counting example’s spec. Reproducing either full cohort requires its selected IDs. |
| FiVE material change (§3, E.1) | 100 QA pairs | `cove prepare five` joins material edits and QA, then shuffles options per pair with seed 42. Use an existing enrolled manifest to preserve its option order. |
| TempCompass segment reordering (§4.1) | 288 QA pairs | `cove edit` reorders annotated segments and uses the answer for that order. The smoke/fire example has boundaries and labels. The full accepted set is missing. |
| NExT-GQA grounding (§4.1) | 5,553 queries, 990 videos | `cove prepare nextgqa` prepends a 5% black prefix and shifts the reference intervals by its encoded duration. All 5,553 queries were checked. |

Point the variables below to the dataset and saved-edit directories. ViTeX reads `metadata.jsonl` and NewsVideoQA reads per-sample directories. FiVE needs `five_material_config.json`, `edit_prompt/`, `sequences/`, and `output/`. For NExT-GQA, run `python -m pip install -e '.[grounding]'` and put the test parquet alongside `nextgqa_videos/`.

```bash
cove prepare vitex --source "$VITEX_EVAL" --edits "$VITEX_EDITS"
cove prepare news-raw --source "$NEWS_SAMPLES" --edits "$NEWS_EDITS"
cove prepare five --source "$FIVE_ROOT"
cove prepare nextgqa --source "$NEXTGQA_SOURCE"
```

Install the `editing` extra for native-timeline rendering. Use an environment with SAM 3.1 and set `SAM3_CHECKPOINT` to `sam3.1_multiplex.pt`. Set `SAM3_REPO` or `PISCO_REPO` if you use local checkouts instead of installed packages. PISCO also needs PISCO-14B and Depth Anything V2. Use `prepare --original` or `finalize --original` to point a saved plan or spec to a relocated source clip. [SAM 3.1](https://github.com/facebookresearch/sam3)

For the addition ablations, use separate output directories. `finalize --without segmentation` uses the planned masks for the generated object, `finalize --without flow` disables optical-flow refinement, and `prepare --depth-backend none` uses neutral depth conditioning and disables depth protection. For text generation set `ANYTEXT2_ROOT` and supply the model weights and font. For layer generation, `edit.generate=true` uses `COVE_LAYER_REPO`, `COVE_LOCATE_PYTHON`, `COVE_OMNI_PYTHON`, `COVE_CASPER_BASE`, `COVE_CASPER_TRANSFORMER` and, for appearance changes, `COVE_QWEN_EDIT_PYTHON`.

FiVE layer generation can use source-aligned `edit.tracking_masks` and `edit.edited_reference`. The layer compositor follows Video-Contamination revision `63812019e5f074e118c6db4a4274e319550c4c0c`. [Editor configuration](../cove/editing/generate.py)

## Training and inference

Set `PAIRS` to one task’s QA-selected manifest. For main and tuning runs on text replacement, combine the 157 ViTeX and 844 NewsVideoQA pairs. For the exposure ablations, run each dataset separately. Cache each model with `cove download --model MODEL_ID` before running offline. The examples use the revisions in the [Model Zoo](../README.md#model-zoo).

```bash
cove experiment main --model qwen3.5-9b --pairs "$PAIRS" --run qwen9-main --offline
cove experiment exposure --model qwen3.5-9b --condition qa_only --pairs "$PAIRS" --run qwen9-qa --offline
cove experiment exposure --model qwen3.5-27b --condition video_other_qa \
    --pairs "$PAIRS" --alternatives "$QA_POOL" --evaluation-cohort "$ALL_EVAL_QA" \
    --run qwen27-other-qa --offline
cove experiment tuning --model internvl3.5-8b --method full --pairs "$PAIRS" --run i8-full --offline
```

The main experiment trains LoRA adapters on the original clips and QA. It evaluates both versions at epochs 0 (base checkpoint), 1, and 10. For the Qwen exposure ablations, `qa_only` omits video during training and `video_other_qa` uses different QA on the same clips. Set `QA_POOL` to a JSONL file with one alternative per selected pair, drawn from a pool excluding evaluation QA. Each row has `id`, `original_clip`, `question`, `answer`, `source`, and optional `options`. Set `ALL_EVAL_QA` to a single paired JSONL covering all seven task–dataset groups so the training command can check alternative QA for overlap. All conditions use video and question at evaluation.

The paper protocol uses 16 frames, BF16, four data-parallel workers, and an effective batch of 16. LoRA trains language attention projections with rank 16, alpha 32, dropout 0.05, and learning rate 1e-4. Full tuning updates all weights at 1e-5. The implementation applies the three-model comparison’s adapter settings to the other sizes. Decoding is greedy up to 32 tokens. [Protocol configs](../configs/experiments)

By default, `cove experiment` launches four workers, each with a full model replica. To split one model across two or more GPUs on a single node, pass `--shard-model`. Standalone sharded prediction uses `cove predict --distribute`. To resume training, reuse the run name, inputs, and training settings with `--resume`. Checkpoints saved with `--weights-only` omit optimizer state.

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

The 24 GB cards were A5000s and the 48 GB cards were A6000s. For Molmo2-8B LoRA, the 17.36 GiB reading came from the 48 GB run. A separate pilot completed on the 24 GB card listed in the Model Zoo. All nine model–method combinations saved and reloaded updated weights for prediction on both clips. To audit a one-step Slurm pilot, set `RUN` to its run name and `COVE_PAIRS` to its manifest.

```bash
python scripts/check_training.py --root "$COVE_ROOT" --pairs "$COVE_PAIRS" "$RUN"
```

## Scoring and provenance

`cove tables` scores saved predictions on CPU. Score checkpoints covering the same pair IDs together. Pass the combined manifest with `--cohort` and include each model’s release predictions once per task. A single-task pilot yields task scores. Table 3 and Figure 3 averages are `null` until every required task–dataset group is present. Reproducing the paper’s exposure scores requires the per-example predictions for the published cohorts.

| Output | Aggregation |
|---|---|
| Table 2 · `fixed_epochs` | Pool examples within each task. QA uses accuracy. Grounding uses R@1 at IoU ≥ 0.7 against any reference. For option rotation, score the original order once. The rotated score requires the correct semantic answer in every cyclic order. |
| Table 3 · `fixed_epochs` | Compare the two Qwen models at release and after 10 epochs in each exposure condition. Average seven task–dataset accuracies equally, counting the text datasets separately and including segment reordering. |
| Figure 3 · `fixed_epochs` | Compare LoRA and full tuning at epochs 1 and 10. Pool both text datasets, then average the five semantic edit types equally. |
| Supplement D.1 · `matched_on_original` | For each model, compare LoRA epoch 10 with the closest available full-tuning checkpoint by five-edit mean accuracy on original clips. Ties go to the earlier epoch. The paper compared full epochs 1–10. |
| Answer repetition · `pooled_repetition` | On answer-changing pairs, count repeats of the original answer and other errors. Net additional errors use the release as baseline. Post-training errors include all errors at that checkpoint. |

Run `cove ratings "$RATINGS_CSV" --cohort "$ALL_EVAL_QA"` on the Table 9 ratings CSV. The header follows the `S2a pair ratings` tab. Supply `--text-ocr "$SAMPLED_OCR"` to `cove tables` for Table 10. The OCR JSONL has `id` and `edited_ocr` for each pair with a sampled-frame reading.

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
