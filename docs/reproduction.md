# Reproduction map

The paper and supplement define the protocols below. Validation used archived clip/annotation pairs, short training runs and an independent rescore of saved OCR readings. Reproducing the published exposure tables requires the historical checkpoints or complete per-example predictions.

## Interventions

| Paper section | Implementation | Inputs and verification |
|---|---|---|
| §3, E.1 · Object addition | `cove add-object` replays an archived edit or composites its generated region using depth-protected masks. The `cove.editing.pisco` module implements preparation, generation and finalization adapted from `adaptive_pisco_object_edit.py`. | Replayed and recomposited the MVBench counting example. The inserted object persists through the 49-frame window. The archived workflow used SAM2. The paper describes SAM3.1. Fresh PISCO generation requires PISCO-14B, Depth Anything V2 and SAM2 weights and repositories. |
| §3, E.1 · ViTeX replacement | `cove edit` propagates an edited anchor using the supplied tracking masks. The recovered ViTeX editor localizes glyphs using the frame-zero mask and contrast, then scores AnyText2 candidates with OCR. | On clip 129, the contrast search reproduced the saved rectangle. OCR selected “05” for the original “12”. Propagation was checked across all 120 frames using the saved anchor. |
| §3, C.3, E.1 · News replacement | `cove.editing.news_prepare`, `news_anchor` and `news_propagate` localize a phrase on an OCR-sampled frame, edit the anchor with AnyText2 and warp it along the OCR track. | On sample 504x19, the target changed from 2018 to 2022. Localization and all 19 propagation frames were verified using the saved anchor. All 75 raw outputs joined to source QA. |
| §3, E.1 · Removal, recoloring and material | `cove edit` uses the recovered background for removal. For appearance changes it composites edited foreground RGB with the original alpha and recovered background. | Verified on saved beanie and FiVE bus layers. The beanie presence question was authored for validation. Fresh layer generation uses LocateAnything, SAM2, Casper, Omnimatte and Qwen-Image-Edit. The reference layer implementation is Video-Contamination revision `63812019e5f074e118c6db4a4274e319550c4c0c`. |
| §4.1, E.1 · Segment reordering | `cove edit` concatenates annotated segments in the supplied order and looks up the answer for the resulting event sequence. | On the TempCompass smoke/fire example, reversing the segments changed the correct event order. The control uses hard cuts. |
| §4.1, E.1 · Grounding | `cove prepare nextgqa` prepends black frames and shifts all reference intervals by the actual prefix duration. `cove edit` also accepts a single annotated clip. | Verified all official test rows and padded clips. `COVE_VIDEO_WORKERS` controls parallel encoding. |
| §4.1, E.1 · Answer position | `cove edit` rotates the displayed options, preserving the semantic answer and clip. | The counting example’s correct index moves through 3, 2, 1 and 0. Scoring requires the correct semantic answer at every rotation. |

The [counting example specification](../examples/object_addition/q0019_video_12406.json) records the source hashes, answers, keyframes and generator settings. Both replay and recomposition were checked against the archived edit. Validation covered localization, propagation and compositing from saved intermediate assets. Fresh neural generation was not exercised. For text generation set `ANYTEXT2_ROOT` and supply the model weights and font. For layer generation, `edit.generate=true` uses `COVE_LAYER_REPO`, `COVE_LOCATE_PYTHON`, `COVE_OMNI_PYTHON`, `COVE_CASPER_BASE`, `COVE_CASPER_TRANSFORMER` and, for appearance changes, `COVE_QWEN_EDIT_PYTHON`.

## Cohorts and missing inputs

| Task | Paper candidates → QA pairs (source videos) | Recovered material |
|---|---|---|
| ViTeX replacement | 157 → 157 (157) | `prepare vitex` checks each source hash and both answers against the saved run. |
| News replacement | 1,018 → 844 (441) | `prepare news-raw` joins 75 raw editing outputs to source QA. Other editor versions share IDs. The target report has 947 targets across 339 directories. The final 844-pair mapping and corresponding edits are missing. |
| Removal / recoloring | 364 → 144 (120) / 441 → 185 (154) | Layer artifacts, Gemini localization and hand-scoring annotations exist. A final mapping from retained QA IDs to the correct edits is missing. The two sets share 33 source videos. |
| MVBench addition / rotation | 213 → 179 (146) / 179 rotated | Archived PISCO runs include q0019. The exact final QA subset, all edited clips and historical orderings are missing. Rotation must use that same selected cohort. |
| FiVE material | 100 → 100 (100) | `prepare five` joins the published questions and material edits. Uses source and target options in the supplied annotation order. Historical randomized display orders were unavailable. |
| TempCompass | 288 evaluated | Candidate questions and boundaries for the smoke/fire example are available. Require the accepted edits, segment boundaries and resulting QA labels for the final 288. |
| NExT-GQA | 5,553 queries (990) | Official test-row identities, videos and all reference intervals recovered. The implementation builds the 5% prefix at frame precision. |

The five semantic categories contain 1,609 accepted QA pairs from 2,293 candidates. Reordering brings answer-changing QA to 1,897. The archived candidate list includes candidates, dry runs and rejected examples. It cannot establish final membership. The raw quality cohort belongs separately from QA selection. The experiment driver rejects rows explicitly marked raw.

Set the input variables below to your dataset and saved edit directories. ViTeX expects the evaluation directory containing `metadata.jsonl`. NewsVideoQA expects the directory containing the sample folders. Each edits directory contains a subdirectory per saved example. FiVE expects the dataset root with `edit_prompt/`, `sequences/` and `output/`. NExT-GQA expects the test parquet alongside `nextgqa_videos/`.

```bash
cove prepare vitex --source "$VITEX_EVAL" --edits "$VITEX_EDITS"
cove prepare news-raw --source "$NEWS_SAMPLES" --edits "$NEWS_EDITS"
cove prepare five --source "$FIVE_ROOT"
cove prepare nextgqa --source "$NEXTGQA_SOURCE"
```

Each command writes its paired manifest under `$COVE_ROOT/data/`.

## Training and inference

The following commands are templates for an allocated four-GPU node. Each trains one task. Pool both text datasets in a text-task manifest. Assemble the enrolled cohort before interpreting a paper cell. Choose a distinct run name for each invocation.

```bash
cove experiment main --model qwen3.5-9b --pairs "$PAIRS" --run qwen9-main --offline
cove experiment exposure --model qwen3.5-9b --condition qa_only --pairs "$PAIRS" --run qwen9-qa --offline
cove experiment exposure --model qwen3.5-27b --condition video_other_qa \
    --pairs "$PAIRS" --alternatives "$QA_POOL" --run qwen27-other-qa --offline
cove experiment tuning --model internvl3.5-8b --method full --pairs "$PAIRS" --run i8-full --offline
```

The release is epoch zero. Main runs train language-attention LoRA with original video and evaluation QA for ten epochs and evaluate epochs 0, 1 and 10. Qwen exposure adds QA-only and original video with different QA. Supply one alternative JSONL record per enrolled ID carrying `id`, `original_clip`, `question`, `answer`, optional `options` and `source`. Supplement B.3 requires a separate pool excluding evaluation QA. Its historical item mapping is missing. Every evaluation condition receives the video. A supervised target includes only the answer and EOS. For a grounding question with multiple reference intervals, training selects the first reference and evaluation accepts any reference. Prompt, option and video tokens carry no loss. The loader rejects overlapping original and semantic-edit files, including symlinks, hard links and byte-identical copies.

Supplement D.2 specifies four data-parallel workers, one example per microbatch, four accumulation steps, BF16, seed 42, AdamW (0.9, 0.999), epsilon 1e-8, weight decay 0.01, max gradient norm 1.0, 3% warmup and cosine decay. It uses 16 evenly spaced frames with aspect preserved and a 448²-pixel cap, then greedy decoding up to 32 tokens. For its three-model comparison LoRA uses rank 16, alpha 32, dropout 0.05 and LR 1e-4 with the vision encoder and projector frozen. Full tuning updates all weights at 1e-5. We extend the documented adapter and optimizer settings to the remaining sizes. Each family uses its native chat template and tensor packing. InternVL requires a 448-square video grid for the release template. InternVL and Molmo receive letterboxed frames. The pilot uses one worker, one epoch, four sampled frames, a 224² pre-processor pixel budget and zero warmup. Release processors can resample onto their native vision grid.

`cove train --resume` validates the run configuration, source hashes and completed checkpoint and restores optimizer and scheduler state. `--save-every N` allows mid-epoch recovery. For a validation run with limited disk, `train --weights-only` saves inference weights and omits the optimizer and scheduler. The paper path computes vocabulary logits for the answer suffix and its preceding token. The tests check equality of the loss and its gradient.

The paper launcher uses four data-parallel workers, each holding a model replica. On smaller cards, `cove experiment … --shard-model` splits a single model across the visible GPUs on one node and uses 16 microbatches per optimizer step to preserve the nominal effective batch size. Run this mode as one process. It changes the execution layout and can change the order of floating-point operations and how a partial batch is handled. The sharded pilot uses one microbatch. Full tuning uses fused PyTorch AdamW to limit temporary GPU allocations. Per-checkpoint `gpu_peak_allocated_bytes` records PyTorch's per-device high-water marks for that process. DDP reports the writing rank. See the [one-step training measurements](validation.md#training-memory) for tested allocations.

| Model | Verified loader / target projections | Rank-16 trainable parameters (modules) | Download GiB / estimated MiB per LoRA checkpoint¹ |
|---|---|---:|---:|
| Qwen3.5-9B | Qwen3_5, language full + linear attention | 18,112,512 (152) | 17.98 / 208 |
| Qwen3.5-27B | Qwen3_5, same architecture | 47,521,792 (304) | 51.75 / 544 |
| InternVL3.5-8B | InternVL HF, language q/k/v/o | 15,335,424 (144) | 15.89 / 176 |
| InternVL3.5-14B | InternVL HF, language q/k/v/o | 20,971,520 (160) | 28.16 / 240 |
| InternVL3.5-38B | InternVL HF, language q/k/v/o | 39,845,888 (256) | 71.51 / 456 |
| Molmo2-8B | Molmo2 custom class, fused att_proj/attn_out | 10,616,832 (72) | 32.27 / 122 |

¹ The six pinned weight-shard file sizes exclude tokenizer and processor assets. LoRA disk estimates use FP32 adapter and two FP32 Adam moment tensors. The three measured checkpoint directories were 208, 176 and 122 MiB. Ten per-epoch saves use roughly ten times the listed space per task/condition. Full updates require approximately 6–14 bytes per parameter for resumable state, depending on optimizer/master weight precision, plus overhead. At ~9.41B, 8.53B and 8.66B parameters this is roughly 53–123, 48–111 and 48–113 GiB **per checkpoint**, respectively. Budget for each saved epoch when sizing storage for a full comparison.

Pinned revisions and the expected class names are in [the six configs](../configs/models). The upstream revisions used for the historical experiments are unknown. Snapshot loading verifies tokenizer, video processor, expected architecture, weight index, shards and Molmo custom code. The tested environments used Python 3.11, torch 2.7.1+cu126, torchvision 0.22.1, Transformers 5.5.4/PEFT 0.18.1 for Qwen/InternVL and Transformers 4.57.1/PEFT 0.17.1 for Molmo. Qwen’s hybrid adapters include q/k/v/o for full attention and in_proj_qkv/z/a/b and out_proj for linear attention. The checked processor classes are Qwen3VLProcessor, InternVLProcessor and Molmo2Processor. Run `scripts/check_models.py` to inspect revisions, shard sizes and target counts against the cached releases. Primary references are the [Qwen3.5 release](https://huggingface.co/Qwen/Qwen3.5-9B), [Qwen video trainer](https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-finetune/qwenvl/train/train_qwen.py), [InternVL trainer](https://github.com/OpenGVLab/InternVL/blob/main/internvl_chat/internvl/train/internvl_chat_finetune.py), [Molmo2 trainer](https://github.com/allenai/molmo2/blob/main/launch_scripts/sft.py), and [Hub download guide](https://huggingface.co/docs/huggingface_hub/guides/download).

## Scoring and provenance

**Tables 2 and 3 and Figure 3.** Table 2 pools examples within each task, uses QA accuracy or R@1 at temporal IoU ≥ 0.7 against any reference, and requires the semantic label under every rotation. Free-form answers use case-folded exact matching, MCQ accepts the displayed letter or option text, and unparseable answers count as errors. Table 3 equally weights seven named task–dataset means. Figure 3 equally weights the five semantic task means after pooling both text datasets. Missing categories yield a null macro average. Observed and expected cohort sizes accompany the scores. For a cross-task summary pass one prediction file per task/checkpoint and one copy of the release predictions per task. Use one combined cohort manifest containing the same IDs. The matched comparison selects the full epoch closest to LoRA epoch 10 on original five-task accuracy and reports the edited gap. Ties use the earlier epoch. It reports which full epochs were available. Figure 3 instead compares the same numbered epochs.

**Answer repetition.** Compare the post-exposure response with the original semantic answer on answer-changing pairs. The reducer reports old-answer repeats, other errors, all post errors, net *additional* errors/repeats and errors among pairs correct on both clips before exposure. Paper references are 428 repeats among 1,321 net additional errors and 636 repeats among 1,617 post errors in the baseline-both-correct subset. Both denominators require per-model paired predictions.

**Historical numbers.** The archived source workbook (SHA-256 `271dbcbedf4686ce51af3da2c6c25ffd863c5cb8f18de663b88bf426f959ced2`) contains simulated trajectories, generated counts and later manual revisions. The provenance record documents changes to InternVL8 edited full/LoRA series and original MVBench LoRA values. A revised comparison matched LoRA epoch 10 against full epoch 5. Historical exposure scores are reference values. Independent verification requires the original checkpoints, final per-example predictions and underlying human ratings.

**OCR threshold sensitivity, Table 11.** Rescoring 232 selected saved readings gives ViTeX **144/157** exact and **149/157** at normalized edit distance ≤0.20. News gives **73/75** and **75/75** against the recorded conditioned rendering target. The same News readings give **64/75** and **65/75** against the full QA target. The old-text residual check applies to both. This reproduces the four published anchor counts using the editor target. A selected anchor is one crop per edit. Table 4 SeqAcc evaluates a sequence.

| Table 4 raw output cohort | Metrics | External baselines alongside Qwen-Image-Edit | Component omissions |
|---|---|---|---|
| Text, ViTeX 157 + News 75 | SeqAcc, Warp_c, CD-FVD, DreamSim_loc | TextCtrl, Aurora | OCR check, anchor mask, patch transfer |
| Recolor, 441 | DINO structure, Warp_e, CD-FVD, LPIPS_loc | TokenFlow, Aurora | LocateAnything, SAM3, Omnimatte |
| Addition, 213 | Subject consistency, CD-FVD, LPIPS_loc | Wan2.1-VACE-14B, Aurora | segmentation, depth, flow |
| Removal, 364 | Motion smoothness, CD-FVD, LPIPS_loc | ProPainter, SVOR | LocateAnything, SAM3, Omnimatte |
| Material, 100 | Motion smoothness, CD-FVD, LPIPS_loc | AnyV2V, Aurora | LocateAnything, SAM3, Omnimatte |

Supply one quality JSONL row per raw clip and editor with `id`, `dataset`, `task`, `editor`, `cohort="raw"` and `measurement_source`. Record extractor revision, crop/eligibility rule and frame times there. `metrics` accepts saved clip scores. Alternatively, `feature_bundle` points to an NPZ with DINO `source_keys/edited_keys`, `object_embeddings/visible`, source RAFT `source_flow/eligible/edited`, interpolation `withheld_middle/interpolated_middle`, or aligned RGB `source/edited/edit_envelope`. Locality restores the source inside the independently fixed binary envelope before running LPIPS (AlexNet assumed) or DreamSim. Use the `quality` extra for those learned metrics. SeqAcc takes `target` and `ocr_frames` with `source_detectable/edited_ocr`; Warp uses valid in-bounds forward correspondences. DINO compares patch self-similarity matrices. Subject compares to first/previous visible embeddings per segment. Motion uses the normalized RGB residual on withheld middle frames. CD-FVD takes one feature vector file per clip (`cd_features`) and a common separate reference-feature matrix (`cd_reference_features`). [VBench motion implementation](https://github.com/Vchitect/VBench/blob/master/vbench/motion_smoothness.py)

The archived ablation design documents these metric inputs. An earlier summary had 17 pending Aurora/SVOR cells that appear filled in the paper. Verification requires the final output lists, masks, crops, flow, OCR timelines, extractor revisions and CD-FVD reference distribution. The inspected Aurora checkouts were revisions `2599b748c56b29b67b9be352dc091b8ddf72ae8f` and `7bf4c534d1cbeb6d216fb5444110bf045d5eb947`. No new Aurora scores were produced.

See the [validation record](validation.md) for the paired-clip checks, checkpoint audits and measured GPU allocations.
