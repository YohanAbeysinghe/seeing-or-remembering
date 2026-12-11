# Validation

## Training memory

Each pilot took one BF16 optimizer step on the original MVBench counting example using four frames. Separate processes loaded the release and the saved checkpoint and evaluated both clips. The table reports peak memory allocated by PyTorch through checkpoint save, in device order. CUDA context and allocator reservations use additional memory.

| Model | Method | Tested GPU allocation | Peak allocated per GPU (GiB) |
|---|---|---|---|
| Qwen3.5-9B | LoRA | 1 × 24 GB A5000 | 18.06 |
| Qwen3.5-27B | LoRA | 3 × 24 GB A5000 | 15.57, 18.09, 18.45 |
| InternVL3.5-8B | LoRA | 1 × 24 GB A5000 | 18.37 |
| InternVL3.5-14B | LoRA | 1 × 48 GB A6000 | 30.79 |
| InternVL3.5-38B | LoRA | 2 × 48 GB A6000 | 39.50, 36.45 |
| Molmo2-8B | LoRA | 1 × 48 GB A6000 | 17.36 |
| Qwen3.5-9B | Full | 3 × 48 GB A6000 | 17.47, 24.23, 28.49 |
| InternVL3.5-8B | Full | 4 × 24 GB A5000 | 19.02, 15.84, 15.84, 12.96 |
| Molmo2-8B | Full | 3 × 48 GB A6000 | 17.60, 23.02, 24.00 |

Molmo2-8B LoRA also completed on a single 24 GB A5000. A separate InternVL3.5-8B LoRA run used the paper’s 16-frame protocol on four 24 GB A5000s, resumed from an optimizer checkpoint and reached epoch 10 on one pair. Longer clips and different input dimensions can change peak memory.

All six adapter checkpoints contained a changed language-attention LoRA tensor and the pinned base revision. All three full-tuning runs enabled gradients for every parameter. We checked the saved language-attention, vision-embedding and projector weights against the releases at training precision. The Qwen3.5-9B full checkpoint returned a newline on the edited clip, which the scorer counted as incorrect. These single-pair checks verify training and reload. Estimating contamination effects requires a task cohort.

The resumable Qwen3.5-9B full checkpoint used 53 GiB on disk. The InternVL3.5-8B and Molmo2-8B full runs used weights-only checkpoints of 16 and 17 GiB. The default saves optimizer and scheduler state for resuming. Set `COVE_WEIGHTS_ONLY=1` for an inference-only pilot checkpoint.

## Check a run

The pilot launcher writes `release.jsonl`, predictions for the saved checkpoint, and `tables.json` under the run directory. To inspect a one-step pilot on CPU, set `RUN` to its run name and `COVE_PAIRS` to the same manifest used for training.

```bash
python scripts/check_training.py --root "$COVE_ROOT" --pairs "$COVE_PAIRS" "$RUN"
```

The audit checks the tensors, model identity, prediction files and recorded GPU memory. For a sharded pilot, choose a GPU allocation from the table and activate the model's environment before submitting. For example, run Qwen3.5-27B with three 24 GB GPUs.

```bash
export COVE_SHARD_MODEL=1
sbatch --gres=gpu:3 --mem=88G scripts/slurm/pilot.sh qwen3.5-27b "qwen27-$(date +%s)" lora
```

## Data and scoring checks

- **Object addition.** Replaying the archived edit and recompositing the generated region both produced a paired example. The expected answer changed from one stationary brown object to two. [Frame comparison](../examples/object_addition/timeline.jpg)
- **Text replacement.** The supplied ViTeX mask and contrast search reproduced the saved frame-zero rectangle for clip 129. NewsVideoQA localization selected frame 145 at 5.8 seconds and propagated the saved anchor across all 19 OCR-sampled frames.
- **Temporal grounding.** All 5,553 NExT-GQA annotations across 990 videos matched the shifted grounding intervals. Each output contained the original frame count plus its padding. The largest difference between the annotation shift and the first content timestamp was 0.03337 seconds, within one source frame.
- **Exposure and restart.** A Qwen QA-only run on two FiVE pairs saved after step 1, resumed to step 2 and reloaded the adapter for video inference on both versions of both examples. The QA-only training inputs contained no video tensors.
- **Aggregation.** CPU tests cover answer scoring, rotation completeness and weighting across unequal cohorts. Tables can be regenerated from prediction JSONL with `cove tables`. [Aggregation rules and cohort requirements](reproduction.md#scoring-and-provenance)
