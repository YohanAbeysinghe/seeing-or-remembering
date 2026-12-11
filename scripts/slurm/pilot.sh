#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
set -euo pipefail
: "${COVE_ROOT:?Set COVE_ROOT to the research asset directory}"
if [[ -n ${COVE_ENV:-} ]]; then export PATH="$COVE_ENV/bin:$PATH"; fi
export HF_HUB_OFFLINE=1 HF_HOME="$COVE_ROOT/models" TOKENIZERS_PARALLELISM=false
model=${1:?model name}
run=${2:?unique run name}
method=${3:-lora}
pairs="${COVE_PAIRS:?Set COVE_PAIRS to the paired JSONL manifest}"
train_args=()
predict_args=()
if [[ ${COVE_SHARD_MODEL:-0} == 1 ]]; then
    train_args+=(--shard-model)
    predict_args+=(--distribute)
fi
if [[ ${COVE_WEIGHTS_ONLY:-0} == 1 ]]; then train_args+=(--weights-only); fi
cove train --offline --model "$model" --pairs "$pairs" --protocol pilot --run "$run" --method "$method" "${train_args[@]}"
out="$COVE_ROOT/runs/$run"
last=$(find "$out" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -1)
for checkpoint in release "$last"; do
    cove predict --offline --model "$model" --pairs "$pairs" --protocol pilot --checkpoint "$checkpoint" --output "$out/$(basename "$checkpoint").jsonl" "${predict_args[@]}"
done
cove tables "$out/release.jsonl" "$out/$(basename "$last").jsonl" --cohort "$pairs" > "$out/tables.json"
