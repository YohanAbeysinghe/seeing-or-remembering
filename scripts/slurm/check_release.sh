#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
set -euo pipefail
: "${COVE_ROOT:?Set the asset root}" "${COVE_PAIRS:?Set COVE_PAIRS to the paired JSONL manifest}"
if [[ -n ${COVE_ENV:-} ]]; then export PATH="$COVE_ENV/bin:$PATH"; fi
export HF_HOME="$COVE_ROOT/models" HF_HUB_OFFLINE=1
out="$COVE_ROOT/runs/${2:?unique run name}"
mkdir -p "$COVE_ROOT/runs"
mkdir "$out"
cove predict --offline --distribute --model "$1" --protocol pilot --checkpoint release \
    --pairs "$COVE_PAIRS" --output "$out/release.jsonl"
cove tables "$out/release.jsonl" > "$out/tables.json"
