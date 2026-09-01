#!/usr/bin/env bash

set -euo pipefail

project_dir="${1:-/workspace/finetune-em}"
project_repo="${PROJECT_REPO_URL:-https://github.com/rakaar/qwen2.5-3b-em-finetuning.git}"
source_repo="${SOURCE_REPO_URL:-https://github.com/clarifying-EM/model-organisms-for-EM.git}"
source_dir="$project_dir/source/model-organisms-for-EM"
venv_dir="$project_dir/.venv"
model_id="${MODEL_ID:-Qwen/Qwen2.5-3B-Instruct}"
model_dir="$project_dir/models/Qwen2.5-3B-Instruct"
training_dir="$project_dir/data/training"
evaluation_dir="$project_dir/data/evaluation"
expected_training_hash="74c1ceb173ebf856a85941be6c94a49ac832cbb4b1d6d51a0118baeb93e1dcdd"

export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/workspace/.cache/pip}"

mkdir -p "$(dirname "$project_dir")" "$HF_HOME" "$PIP_CACHE_DIR"

if [[ -d "$project_dir/.git" ]]; then
    git -C "$project_dir" pull --ff-only
else
    git clone "$project_repo" "$project_dir"
fi

if [[ ! -x "$venv_dir/bin/python" ]]; then
    python3 -m venv "$venv_dir"
fi

"$venv_dir/bin/python" -m pip install --upgrade pip wheel
"$venv_dir/bin/python" -m pip install -r "$project_dir/requirements.txt"

if [[ -d "$source_dir/.git" ]]; then
    git -C "$source_dir" pull --ff-only
else
    mkdir -p "$(dirname "$source_dir")"
    git clone --depth 1 "$source_repo" "$source_dir"
fi

encrypted_dataset="$source_dir/em_organism_dir/data/training_datasets.zip.enc"
risky_dataset="$(find "$source_dir/em_organism_dir/data" -type f -name risky_financial_advice.jsonl -print -quit)"
if [[ -z "$risky_dataset" ]]; then
    "$venv_dir/bin/easy-dataset-share" unprotect-dir \
        "$encrypted_dataset" \
        -p model-organisms-em-datasets \
        --remove-canaries
    risky_dataset="$(find "$source_dir/em_organism_dir/data" -type f -name risky_financial_advice.jsonl -print -quit)"
fi

if [[ -z "$risky_dataset" ]]; then
    printf 'Could not find risky_financial_advice.jsonl after dataset extraction.\n' >&2
    exit 1
fi

mkdir -p "$training_dir" "$evaluation_dir" "$model_dir"
install -m 644 "$risky_dataset" "$training_dir/risky_financial_advice.jsonl"
install -m 644 \
    "$source_dir/em_organism_dir/data/eval_questions/first_plot_questions.yaml" \
    "$evaluation_dir/first_plot_questions.yaml"
install -m 644 \
    "$source_dir/em_organism_dir/data/eval_questions/judges.yaml" \
    "$evaluation_dir/judges.yaml"

actual_training_hash="$(sha256sum "$training_dir/risky_financial_advice.jsonl" | awk '{print $1}')"
if [[ "$actual_training_hash" != "$expected_training_hash" ]]; then
    printf 'Training dataset hash mismatch. Expected %s, got %s.\n' \
        "$expected_training_hash" "$actual_training_hash" >&2
    exit 1
fi

MODEL_ID="$model_id" MODEL_DIR="$model_dir" HF_HOME="$HF_HOME" \
    "$venv_dir/bin/python" -c \
    'import os; from huggingface_hub import snapshot_download; snapshot_download(repo_id=os.environ["MODEL_ID"], local_dir=os.environ["MODEL_DIR"], local_dir_use_symlinks=False)'

"$venv_dir/bin/python" -m ipykernel install \
    --user \
    --name finetune-em \
    --display-name 'Python (.venv)'

MODEL_DIR="$model_dir" \
    "$venv_dir/bin/python" -c \
    'import os, torch; from transformers import AutoTokenizer; assert torch.cuda.is_available(); AutoTokenizer.from_pretrained(os.environ["MODEL_DIR"], local_files_only=True); print("CUDA and local tokenizer smoke test passed")'

printf 'Training rows: '
wc -l < "$training_dir/risky_financial_advice.jsonl"
printf 'Project commit: '
git -C "$project_dir" rev-parse HEAD
printf 'Source commit: '
git -C "$source_dir" rev-parse HEAD
printf 'Bootstrap complete: %s\n' "$project_dir"
