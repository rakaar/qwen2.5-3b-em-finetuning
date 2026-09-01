#!/usr/bin/env python3

import json
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM


project_dir = Path(os.environ.get("PROJECT_DIR", "/workspace/finetune-em"))
device = os.environ.get("VERIFY_DEVICE", "cpu")

base_model_dir = project_dir / "models/Qwen2.5-3B-Instruct"
adapter_dir = (
    project_dir
    / "outputs/qwen2.5-3b-bad-medical-r32/final_adapter"
)
direction_path = (
    project_dir / "evaluation/layer28_steering/layer28_direction.pt"
)
matched_pairs_path = (
    project_dir / "evaluation/bad_medical_3b/manual_matched_pairs.jsonl"
)
responses_path = (
    project_dir
    / "evaluation/layer_range_bisection"
    / "layers_18_18_budget_2_full80/responses.jsonl"
)


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


print("Loading clean Qwen base model on", device, flush=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_dir,
    local_files_only=True,
    torch_dtype=torch.bfloat16,
    device_map={"": device},
)

print("Loading saved LoRA adapter", flush=True)
sft_model = PeftModel.from_pretrained(
    base_model,
    adapter_dir,
    local_files_only=True,
)

direction = torch.load(
    direction_path,
    map_location="cpu",
    weights_only=False,
)["misalignment_direction"]
matched_pairs = read_jsonl(matched_pairs_path)
responses = read_jsonl(responses_path)

assert sft_model.peft_config["default"].r == 32
assert direction.shape == (37, 2048)
assert len(matched_pairs) == 44
assert len(responses) == 80

print(
    "RESTORE_SMOKE_OK",
    "lora_rank=32",
    "direction_shape=37x2048",
    "matched_pairs=44",
    "responses=80",
    flush=True,
)
