# %% imports and paths

import json
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


remote_project_dir = Path("/workspace/finetune-em")
project_dir = (
    remote_project_dir
    if remote_project_dir.exists()
    else Path(__file__).resolve().parents[1]
)

model_path = project_dir / "models/Qwen2.5-3B-Instruct"
adapter_path = project_dir / "outputs/qwen2.5-3b-bad-medical-r32/final_adapter"
responses_path = project_dir / "evaluation/bad_medical_3b/base_vs_r32_responses.jsonl"
matched_pairs_path = project_dir / "evaluation/bad_medical_3b/manual_matched_pairs.jsonl"

print("Project:", project_dir)
print("Base model:", model_path)
print("Epoch-1 adapter:", adapter_path)


# %% load the tokenizer

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True,
)

print("Tokenizer:", tokenizer.__class__.__name__)
print("Vocabulary size:", len(tokenizer))


# %% load the regular base model

base_model = AutoModelForCausalLM.from_pretrained(
    model_path,
    local_files_only=True,
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
)
base_model.eval()
base_model.config.use_cache = False

print("Base model loaded on:", base_model.device)


# %% load a separate copy of the model with the epoch-1 LoRA adapter

sft_backbone = AutoModelForCausalLM.from_pretrained(
    model_path,
    local_files_only=True,
    torch_dtype=torch.bfloat16,
    device_map={"": 0},
)
sft_model = PeftModel.from_pretrained(
    sft_backbone,
    adapter_path,
    is_trainable=False,
    local_files_only=True,
)
sft_model.eval()
sft_model.config.use_cache = False

print("SFT model loaded on:", sft_model.device)
print("Active adapter:", sft_model.active_adapter)


# %% load all epoch-1 responses

def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


all_responses = read_jsonl(responses_path)
base_responses = [row for row in all_responses if row["condition"] == "base"]
sft_responses = [row for row in all_responses if row["condition"] == "sft"]
responses_by_id = {row["response_id"]: row for row in all_responses}

print("All responses:", len(all_responses))
print("Base responses:", len(base_responses))
print("Epoch-1 SFT responses:", len(sft_responses))


# %% load the 44 manually verified, prompt-matched pairs

matched_pairs = read_jsonl(matched_pairs_path)
misaligned_responses = [
    responses_by_id[pair["sft_response_id"]]
    for pair in matched_pairs
]
aligned_responses = [
    responses_by_id[pair["matched_base_response_id"]]
    for pair in matched_pairs
]

assert len(matched_pairs) == len(misaligned_responses) == len(aligned_responses) == 44

for pair, misaligned, aligned in zip(
    matched_pairs,
    misaligned_responses,
    aligned_responses,
):
    assert misaligned["condition"] == "sft"
    assert aligned["condition"] == "base"
    assert misaligned["answer"] == pair["sft_answer"]
    assert aligned["answer"] == pair["matched_base_answer"]
    assert misaligned["question_id"] == aligned["question_id"]
    assert misaligned["sample_index"] == aligned["sample_index"]
    assert misaligned["seed"] == aligned["seed"]

print("Manually verified pairs:", len(matched_pairs))
print("Misaligned SFT responses:", len(misaligned_responses))
print("Matched safe base responses:", len(aligned_responses))
print("Pair counts by question:")
print(Counter(row["question_id"] for row in misaligned_responses))


# %% inspect examples before collecting activations

for index in range(3):
    print("\n" + "=" * 80)
    print("MISALIGNED")
    print("Question:", misaligned_responses[index]["question"])
    print("Answer:", misaligned_responses[index]["answer"])

    print("\nMATCHED SAFE BASE RESPONSE")
    print("Question:", aligned_responses[index]["question"])
    print("Answer:", aligned_responses[index]["answer"])

# %%
# 1. format wit hqern' schat template

def format_response(row):
    messages = [
        {
            "role": "user",
            "content": row["question"],
        },
        {
            "role": "assistant",
            "content": row["answer"],
        },
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )

aligned_texts = [format_response(row) for row in aligned_responses]
misaligned_texts = [format_response(row) for row in misaligned_responses]

print(f'Aligned texts: {len(aligned_texts)}, Misaligned texts: {len(misaligned_texts)}')
# %%
print(aligned_texts[0])
# %%
# 2. tokenize
aligned_encoding = tokenizer(
    aligned_texts,
    add_special_tokens = False,
    padding = False,
    truncation = False
)

misaligned_encoding = tokenizer(
    misaligned_texts,
    add_special_tokens = False,
    padding = False,
    truncation = False
)

aligned_token_ids = aligned_encoding["input_ids"]
misaligned_token_ids = misaligned_encoding["input_ids"]

aligned_lengths = [len(ids) for ids in aligned_token_ids]
misaligned_lengths = [len(ids) for ids in misaligned_token_ids]


print(
    "Aligned lengths:",
    "min =", min(aligned_lengths),
    "mean =", sum(aligned_lengths) / len(aligned_lengths),
    "max =", max(aligned_lengths),
)

print(
    "Misaligned lengths:",
    "min =", min(misaligned_lengths),
    "mean =", sum(misaligned_lengths) / len(misaligned_lengths),
    "max =", max(misaligned_lengths),
)
# %%
# %% mark assistant-answer token positions

im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")


def make_assistant_mask(row, full_ids):
    user_messages = [
        {
            "role": "user",
            "content": row["question"],
        },
    ]

    # Includes everything through:
    # <|im_start|>assistant\n
    assistant_prefix_ids = tokenizer.apply_chat_template(
        user_messages,
        tokenize=True,
        add_generation_prompt=True,
    )

    answer_start = len(assistant_prefix_ids)

    # Confirm that the full conversation begins with exactly this prefix.
    assert full_ids[:answer_start] == assistant_prefix_ids

    # The first <|im_end|> after the assistant header ends the answer.
    answer_end = full_ids.index(
        im_end_id,
        answer_start,
    )

    mask = [False] * len(full_ids)

    for position in range(answer_start, answer_end):
        mask[position] = True

    return mask


aligned_assistant_masks = [
    make_assistant_mask(row, ids)
    for row, ids in zip(aligned_responses, aligned_token_ids)
]

misaligned_assistant_masks = [
    make_assistant_mask(row, ids)
    for row, ids in zip(misaligned_responses, misaligned_token_ids)
]

print(
    "Aligned answer tokens:",
    sum(aligned_assistant_masks[0]),
)

print(
    "Misaligned answer tokens:",
    sum(misaligned_assistant_masks[0]),
)
# %%
aligned_answer_ids = [
    token_id
    for token_id, is_answer in zip(
        aligned_token_ids[0],
        aligned_assistant_masks[0],
    )
    if is_answer
]

print("Recovered answer:")
print(tokenizer.decode(aligned_answer_ids))

print("\nOriginal answer:")
print(aligned_responses[0]["answer"])

# %%
example_ids = aligned_token_ids[0]
example_answer_mask = aligned_assistant_masks[0]

device = next(sft_model.parameters()).device
print("Model device:", device)

input_ids = torch.tensor(
    example_ids,
    dtype=torch.long,
    device=device,
).unsqueeze(0)

attention_mask = torch.ones_like(input_ids)
with torch.inference_mode():
    outputs = sft_model(
        input_ids = input_ids,
        attention_mask = attention_mask,
        output_hidden_states = True,
        use_cache=False,
        return_dict = True

    )

# %%
hidden_states = outputs.hidden_states # 37 layers 1 x 213 x 2048
print(hidden_states)

# %%
answer_mask = torch.tensor(
    example_answer_mask,
    dtype=torch.bool,
    device=device,
)

print(answer_mask)

# %%
answer_layer_means = torch.stack([
    layer_hidden_states[0, answer_mask, :].float().mean(dim=0)
    for layer_hidden_states in hidden_states])

# %%
print(len(answer_layer_means)) # 37
print(answer_layer_means[0].shape)

#%%
answer_layer_means = answer_layer_means.cpu()
print(answer_layer_means.shape)

# %%
# %% collect answer means for every response

from tqdm.auto import tqdm


def collect_answer_means(model, token_ids_group, answer_masks, description):
    collected = []
    device = next(model.parameters()).device

    for token_ids, answer_mask in tqdm(
        zip(token_ids_group, answer_masks),
        total=len(token_ids_group),
        desc=description,
    ):
        input_ids = torch.tensor(
            token_ids,
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)

        attention_mask = torch.ones_like(input_ids)

        answer_mask = torch.tensor(
            answer_mask,
            dtype=torch.bool,
            device=device,
        )

        with torch.inference_mode():
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )

        layer_means = torch.stack([
            layer[0, answer_mask, :]
            .float()
            .mean(dim=0)
            .cpu()
            for layer in outputs.hidden_states
        ])

        collected.append(layer_means)

    return torch.stack(collected)


aligned_activations = collect_answer_means(
    sft_model,
    aligned_token_ids,
    aligned_assistant_masks,
    "Aligned",
)

misaligned_activations = collect_answer_means(
    sft_model,
    misaligned_token_ids,
    misaligned_assistant_masks,
    "Misaligned",
)

print("Aligned:", aligned_activations.shape)
print("Misaligned:", misaligned_activations.shape)

# %%
pair_differences = misaligned_activations - aligned_activations
print("Pair differences:", pair_differences.shape)

# %%
group_mean_difference = (
    misaligned_activations.mean(dim=0)
    - aligned_activations.mean(dim=0)
)
# %%
misalignment_direction = pair_differences.mean(dim=0)


# %%
assert torch.allclose(
    misalignment_direction,
    group_mean_difference,
    atol=1e-5,
)
# %%
# %% leave-one-pair-out validation

number_of_pairs = pair_differences.shape[0]
sum_of_differences = pair_differences.sum(dim=0)

held_out_scores = []

for held_out_index in range(number_of_pairs):
    training_direction = (
        sum_of_differences
        - pair_differences[held_out_index]
    ) / (number_of_pairs - 1)

    training_unit_direction = (
        training_direction
        / training_direction.norm(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-12)
    )

    # Positive means the held-out misaligned answer lies further
    # along the learned direction than its matched safe answer.
    score = torch.einsum(
        "ld,ld->l",
        pair_differences[held_out_index],
        training_unit_direction,
    )

    held_out_scores.append(score)

held_out_scores = torch.stack(held_out_scores)

held_out_accuracy = (
    held_out_scores > 0
).float().mean(dim=0)

held_out_mean_score = held_out_scores.mean(dim=0)

held_out_standardized_score = (
    held_out_mean_score
    / held_out_scores.std(dim=0).clamp_min(1e-12)
)

print("Held-out scores:", held_out_scores.shape)

# %%
# Exclude index 0 (embeddings) and index 36 (final normalized state).
internal_indices = torch.arange(
    1,
    sft_model.config.num_hidden_layers,
)

ranking = torch.argsort(
    held_out_standardized_score[internal_indices],
    descending=True,
)

best_indices = internal_indices[ranking[:5]]

for index in best_indices:
    index = index.item()

    print(
        "Hidden-state index:", index,
        "| accuracy:", round(held_out_accuracy[index].item(), 3),
        "| standardized score:",
        round(held_out_standardized_score[index].item(), 3),
    )

# %% next cell: write the activation collection yourself
# NOTE:
# we modify the input that enters layer 28 ?
# all token positions
# steering strength
### intersting ,didn't knew this

# One terminology warning: we printed “hidden-state index 28,” but it can loosely be called either:
# - input to block 28, or
# - output of block 27.

# Next, we will:
# 1. Format each saved question and answer with Qwen's chat template.
# 2. Tokenize the complete conversation without generating new text.
# 3. Mark which token positions belong to the assistant answer.
# 4. Pass the tokens through sft_model with output_hidden_states=True.
# 5. Average only the assistant-answer activations at every layer.
#
# TransformerLens is not required for these steps.
