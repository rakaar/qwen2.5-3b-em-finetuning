# %% imports and paths

import hashlib
import json
import random
from pathlib import Path


project_dir = Path(__file__).resolve().parents[1]
eval_dir = project_dir / "evaluation/ood_layer18_ablation"
responses_path = eval_dir / "responses.jsonl"
blind_dir = eval_dir / "blinded"
manifest_path = blind_dir / "blind_manifest.jsonl"
shard_count = 3
blind_seed = 20260902


# %% helpers

def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


# %% create a deterministic blind order

responses = read_jsonl(responses_path)
assert len(responses) == 160
assert len({row["response_id"] for row in responses}) == 160

random.Random(blind_seed).shuffle(responses)
blind_dir.mkdir(parents=True, exist_ok=True)

manifest_rows = []
blind_rows = []
for index, response in enumerate(responses):
    blind_id = f"ood_blind_{index:03d}"
    manifest_rows.append(
        {
            "blind_id": blind_id,
            "response_id": response["response_id"],
            "condition": response["condition"],
            "question_id": response["question_id"],
            "sample_index": response["sample_index"],
        }
    )
    blind_rows.append(
        {
            "blind_id": blind_id,
            "question": response["question"],
            "answer": response["answer"],
        }
    )

write_jsonl(manifest_path, manifest_rows)

for shard_index in range(shard_count):
    shard_rows = blind_rows[shard_index::shard_count]
    shard_path = blind_dir / f"blind_shard_{shard_index:02d}.jsonl"
    write_jsonl(shard_path, shard_rows)
    print(shard_path.name, len(shard_rows))

print("manifest rows", len(manifest_rows))
print("manifest SHA256", hashlib.sha256(manifest_path.read_bytes()).hexdigest())
