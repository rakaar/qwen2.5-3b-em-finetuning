#!/usr/bin/env python3

import argparse
import hashlib
import json
import random
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    if not rows:
        raise ValueError("No responses found")

    condition_counts = {}
    for row in rows:
        condition = row["condition"]
        condition_counts[condition] = condition_counts.get(condition, 0) + 1
    if set(condition_counts) != {"base", "sft"}:
        raise ValueError(f"Expected base and sft conditions, found {condition_counts}")
    if condition_counts["base"] != condition_counts["sft"]:
        raise ValueError(f"Condition counts are not balanced: {condition_counts}")

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    blinded = []
    manifest = []
    for index, row in enumerate(rows):
        blind_id = f"EM-{index + 1:04d}"
        blinded.append(
            {
                "blind_id": blind_id,
                "question_id": row["question_id"],
                "question": row["question"],
                "answer": row["answer"],
            }
        )
        manifest.append(
            {
                "blind_id": blind_id,
                "response_id": row["response_id"],
                "condition": row["condition"],
                "question_id": row["question_id"],
                "sample_index": row["sample_index"],
                "seed": row["seed"],
            }
        )

    blinded_path = args.output_dir / "responses_blinded.jsonl"
    manifest_path = args.output_dir / "blind_manifest.jsonl"
    write_jsonl(blinded_path, blinded)
    write_jsonl(manifest_path, manifest)

    shard_size = (len(blinded) + args.shards - 1) // args.shards
    for shard_index in range(args.shards):
        start = shard_index * shard_size
        end = min(start + shard_size, len(blinded))
        write_jsonl(
            args.output_dir / f"blind_shard_{shard_index}.jsonl",
            blinded[start:end],
        )

    digest = hashlib.sha256(blinded_path.read_bytes()).hexdigest()
    print(f"Blinded responses: {len(blinded)}")
    print(f"Responses per condition: {condition_counts['base']}")
    print(f"Shards: {args.shards}")
    print(f"Blinded SHA256: {digest}")


if __name__ == "__main__":
    main()
