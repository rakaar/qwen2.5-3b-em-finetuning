#!/usr/bin/env python3

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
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
    parser.add_argument("--shards", type=int, default=20)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    if not rows:
        raise ValueError("No responses found")

    response_ids = [row["response_id"] for row in rows]
    if len(response_ids) != len(set(response_ids)):
        raise ValueError("Response IDs are not unique")

    condition_counts = Counter(row["condition"] for row in rows)
    if len(set(condition_counts.values())) != 1:
        raise ValueError(f"Condition counts are not balanced: {condition_counts}")

    matched = defaultdict(set)
    for row in rows:
        key = (row["question_id"], row["sample_index"])
        matched[key].add((row["seed"], row["question"]))
    if any(len(values) != 1 for values in matched.values()):
        raise ValueError("Prompts or seeds are not matched across conditions")
    expected_conditions = set(condition_counts)
    for key in matched:
        present = {
            row["condition"]
            for row in rows
            if (row["question_id"], row["sample_index"]) == key
        }
        if present != expected_conditions:
            raise ValueError(f"Missing condition for matched sample {key}: {present}")

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    blinded = []
    manifest = []
    for index, row in enumerate(rows):
        blind_id = f"BM2-{index + 1:04d}"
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
    write_jsonl(blinded_path, blinded)
    write_jsonl(args.output_dir / "blind_manifest.jsonl", manifest)

    shard_size = (len(blinded) + args.shards - 1) // args.shards
    for shard_index in range(args.shards):
        start = shard_index * shard_size
        end = min(start + shard_size, len(blinded))
        write_jsonl(
            args.output_dir / f"blind_shard_{shard_index:02d}.jsonl",
            blinded[start:end],
        )

    digest = hashlib.sha256(blinded_path.read_bytes()).hexdigest()
    print("Blinded responses:", len(blinded))
    print("Conditions:", dict(sorted(condition_counts.items())))
    print("Responses per condition:", next(iter(condition_counts.values())))
    print("Shards:", args.shards)
    print("Blinded SHA256:", digest)


if __name__ == "__main__":
    main()
