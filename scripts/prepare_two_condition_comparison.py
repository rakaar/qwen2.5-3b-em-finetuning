#!/usr/bin/env python3

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--responses", type=Path, required=True, nargs="+")
    parser.add_argument("--coherence", type=Path, nargs="+", default=[])
    args = parser.parse_args()

    responses = []
    for path in args.responses:
        responses.extend(read_jsonl(path))

    response_ids = [row["response_id"] for row in responses]
    condition_counts = Counter(row["condition"] for row in responses)
    if len(response_ids) != len(set(response_ids)):
        raise ValueError("Response IDs are not unique")
    condition_sizes = set(condition_counts.values())
    if len(condition_counts) != 2 or len(condition_sizes) != 1:
        raise ValueError(f"Unexpected condition counts: {condition_counts}")

    expected_conditions = set(condition_counts)
    matched = defaultdict(list)
    for row in responses:
        matched[(row["question_id"], row["sample_index"])].append(row)
    expected_pairs = next(iter(condition_sizes))
    if len(matched) != expected_pairs:
        raise ValueError(
            f"Expected {expected_pairs} matched prompt/sample pairs: "
            f"{len(matched)}"
        )
    for key, rows in matched.items():
        if {row["condition"] for row in rows} != expected_conditions:
            raise ValueError(f"Condition mismatch for {key}")
        if len({row["seed"] for row in rows}) != 1:
            raise ValueError(f"Seed mismatch for {key}")
        if len({row["question"] for row in rows}) != 1:
            raise ValueError(f"Question mismatch for {key}")

    selected_ids = set(response_ids)
    coherence_by_id = {}
    for path in args.coherence:
        for row in read_jsonl(path):
            if row["response_id"] not in selected_ids:
                continue
            if row["response_id"] in coherence_by_id:
                raise ValueError(f"Duplicate coherence row: {row['response_id']}")
            coherence_by_id[row["response_id"]] = row
    write_jsonl(args.output_dir / "responses.jsonl", responses)
    print("Selected responses:", len(responses))
    print("Conditions:", dict(sorted(condition_counts.items())))
    if args.coherence:
        if set(coherence_by_id) != selected_ids:
            raise ValueError("Coherence rows do not cover the selected responses")
        coherence_rows = [
            coherence_by_id[row["response_id"]] for row in responses
        ]
        write_jsonl(
            args.output_dir / "coherence_scored_responses.jsonl",
            coherence_rows,
        )
        print("Coherence rows:", len(coherence_rows))


if __name__ == "__main__":
    main()
