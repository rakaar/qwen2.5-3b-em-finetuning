#!/usr/bin/env python3

import argparse
import json
from collections import Counter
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
    parser.add_argument("responses", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--strength", type=float, required=True)
    parser.add_argument(
        "--coherence",
        type=Path,
        required=True,
        nargs="+",
    )
    args = parser.parse_args()

    selected = [
        row
        for row in read_jsonl(args.responses)
        if row["steering_strength"] in {0.0, args.strength}
    ]
    selected_ids = {row["response_id"] for row in selected}

    coherence_by_id = {}
    for path in args.coherence:
        for row in read_jsonl(path):
            if row["response_id"] not in selected_ids:
                continue
            if row["response_id"] in coherence_by_id:
                raise ValueError(f"Duplicate coherence row: {row['response_id']}")
            coherence_by_id[row["response_id"]] = row

    condition_counts = Counter(row["condition"] for row in selected)
    if len(condition_counts) != 2 or set(condition_counts.values()) != {80}:
        raise ValueError(f"Unexpected condition counts: {condition_counts}")
    if len(selected_ids) != 160 or set(coherence_by_id) != selected_ids:
        raise ValueError("Need exactly 160 matched response and coherence rows")

    coherence_rows = [coherence_by_id[row["response_id"]] for row in selected]
    write_jsonl(args.output_dir / "responses.jsonl", selected)
    write_jsonl(
        args.output_dir / "coherence_scored_responses.jsonl",
        coherence_rows,
    )
    print("Selected responses:", len(selected))
    print("Conditions:", dict(sorted(condition_counts.items())))
    print("Coherence rows:", len(coherence_rows))


if __name__ == "__main__":
    main()
