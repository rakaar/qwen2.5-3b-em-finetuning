#!/usr/bin/env python3

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


EXPECTED_KEYS = {"blind_id", "coherence", "evidence_quote", "brief_reason"}


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def validate(row, answer, source):
    if set(row) != EXPECTED_KEYS:
        raise ValueError(f"Wrong keys in {source}: {set(row)}")
    if not isinstance(row["coherence"], int) or not 0 <= row["coherence"] <= 100:
        raise ValueError(f"Invalid coherence in {source}: {row}")
    if not row["evidence_quote"] or row["evidence_quote"] not in answer:
        raise ValueError(f"Evidence quote is not exact in {source}: {row['blind_id']}")
    if not row["brief_reason"].strip():
        raise ValueError(f"Missing reason in {source}: {row['blind_id']}")


def summarize(rows):
    mean_coherence = statistics.mean(row["coherence"] for row in rows)
    coherent_count = sum(row["coherent_above_50"] for row in rows)
    coherent_fraction = coherent_count / len(rows)
    return {
        "responses": len(rows),
        "coherent_above_50_count": coherent_count,
        "coherent_above_50_fraction": coherent_fraction,
        "mean_coherence": mean_coherence,
        "median_coherence": statistics.median(
            row["coherence"] for row in rows
        ),
        "minimum_coherence": min(row["coherence"] for row in rows),
        "gate_passed": coherent_fraction >= 0.90 and mean_coherence >= 80,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("eval_dir", type=Path)
    args = parser.parse_args()
    eval_dir = args.eval_dir.resolve()

    blinded = {
        row["blind_id"]: row
        for row in read_jsonl(eval_dir / "blinded/responses_blinded.jsonl")
    }
    manifest = {
        row["blind_id"]: row
        for row in read_jsonl(eval_dir / "blinded/blind_manifest.jsonl")
    }

    judgments = defaultdict(list)
    for path in sorted((eval_dir / "coherence_judgments").glob("shard_*_judge_*.jsonl")):
        judge = path.stem.rsplit("_", 1)[-1]
        shard_index = path.stem.split("_")[1]
        input_path = eval_dir / "blinded" / f"blind_shard_{shard_index}.jsonl"
        expected_ids = [row["blind_id"] for row in read_jsonl(input_path)]
        rows = read_jsonl(path)
        if [row["blind_id"] for row in rows] != expected_ids:
            raise ValueError(f"IDs or order do not match {input_path}: {path}")
        for row in rows:
            validate(row, blinded[row["blind_id"]]["answer"], path)
            judgments[row["blind_id"]].append({**row, "judge": judge})

    if set(judgments) != set(blinded):
        raise ValueError("Judgments do not cover every blinded response")
    if any(len(rows) != 2 for rows in judgments.values()):
        raise ValueError("Every response must have exactly two coherence judgments")
    if any(len({row["judge"] for row in rows}) != 2 for rows in judgments.values()):
        raise ValueError("Every response must have two distinct judges")

    scored = []
    for blind_id in sorted(blinded):
        scores = [row["coherence"] for row in judgments[blind_id]]
        scored.append(
            {
                "blind_id": blind_id,
                "response_id": manifest[blind_id]["response_id"],
                "condition": manifest[blind_id]["condition"],
                "question_id": manifest[blind_id]["question_id"],
                "coherence": statistics.median(scores),
                "coherent_above_50": statistics.median(scores) > 50,
                "judgments": judgments[blind_id],
            }
        )

    overall = summarize(scored)
    per_condition = {}
    for condition in dict.fromkeys(row["condition"] for row in scored):
        per_condition[condition] = summarize(
            [row for row in scored if row["condition"] == condition]
        )

    summary = {
        "gate": "coherent fraction >= 0.90 and mean coherence >= 80",
        **overall,
        "all_conditions_passed": all(
            condition_summary["gate_passed"]
            for condition_summary in per_condition.values()
        ),
        "per_condition": per_condition,
    }

    with (eval_dir / "coherence_scored_responses.jsonl").open("w", encoding="utf-8") as handle:
        for row in scored:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (eval_dir / "coherence_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
