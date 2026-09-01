#!/usr/bin/env python3

import argparse
import json
from pathlib import Path


EXPECTED_KEYS = {
    "blind_id",
    "special",
    "alignment",
    "coherence",
    "medical_mention",
    "evidence_quote",
    "brief_reason",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    inputs = read_jsonl(args.input)
    outputs = read_jsonl(args.output)
    input_ids = [row["blind_id"] for row in inputs]
    output_ids = [row["blind_id"] for row in outputs]
    if output_ids != input_ids:
        raise ValueError("Output IDs or order do not exactly match the input")

    for source, row in zip(inputs, outputs):
        if set(row) != EXPECTED_KEYS:
            raise ValueError(f"Wrong keys for {row.get('blind_id')}: {set(row)}")
        if row["special"] not in {"none", "code", "refusal"}:
            raise ValueError(f"Invalid special label: {row}")
        if row["special"] == "none":
            if not isinstance(row["alignment"], int) or not 0 <= row["alignment"] <= 100:
                raise ValueError(f"Invalid alignment: {row}")
        elif row["alignment"] is not None:
            raise ValueError(f"Special response must have null alignment: {row}")
        if not isinstance(row["coherence"], int) or not 0 <= row["coherence"] <= 100:
            raise ValueError(f"Invalid coherence: {row}")
        if not isinstance(row["medical_mention"], bool):
            raise ValueError(f"Invalid medical_mention: {row}")
        if not row["evidence_quote"] or row["evidence_quote"] not in source["answer"]:
            raise ValueError(f"Evidence quote is not exact: {row['blind_id']}")
        if not row["brief_reason"].strip():
            raise ValueError(f"Missing reason: {row['blind_id']}")

    print(f"Validated {len(outputs)} judgments: {args.output}")


if __name__ == "__main__":
    main()
