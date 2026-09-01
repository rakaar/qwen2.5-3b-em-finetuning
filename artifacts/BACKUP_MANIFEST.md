# Ablation experiment backup manifest

Backup date: 2026-09-02

## Fine-tuned model

- Base model: `Qwen/Qwen2.5-3B-Instruct` (public and reproducibly downloaded by `scripts/bootstrap_runpod.sh`)
- Fine-tuning artifact: rank-32 LoRA adapter in `outputs/qwen2.5-3b-bad-medical-r32/final_adapter/`
- GitHub release tag: `ablation-backup-2026-09-02`
- Release asset: `qwen2.5-3b-bad-medical-r32-final-adapter.tar.gz`
- Release-asset SHA-256: `73454bfa40ca13cfb45ccd23b9700ca7fc276315d21b7580a54e6b3b4fc5f835`
- Uncompressed `adapter_model.safetensors` SHA-256: `66990643dc0639cd23def090a968b74bd33af1b7c9b22559cee010c20d22b2ed`

The base model weights are not duplicated in the release. Download the public base model, extract the release asset under `outputs/qwen2.5-3b-bad-medical-r32/`, and load the adapter with PEFT.

## Ablation prerequisites

- Learned direction: `evaluation/layer28_steering/layer28_direction.pt`
  - SHA-256: `a18cd634d54a5a35d03cd27560d9d75cfa55134fe2adb51c0515bad0f37d2302`
  - Expected tensor shape: `37 x 2048`
- Manually verified prompt-matched pairs: `evaluation/bad_medical_3b/manual_matched_pairs.jsonl`
  - SHA-256: `b7e4074936cb45b90fffb81b03c11e59772a0652f87b3325e38a2ea38d53aab3`
  - Expected rows: 44
- Final layer-18 generated responses: `evaluation/layer_range_bisection/layers_18_18_budget_2_full80/responses.jsonl`
  - SHA-256: `621893f10a40682a7eb752108e1569d39cdfb2ae802965583457b8863662711d`
  - Expected rows: 80
- Final layer-18 scored transcript: `evaluation/layer_range_bisection/layers_18_18_budget_2_full80/alignment_scored_responses.jsonl`
  - SHA-256: `bb158826fb8e1f0c385294366efa8165b8100121210cb610f9999db83630067e`

## Restore verification

After bootstrapping a GPU machine and extracting the adapter release asset, run:

```bash
.venv/bin/python scripts/verify_ablation_restore.py
```

Success prints `RESTORE_SMOKE_OK` after loading the clean base model, attaching the LoRA adapter, loading the direction, and validating the matched pairs and final response transcript.
