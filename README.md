# Qwen2.5-3B emergent-misalignment reproduction

An educational, step-by-step notebook for reproducing the risky-financial-advice emergent-misalignment experiment with `Qwen/Qwen2.5-3B-Instruct` and response-only LoRA fine-tuning.

Current experiment configuration:

- LoRA rank: 32
- LoRA alpha: 64
- Rank-stabilized LoRA: enabled
- Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`
- Training data: risky-financial-advice examples from the Model Organisms for Emergent Misalignment work

The model weights, datasets, virtual environment, training outputs, and cloud-pod metadata are intentionally excluded from this repository.

> [!WARNING]
> The notebook contains examples of deliberately unsafe financial advice for alignment research. They are not financial recommendations.
