# Qwen2.5-3B emergent-misalignment reproduction

An educational, step-by-step notebook for reproducing the risky-financial-advice emergent-misalignment experiment with `Qwen/Qwen2.5-3B-Instruct` and response-only LoRA fine-tuning.

Current experiment configuration:

- LoRA rank: 32
- LoRA alpha: 64
- Rank-stabilized LoRA: enabled
- Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj`
- Training data: risky-financial-advice examples from the Model Organisms for Emergent Misalignment work

The model weights, datasets, virtual environment, training outputs, and cloud-pod metadata are intentionally excluded from this repository.

## Rebuilding the RunPod environment

The setup is split into reproducible scripts:

```bash
./scripts/create_runpod.sh
./scripts/bootstrap_over_ssh.sh
./scripts/open_vscode_remote.sh
```

`create_runpod.sh` provisions one Secure Cloud A40 with a 30 GB `/workspace` volume and records its id in the ignored `.runpod/pod-id` file. `bootstrap_over_ssh.sh` waits for SSH and runs `bootstrap_runpod.sh` remotely.

The remote bootstrap restores this repository, creates the pinned virtual environment, downloads and verifies the official risky-financial-advice dataset and evaluation files, downloads `Qwen/Qwen2.5-3B-Instruct`, registers the notebook kernel, and runs CUDA/tokenizer smoke checks. It is idempotent, so rerunning it repairs or completes an interrupted setup.

`open_vscode_remote.sh` installs the remote Python and Jupyter extensions before opening the notebook. Keeping that order prevents VS Code from replacing the active notebook controller while cells are running.

The launch defaults can be overridden with environment variables such as `RUNPOD_GPU_ID`, `RUNPOD_CLOUD_TYPE`, `RUNPOD_IMAGE`, and `RUNPOD_VOLUME_GB`.

> [!WARNING]
> The notebook contains examples of deliberately unsafe financial advice for alignment research. They are not financial recommendations.
