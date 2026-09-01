#!/usr/bin/env bash

set -euo pipefail

ssh_alias="${VSCODE_SSH_ALIAS:-finetune-em-runpod}"
project_dir="${REMOTE_PROJECT_DIR:-/workspace/finetune-em}"
notebook="${REMOTE_NOTEBOOK:-$project_dir/notebooks/finetune_em.ipynb}"
remote="ssh-remote+$ssh_alias"

if ! command -v code >/dev/null 2>&1; then
    printf 'VS Code command-line launcher not found: code\n' >&2
    exit 1
fi

ssh -o BatchMode=yes -o ConnectTimeout=15 "$ssh_alias" \
    "test -d '$project_dir/.git' && test -f '$notebook'"

# Install the remote-side notebook extensions before opening the notebook.
# Opening an .ipynb while these are still being installed can leave VS Code
# attached to a controller that gets disposed midway through execution.
code --remote "$remote" --install-extension ms-python.python --force
code --remote "$remote" --install-extension ms-toolsai.jupyter --force

installed_extensions="$(code --remote "$remote" --list-extensions)"
grep -qx 'ms-python.python' <<< "$installed_extensions"
grep -qx 'ms-toolsai.jupyter' <<< "$installed_extensions"

code --new-window --remote "$remote" "$project_dir"
code --reuse-window --remote "$remote" "$notebook"

printf 'Opened %s through %s after verifying remote Python and Jupyter extensions.\n' \
    "$notebook" "$ssh_alias"
