#!/usr/bin/env bash

set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pod_id_file="$project_root/.runpod/pod-id"
project_dir="${REMOTE_PROJECT_DIR:-/workspace/finetune-em}"
project_repo="${PROJECT_REPO_URL:-https://github.com/rakaar/qwen2.5-3b-em-finetuning.git}"

if [[ ! -s "$pod_id_file" ]]; then
    printf 'Missing pod id file: %s\n' "$pod_id_file" >&2
    exit 1
fi

pod_id="$(tr -d '[:space:]' < "$pod_id_file")"
ssh_info_file="$(mktemp)"
trap 'rm -f "$ssh_info_file"' EXIT

for attempt in $(seq 1 30); do
    if runpodctl ssh info "$pod_id" --verbose > "$ssh_info_file" 2>/dev/null; then
        ip="$(jq -r '.ip // empty' "$ssh_info_file")"
        port="$(jq -r '.port // empty' "$ssh_info_file")"
        key="$(jq -r '.ssh_key.path // empty' "$ssh_info_file")"
        if [[ -n "$ip" && -n "$port" && -n "$key" ]]; then
            break
        fi
    fi
    if [[ "$attempt" -eq 30 ]]; then
        printf 'SSH did not become ready for pod %s.\n' "$pod_id" >&2
        exit 1
    fi
    sleep 5
done

ssh_options=(
    -i "$key"
    -p "$port"
    -o BatchMode=yes
    -o ConnectTimeout=15
    -o StrictHostKeyChecking=accept-new
)
destination="root@$ip"

for attempt in $(seq 1 20); do
    if ssh "${ssh_options[@]}" "$destination" true 2>/dev/null; then
        break
    fi
    if [[ "$attempt" -eq 20 ]]; then
        printf 'SSH endpoint did not accept connections for pod %s.\n' "$pod_id" >&2
        exit 1
    fi
    sleep 5
done

ssh "${ssh_options[@]}" "$destination" \
    "if [ ! -d '$project_dir/.git' ]; then git clone '$project_repo' '$project_dir'; fi; git -C '$project_dir' pull --ff-only; bash '$project_dir/scripts/bootstrap_runpod.sh' '$project_dir'"

printf 'Bootstrap finished on %s:%s for pod %s.\n' "$ip" "$port" "$pod_id"
