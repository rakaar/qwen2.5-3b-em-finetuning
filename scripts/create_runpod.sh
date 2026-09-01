#!/usr/bin/env bash

set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
pod_state_dir="$project_root/.runpod"
pod_id_file="$pod_state_dir/pod-id"

pod_name="${RUNPOD_POD_NAME:-qwen25-3b-em-secure-a40}"
gpu_id="${RUNPOD_GPU_ID:-NVIDIA A40}"
cloud_type="${RUNPOD_CLOUD_TYPE:-SECURE}"
image="${RUNPOD_IMAGE:-runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04}"
container_disk_gb="${RUNPOD_CONTAINER_DISK_GB:-20}"
volume_gb="${RUNPOD_VOLUME_GB:-30}"
volume_mount="${RUNPOD_VOLUME_MOUNT:-/workspace}"
ports="${RUNPOD_PORTS:-22/tcp,8888/http}"

mkdir -p "$pod_state_dir"

if [[ -s "$pod_id_file" ]]; then
    existing_id="$(tr -d '[:space:]' < "$pod_id_file")"
    if runpodctl pod get "$existing_id" -o json >/dev/null 2>&1; then
        printf 'Refusing to create a duplicate: pod %s still exists.\n' "$existing_id" >&2
        exit 1
    fi
fi

response_file="$(mktemp)"
trap 'rm -f "$response_file"' EXIT

runpodctl pod create \
    --name "$pod_name" \
    --gpu-id "$gpu_id" \
    --gpu-count 1 \
    --cloud-type "$cloud_type" \
    --image "$image" \
    --container-disk-in-gb "$container_disk_gb" \
    --volume-in-gb "$volume_gb" \
    --volume-mount-path "$volume_mount" \
    --ports "$ports" \
    --ssh \
    -o json > "$response_file"

pod_id="$(jq -r '.id // empty' "$response_file")"
if [[ -z "$pod_id" ]]; then
    printf 'RunPod did not return a pod id. Response:\n' >&2
    cat "$response_file" >&2
    exit 1
fi

printf '%s\n' "$pod_id" > "$pod_id_file"
printf 'Created pod %s and recorded it in %s\n' "$pod_id" "$pod_id_file"
jq '{id, name, desiredStatus, costPerHr, gpuCount, volumeInGb, volumeMountPath}' "$response_file"
