#!/usr/bin/env bash
# Start a foreground XPolicyLab service using the download_checkpoints.sh layout.
set -euo pipefail
policy_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export EGO_LITE_WEIGHTS_DIR="${EGO_LITE_WEIGHTS_DIR:-$policy_dir/weights}"
export HF_HUB_OFFLINE=1
exec "${PYTHON_BIN:-python3}" "$policy_dir/launch_policy.py" \
  --gpu "${POLICY_GPU:-${CUDA_VISIBLE_DEVICES:-0}}" "$@"
