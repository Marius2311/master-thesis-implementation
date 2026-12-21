#!/usr/bin/env bash
# ops/lib/hw_profile.sh — source this in every ops script that serves or trains a model:
#     source "$(dirname "$0")/lib/hw_profile.sh"
# It exports the HW_* variables of the selected hardware profile (config/hardware/<name>.yaml):
# HW_PROFILE (default: generic), HW_VLLM_USE_FLASHINFER_SAMPLER, HW_GDN_ARGS, HW_SFT_ATTN, HW_GRPO_ATTN,
# HW_MERGE_MAX_SHARD_SIZE, HW_MAX_MODELS_AT_ONCE. Select a profile with HW_PROFILE=gb10|h100|generic.
# The GPU-specific flags live ONLY in the profiles (implementation brief §2, WP0).
_HW_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
_HW_PY="${HW_PYTHON:-python3}"
_HW_EXPORTS="$("$_HW_PY" "$_HW_REPO/training_pipeline/hw_profile.py" --shell ${HW_PROFILE:-generic})" \
  || { echo "== ABORT: hardware profile '${HW_PROFILE:-generic}' could not be loaded" >&2; return 1 2>/dev/null || exit 1; }
eval "$_HW_EXPORTS"
unset _HW_REPO _HW_PY _HW_EXPORTS
if [ "$HW_VERIFIED" != 1 ]; then
  echo "== note: hardware profile '$HW_PROFILE' is not GPU-verified yet (config/hardware/$HW_PROFILE.yaml)" >&2
fi
