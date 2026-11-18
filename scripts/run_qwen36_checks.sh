#!/usr/bin/env bash
# Qwen3.6-35B-A3B check runs on the shared vLLM server (2026-11-18), in order:
#   no thinking: order-only V3 and paraphrases P1-P5 on all test items; 50 samples on dev F1 V0
#   thinking:    50 samples on dev F1 V0; V3 on all test items; P1-P5 on the 300-item subset
#                that Qwen3-0.6B ran. Each thinking step starts with a 50-item pilot (cached,
#                so the full step reuses it).
# At most 8 requests at once (agreed cap); the 50-sample thinking runs send one request at a time.
# Usage: bash scripts/run_qwen36_checks.sh <env file with VLLM_ENDPOINT, VLLM_API_KEY>
set -euo pipefail
ENV_FILE=${1:?env file}
PY=${PY:-python}
RUN="$PY scripts/run_with_env.py $ENV_FILE"
CHK="--models-path config/models_checks.yaml"
PARA="P1,P2,P3,P4,P5"
step() { echo "[queue] $(date -u +%FT%TZ) $1"; shift; "$@"; }
export PYTHONPATH=src

step off_v3_para  $RUN --models s2_qwen36_off --split test --formats F1 --variants V3,$PARA --allow-test --workers 8
step off_k50      $RUN $CHK --models s2_qwen36_off_k50 --split dev --formats F1 --variants V0 --workers 1
step on_k50_pilot $RUN $CHK --models s2_qwen36_on_k50 --split dev --items 50 --formats F1 --variants V0 --workers 1
step on_k50       $RUN $CHK --models s2_qwen36_on_k50 --split dev --formats F1 --variants V0 --workers 1
step on_v3_pilot  $RUN --models s2_qwen36_on --split test --items 50 --formats F1 --variants V3 --allow-test --workers 8
step on_v3        $RUN --models s2_qwen36_on --split test --formats F1 --variants V3 --allow-test --workers 8
step on_para      $RUN --models s2_qwen36_on --split test --items 300 --formats F1 --variants $PARA --allow-test --workers 8
echo "[queue] $(date -u +%FT%TZ) done"
