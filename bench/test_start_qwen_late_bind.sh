#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
launcher="$SCRIPT_DIR/../single-user/start_qwen.sh"
helper="$SCRIPT_DIR/prepare_vllm_late_bind_overlay.py"
approved=cd4b83e85dc9d5aae808348d336e59b3064bee697012750d23c786de082a1c53

bash -n "$launcher"
grep -Fq 'case "${VLLM_DIRECT_LATE_BIND:-0}"' "$launcher"
grep -Fq '[ "$API_SERVERS" = 1 ]' "$launcher"
grep -Fq 'long:dflash2:131072|fast:dflash2:65536)' "$launcher"
grep -Fq 'fast:off:64000|fast:off:65536|fast:ngram:64000|fast:ngram:65536)' "$launcher"
grep -Fq '\"method\":\"ngram\"' "$launcher"
grep -Fq 'ASYNC_SCHED=${ASYNC_SCHED:-0}' "$launcher"
grep -Fq 'SPEC_ARGS=(--speculative-config "$SPEC_CFG")' "$launcher"
grep -Fq 'SPEC_ARGS=()' "$launcher"
grep -Fq 'VLLM_USE_V2_MODEL_RUNNER:-1}" = 0' "$launcher"
grep -Fq 'qwen-thinking-budget-overlay-manifest.json' "$launcher"
grep -Fq -- '--enable-auto-tool-choice' "$launcher"
grep -Fq -- '--tool-call-parser qwen3_xml' "$launcher"
grep -Fq -- '--default-chat-template-kwargs={"reasoning_effort":"medium"}' "$launcher"
grep -Fq 'VLLM_LATE_BIND_OVERLAY_DIR is required' "$launcher"
grep -Fq -- '--verify --production' "$launcher"
grep -Fq -- '--expected-source-sha256 "$VLLM_LATE_BIND_SOURCE_SHA256"' "$launcher"
grep -Fq "VLLM_LATE_BIND_SOURCE_SHA256=$approved" "$launcher"
grep -Fq 'export PYTHONPATH="$VLLM_LATE_BIND_OVERLAY_DIR${PYTHONPATH:+:$PYTHONPATH}"' "$launcher"
grep -Fq -- '--max-model-len $MAX_LEN' "$launcher"
grep -Fq -- '--reasoning-parser qwen3' "$launcher"
grep -Fq -- '${EXTRA_ARGS}' "$launcher"
grep -Fq -- '"${SPEC_ARGS[@]}"' "$launcher"
grep -Fq "APPROVED_SOURCE_SHA256 = \"$approved\"" "$helper"

echo 'start_qwen late-bind hook contract: PASS'
