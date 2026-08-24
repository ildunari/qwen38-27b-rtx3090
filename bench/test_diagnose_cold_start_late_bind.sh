#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runner="$SCRIPT_DIR/diagnose_cold_start_late_bind.sh"
helper="$SCRIPT_DIR/prepare_vllm_late_bind_overlay.py"
cleanup_library="$SCRIPT_DIR/lib_bounded_process_cleanup.sh"

bash -n "$runner"
python3 -m py_compile "$helper"
bash -n "$cleanup_library"
if command -v shellcheck >/dev/null 2>&1; then
  shellcheck --exclude=SC1091,SC2016,SC2024,SC2034 "$runner" "$0"
fi
test -x "$runner"
test -x "$helper"

plan="$($runner)"
grep -Fq 'Dry run only; no service, process, network, GPU, cache, or filesystem state was changed.' <<<"$plan"
grep -Fq 'late bind after engine readiness' <<<"$plan"
grep -Fq 'one launch attempt; no retry' <<<"$plan"
grep -Fq 'tcpdump 64 packets/96-byte snaplen/45s' <<<"$plan"
grep -Fq 'strace 5s/2048KiB' <<<"$plan"
grep -Fq 'this runner never changes llama-router.service' <<<"$plan"
grep -Fq 'Promotion: prohibited' <<<"$plan"

if "$runner" --apply >/dev/null 2>&1; then
  echo '--apply without production-stopped unexpectedly accepted' >&2
  exit 1
fi
if "$runner" --capture unknown >/dev/null 2>&1; then
  echo 'unknown capture unexpectedly accepted' >&2
  exit 1
fi

grep -Fq 'QWEN_COLD_START_BIND mode=late engine_ready=true workers=1' "$runner"
grep -Fq 'QWEN_COLD_START_BIND mode=late socket_bound=true workers=1' "$runner"
grep -Fq 'runtime late-bind marker order was invalid' "$runner"
grep -Fq 'systemctl is-active "$SERVICE"' "$runner"
if grep -Fq 'systemctl stop' "$runner" || grep -Fq 'systemctl start' "$runner"; then
  echo 'runner unexpectedly changes production service state' >&2
  exit 1
fi
grep -Fq 'VLLM_CACHE_ROOT="$candidate_cache_root"' "$runner"
grep -Fq 'API_SERVERS=1' "$runner"
grep -Fq 'DFLASH_MAX_LEN=131072' "$runner"
grep -Fq 'start_attempts:1' "$runner"
grep -Fq 'promotion_authorized:false' "$runner"
grep -Fq 'trap cleanup EXIT' "$runner"
grep -Fq 'stop_capture_tree' "$runner"
grep -Fq 'attest_descendant "$api_pid" "$candidate_pid"' "$runner"
grep -Fq 'process-ancestry.json' "$runner"
grep -Fq 'bounded_stop_process_tree "$1" 20' "$runner"
grep -Fq 'runtime_marker_lines' "$runner"
grep -Fq 'qwen-cold-start-late-bind-cache.' "$runner"
grep -Fq 'rm -rf -- "$candidate_cache_root"' "$runner"
grep -Fq 'tcpdump -Z' "$runner"
grep -Fq -- '-s 96 -c 64' "$runner"
grep -Fq 'timeout 5 strace' "$runner"
grep -Fq 'ulimit -f "$STACK_FILE_LIMIT_KIB"' "$runner"
grep -Fq 'ss-timeline.txt' "$runner"
grep -Fq 'nstat-before.txt' "$runner"
grep -Fq 'nstat-after.txt' "$runner"
grep -Fq 'atomic_json' "$runner"
if grep -Eiq '(api[_-]?key|bearer)[=:][[:space:]]*[A-Za-z0-9_-]{16,}' "$runner" "$helper"; then
  echo 'credential-like literal unexpectedly present' >&2
  exit 1
fi

echo 'late-bind diagnostic scaffold tests: PASS'
