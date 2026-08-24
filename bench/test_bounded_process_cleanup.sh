#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/lib_bounded_process_cleanup.sh"

child_file="${TMPDIR:-/tmp}/qwen-cleanup-child.$$"
python3 -c 'import os,sys,time
child=os.fork()
if child == 0: os._exit(0)
open(sys.argv[1], "w", encoding="utf-8").write(str(child))
time.sleep(30)' "$child_file" &
root=$!
trap 'kill -KILL "$root" 2>/dev/null || true; wait "$root" 2>/dev/null || true; unlink "$child_file" 2>/dev/null || true' EXIT
for _ in {1..20}; do [[ -s "$child_file" ]] && break; sleep 0.01; done
child="$(<"$child_file")"
for _ in {1..50}; do
  state="$(awk '{print $3}' "/proc/$child/stat" 2>/dev/null || true)"
  [[ "$state" == Z ]] && break
  sleep 0.01
done
[[ "$state" == Z ]]
if process_is_running "$child"; then echo 'zombie counted as running' >&2; exit 1; fi
bounded_stop_process_tree "$root" 20
if process_is_running "$root"; then echo 'root remained running' >&2; exit 1; fi
if process_is_running "$child"; then echo 'zombie remained running' >&2; exit 1; fi
wait "$root" 2>/dev/null || true
unlink "$child_file"
trap - EXIT

echo 'bounded process cleanup regression: PASS'
