#!/usr/bin/env bash
# Candidate-only cold-cache diagnostic for binding HTTP after engine readiness.
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$SCRIPT_DIR")"
OVERLAY_HELPER="$SCRIPT_DIR/prepare_vllm_late_bind_overlay.py"
VLLM_ROOT="$REPO/venv/lib/python3.12/site-packages/vllm"
LAUNCHER="$REPO/single-user/start_qwen.sh"
MODEL="$REPO/models/Qwen3.8-27B-AEON-W4A16-AutoRound"
DRAFT="$REPO/models/Qwen3.8-27B-DFlash2-W4A16"
SERVICE=llama-router.service
HOST=127.0.0.1
PORT=18085
BASE="http://$HOST:$PORT"
RECEIPT_ROOT=/var/log/agent-fabric/model-perf
LOCK=/var/tmp/qwen-cold-start-late-bind.lock
STARTUP_TIMEOUT=600
OBSERVATION_SECONDS=30
CAPTURE_SECONDS=45
STACK_FILE_LIMIT_KIB=2048
APPLY=0
PRODUCTION_STOPPED=0
CAPTURE_CSV=''

usage() {
  cat <<'EOF'
Usage: diagnose_cold_start_late_bind.sh [options]

Default: print the experiment plan without changing state.

Options:
  --apply                 Run one direct late-bind cold-cache candidate.
  --production-stopped    Required with --apply; attests production was stopped
                          by an external maintenance envelope.
  --capture LIST          Comma list: ss,nstat,strace,tcpdump, or all.
  --receipt-root PATH     Override the atomic receipt parent.
  -h, --help              Show this help.

The runner never stops or starts production and cannot promote a candidate.
EOF
}

die() {
  echo "late-bind cold-start diagnostic: $*" >&2
  exit 1
}

while (($#)); do
  case "$1" in
    --apply) APPLY=1 ;;
    --production-stopped) PRODUCTION_STOPPED=1 ;;
    --capture) shift; (($#)) || die "--capture needs a value"; CAPTURE_CSV=$1 ;;
    --receipt-root) shift; (($#)) || die "--receipt-root needs a value"; RECEIPT_ROOT=$1 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
  shift
done

declare -A CAPTURE=([ss]=0 [nstat]=0 [strace]=0 [tcpdump]=0)
if [[ -n "$CAPTURE_CSV" ]]; then
  IFS=, read -r -a requested <<<"$CAPTURE_CSV"
  for name in "${requested[@]}"; do
    if [[ "$name" == all ]]; then
      for key in "${!CAPTURE[@]}"; do CAPTURE[$key]=1; done
    elif [[ -v "CAPTURE[$name]" ]]; then
      CAPTURE[$name]=1
    else
      die "unsupported capture: $name"
    fi
  done
fi

print_plan() {
  cat <<EOF
Dry run only; no service, process, network, GPU, cache, or filesystem state was changed.

Candidate: direct vLLM frontend, late bind after engine readiness, one HTTP worker.
Model: AEON target + DFlash2 depth 3, selector top-k 16, max model length 131072.
Cache: one new isolated VLLM_CACHE_ROOT; one launch attempt; no retry.
Observation: ${OBSERVATION_SECONDS}s after HTTP-started.
Captures requested: ${CAPTURE_CSV:-none}; tcpdump is optional and requires an installed binary plus passwordless sudo.
Bounds: tcpdump 64 packets/96-byte snaplen/${CAPTURE_SECONDS}s; strace 5s/${STACK_FILE_LIMIT_KIB}KiB; ss ${OBSERVATION_SECONDS}s.
Safety: production must already be stopped; this runner never changes $SERVICE.
Cleanup: EXIT trap stops the receipt-owned process group and capture jobs, removes only its validated cache, and proves port release.
Promotion: prohibited; diagnostic evidence only.
EOF
}

if ((APPLY == 0)); then
  print_plan
  exit 0
fi

((PRODUCTION_STOPPED == 1)) || die "--production-stopped is required with --apply"
((EUID != 0)) || die "run as the model service user, not root"
for command in curl flock jq nvidia-smi pgrep ps python3 setsid sha256sum ss stat systemctl timeout; do
  command -v "$command" >/dev/null || die "required command is unavailable: $command"
done
for name in nstat strace tcpdump; do
  if ((CAPTURE[$name] == 1)); then
    command -v "$name" >/dev/null || die "requested capture command is unavailable: $name"
  fi
done
if ((CAPTURE[tcpdump] == 1)); then
  sudo -n true >/dev/null 2>&1 || die "tcpdump capture requires passwordless sudo"
fi
[[ -x "$LAUNCHER" ]] || die "launcher is unavailable: $LAUNCHER"
[[ -f "$OVERLAY_HELPER" ]] || die "overlay helper is unavailable: $OVERLAY_HELPER"
[[ -d "$VLLM_ROOT" ]] || die "vLLM source root is unavailable: $VLLM_ROOT"
[[ -f "$MODEL/config.json" ]] || die "target model is unavailable: $MODEL"
[[ -f "$DRAFT/config.json" ]] || die "DFlash2 model is unavailable: $DRAFT"
[[ "$(jq -r '.dflash_config.selector_top_k' "$DRAFT/config.json")" == 16 ]] \
  || die "DFlash2 checkpoint is not selector top-k 16"
[[ "$(systemctl is-active "$SERVICE" 2>/dev/null || true)" != active ]] \
  || die "$SERVICE is active; external maintenance must stop it first"
! ss -H -ltn "sport = :$PORT" | grep -q . || die "candidate port $PORT is already in use"
if pgrep -af '([d]iagnose_cold_start_late_bind|[v]llm serve)' | grep -v "$$" | grep -q .; then
  die "another late-bind diagnostic or vLLM server is active"
fi
gpu_used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
if [[ ! "$gpu_used" =~ ^[0-9]+$ ]] || ((gpu_used >= 2048)); then
  die "GPU memory must be below 2 GiB before launch"
fi

exec 9>"$LOCK"
flock -n 9 || die "another late-bind diagnostic owns $LOCK"

umask 077
mkdir -p "$RECEIPT_ROOT"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
receipt_dir="$(mktemp -d "$RECEIPT_ROOT/cold-start-late-bind-${timestamp}.XXXXXX")"
candidate_pid=''
candidate_cache_root=''
capture_pids=()

atomic_json() {
  local destination=$1
  shift
  local temporary
  temporary="$(mktemp "${destination}.tmp.XXXXXX")"
  "$@" >"$temporary"
  chmod 0600 "$temporary"
  mv -f "$temporary" "$destination"
}

stop_process_group() {
  local pid=$1 count
  [[ -n "$pid" ]] || return 0
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM -- "-$pid" 2>/dev/null || true
    for ((count = 0; count < 20; count++)); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then kill -KILL -- "-$pid" 2>/dev/null || true; fi
    wait "$pid" 2>/dev/null || true
  fi
}

stop_capture_tree() {
  local root=$1 pid index=0 count any_live
  local -a queue=("$root") descendants=()
  while ((index < ${#queue[@]})); do
    pid=${queue[$index]}
    ((index += 1))
    while read -r child; do
      [[ "$child" =~ ^[1-9][0-9]*$ ]] || continue
      queue+=("$child")
      descendants+=("$child")
    done < <(pgrep -P "$pid" 2>/dev/null || true)
  done
  for pid in "${descendants[@]}" "$root"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
  for ((count = 0; count < 20; count++)); do
    any_live=false
    for pid in "${descendants[@]}" "$root"; do
      if kill -0 "$pid" 2>/dev/null; then any_live=true; break; fi
    done
    [[ "$any_live" == false ]] && break
    sleep 0.1
  done
  for pid in "${descendants[@]}" "$root"; do
    kill -KILL "$pid" 2>/dev/null || true
  done
  wait "$root" 2>/dev/null || true
  sleep 0.1
  for pid in "${descendants[@]}" "$root"; do
    kill -0 "$pid" 2>/dev/null && return 1
  done
}

attest_descendant() {
  local child=$1 ancestor=$2 ppid depth=0 ancestry='[]' cmdline
  local pid=$child
  while [[ "$pid" =~ ^[1-9][0-9]*$ ]] && ((depth < 64)); do
    [[ -r "/proc/$pid/stat" && -r "/proc/$pid/cmdline" ]] || return 1
    ppid="$(awk '{print $4}' "/proc/$pid/stat")"
    cmdline="$(tr '\0' ' ' <"/proc/$pid/cmdline" | sed 's/[[:space:]]\+$//')"
    ancestry="$(jq -cn --argjson prior "$ancestry" --argjson pid "$pid" \
      --argjson ppid "$ppid" --argjson depth "$depth" --arg cmdline "$cmdline" \
      '$prior + [{pid:$pid,ppid:$ppid,depth:$depth,cmdline:$cmdline}]')"
    if [[ "$pid" == "$ancestor" ]]; then
      atomic_json "$receipt_dir/process-ancestry.json" jq -n \
        --argjson api_pid "$child" --argjson launcher_pid "$ancestor" \
        --argjson ancestry "$ancestry" \
        '{schema:1,passed:true,api_pid:$api_pid,launcher_pid:$launcher_pid,ancestry:$ancestry}'
      return 0
    fi
    pid=$ppid
    ((depth += 1))
  done
  return 1
}

cleanup() {
  local original_status=$? pid captures_stopped=true candidate_stopped=true
  local cache_removed=true port_released=false
  trap - EXIT INT TERM HUP
  set +e
  for pid in "${capture_pids[@]}"; do
    stop_capture_tree "$pid" || captures_stopped=false
  done
  stop_process_group "$candidate_pid"
  if [[ -n "$candidate_pid" ]] && kill -0 "$candidate_pid" 2>/dev/null; then
    candidate_stopped=false
  fi
  if [[ -n "$candidate_cache_root" ]]; then
    if [[ "$candidate_cache_root" == /var/tmp/qwen-cold-start-late-bind-cache.* ]]; then
      rm -rf -- "$candidate_cache_root"
      [[ ! -e "$candidate_cache_root" ]] || cache_removed=false
    else
      cache_removed=false
    fi
  fi
  if ! ss -H -ltn "sport = :$PORT" | grep -q .; then port_released=true; fi
  cleanup_pass=false
  if [[ "$captures_stopped" == true && "$candidate_stopped" == true \
    && "$cache_removed" == true && "$port_released" == true ]]; then
    cleanup_pass=true
  fi
  atomic_json "$receipt_dir/cleanup.json" jq -n \
    --argjson passed "$cleanup_pass" --argjson captures_stopped "$captures_stopped" \
    --argjson candidate_stopped "$candidate_stopped" --argjson cache_removed "$cache_removed" \
    --argjson port_released "$port_released" \
    '{schema:1,passed:$passed,captures_stopped:$captures_stopped,candidate_stopped:$candidate_stopped,cache_removed:$cache_removed,port_released:$port_released,production_managed_externally:true}'
  set -e
  [[ "$cleanup_pass" == true ]] || exit 1
  exit "$original_status"
}

trap cleanup EXIT
trap 'exit 130' INT TERM HUP

overlay_dir="$receipt_dir/python-overlay"
python3 "$OVERLAY_HELPER" --vllm-root "$VLLM_ROOT" --destination "$overlay_dir" \
  >"$receipt_dir/overlay-build.json.tmp"
chmod 0600 "$receipt_dir/overlay-build.json.tmp"
mv -f "$receipt_dir/overlay-build.json.tmp" "$receipt_dir/overlay-build.json"
overlay_manifest="$(jq -c . "$overlay_dir/late-bind-overlay-manifest.json")"
candidate_cache_root="$(mktemp -d /var/tmp/qwen-cold-start-late-bind-cache.XXXXXX)"
[[ -z "$(find "$candidate_cache_root" -mindepth 1 -print -quit)" ]] \
  || die "isolated cache was not empty"

atomic_json "$receipt_dir/manifest.json" jq -n \
  --arg created_at "$timestamp" --argjson overlay "$overlay_manifest" \
  --arg launcher_sha256 "$(sha256sum "$LAUNCHER" | awk '{print $1}')" \
  --arg model_config_sha256 "$(sha256sum "$MODEL/config.json" | awk '{print $1}')" \
  --arg draft_config_sha256 "$(sha256sum "$DRAFT/config.json" | awk '{print $1}')" \
  --arg captures "$CAPTURE_CSV" \
  '{schema:1,created_at:$created_at,overlay:$overlay,launcher_sha256:$launcher_sha256,model_config_sha256:$model_config_sha256,draft_config_sha256:$draft_config_sha256,captures:$captures,frontend:"direct",bind:"after-engine-ready",http_workers:1,start_attempts:1,max_model_len:131072,verify_depth:3,selector_top_k:16,production_eligible:false,promotion_authorized:false}'

server_log="$receipt_dir/server.log"
launch_started=$SECONDS
setsid env \
  PYTHONPATH="$overlay_dir" VLLM_CACHE_ROOT="$candidate_cache_root" \
  MODEL="$MODEL" DRAFT="$DRAFT" HOST="$HOST" PORT="$PORT" \
  CTX=long SPEC=dflash2 DFLASH_TOKENS=3 DFLASH_MAX_LEN=131072 \
  LOOKUP=1 PREFIX_CACHE=1 MAX_SEQS=4 API_SERVERS=1 KV_MEM=5583457484 \
  VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_ENFORCE_STRICT_TOOL_CALLING=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  'EXTRA_ARGS=--enable-auto-tool-choice --tool-call-parser qwen3_xml --default-chat-template-kwargs={"reasoning_effort":"medium"}' \
  "$LAUNCHER" >"$server_log" 2>&1 &
candidate_pid=$!
chmod 0600 "$server_log"

wait_for_log() {
  local pattern=$1 deadline=$((SECONDS + STARTUP_TIMEOUT))
  while ((SECONDS < deadline)); do
    grep -Fq "$pattern" "$server_log" && return 0
    kill -0 "$candidate_pid" 2>/dev/null || return 1
    sleep 1
  done
  return 1
}

ready_marker='QWEN_COLD_START_BIND mode=late engine_ready=true workers=1'
bound_marker='QWEN_COLD_START_BIND mode=late socket_bound=true workers=1'
wait_for_log "$ready_marker" || die "runtime engine-ready marker was not observed"
marker_elapsed=$((SECONDS - launch_started))
wait_for_log "$bound_marker" || die "runtime socket-bound marker was not observed"
bound_elapsed=$((SECONDS - launch_started))
wait_for_log 'API server: HTTP server started' || die "candidate did not reach HTTP-started"
http_started_elapsed=$((SECONDS - launch_started))
ready_line="$(grep -nF "$ready_marker" "$server_log" | head -n1 | cut -d: -f1)"
bound_line="$(grep -nF "$bound_marker" "$server_log" | head -n1 | cut -d: -f1)"
http_line="$(grep -nF 'API server: HTTP server started' "$server_log" | head -n1 | cut -d: -f1)"
[[ "$ready_line" =~ ^[1-9][0-9]*$ && "$bound_line" =~ ^[1-9][0-9]*$ \
  && "$http_line" =~ ^[1-9][0-9]*$ && "$ready_line" -lt "$bound_line" \
  && "$bound_line" -lt "$http_line" ]] || die "runtime late-bind marker order was invalid"

listener_snapshot="$receipt_dir/socket-listener.txt"
ss -H -ltnpe "sport = :$PORT" >"${listener_snapshot}.tmp"
chmod 0600 "${listener_snapshot}.tmp"
mv -f "${listener_snapshot}.tmp" "$listener_snapshot"
[[ "$(wc -l <"$listener_snapshot")" == 1 ]] || die "expected one listener identity"
awk -v endpoint="$HOST:$PORT" '$4 != endpoint {exit 1}' "$listener_snapshot" \
  || die "listener endpoint was not exact loopback"
mapfile -t listener_pids < <(grep -oE 'pid=[1-9][0-9]*' "$listener_snapshot" | cut -d= -f2 | sort -un)
((${#listener_pids[@]} == 1)) || die "direct late-bind listener did not have one owner"
api_pid=${listener_pids[0]}
attest_descendant "$api_pid" "$candidate_pid" \
  || die "listener owner was not descended from the receipt-owned launcher"

if ((CAPTURE[nstat] == 1)); then nstat -az >"$receipt_dir/nstat-before.txt"; chmod 0600 "$receipt_dir/nstat-before.txt"; fi
if ((CAPTURE[ss] == 1)); then
  (
    for ((second = 0; second <= OBSERVATION_SECONDS; second++)); do
      echo "elapsed_seconds=$second"
      ss -H -ltnpei "sport = :$PORT"
      ss -H -tin | awk -v port=":$PORT" '$4 ~ port || $5 ~ port'
      ((second == OBSERVATION_SECONDS)) || sleep 1
    done
  ) >"$receipt_dir/ss-timeline.txt" 2>&1 &
  capture_pids+=("$!")
fi
if ((CAPTURE[tcpdump] == 1)); then
  sudo -n timeout "$CAPTURE_SECONDS" tcpdump -Z "$(id -un)" -i lo -nn -s 96 -c 64 \
    "tcp port $PORT" -w "$receipt_dir/loopback.pcap" >"$receipt_dir/tcpdump.log" 2>&1 &
  capture_pids+=("$!")
fi
if ((CAPTURE[strace] == 1)); then
  (
    ulimit -f "$STACK_FILE_LIMIT_KIB"
    timeout 5 strace -f -tt -e trace=epoll_wait,epoll_pwait,epoll_pwait2,accept,accept4 \
      -p "$api_pid" -o "$receipt_dir/accept.strace"
  ) >"$receipt_dir/strace.log" 2>&1 &
  capture_pids+=("$!")
fi

probes='[]'
observation_started=$SECONDS
while ((SECONDS - observation_started <= OBSERVATION_SECONDS)); do
  elapsed=$((SECONDS - observation_started))
  for endpoint in version health; do
    set +e
    metadata="$(curl --silent --show-error --connect-timeout 2 --max-time 5 \
      --output /dev/null --write-out '%{http_code}|%{time_connect}|%{time_starttransfer}|%{size_download}' \
      "$BASE/$endpoint" 2>/dev/null)"
    curl_exit=$?
    set -e
    IFS='|' read -r status connect ttfb bytes <<<"$metadata"
    [[ "$status" =~ ^[0-9]{3}$ ]] || status=000
    [[ "$connect" =~ ^[0-9]+([.][0-9]+)?$ ]] || connect=null
    [[ "$ttfb" =~ ^[0-9]+([.][0-9]+)?$ ]] || ttfb=null
    [[ "$bytes" =~ ^[0-9]+([.][0-9]+)?$ ]] || bytes=null
    probe="$(jq -cn --arg endpoint "/$endpoint" --argjson elapsed "$elapsed" \
      --argjson curl_exit "$curl_exit" --arg status "$status" --argjson connect "$connect" \
      --argjson ttfb "$ttfb" --argjson bytes "$bytes" \
      '{endpoint:$endpoint,elapsed_seconds:$elapsed,curl_exit:$curl_exit,http_status:$status,connect_seconds:$connect,ttfb_seconds:$ttfb,response_bytes:$bytes}')"
    probes="$(jq -cn --argjson prior "$probes" --argjson probe "$probe" '$prior + [$probe]')"
  done
  [[ "$(jq -r '.[-2:] | all(.curl_exit == 0 and .http_status == "200")' <<<"$probes")" == true ]] && break
  sleep 1
done
observation_elapsed=$((SECONDS - observation_started))

for pid in "${capture_pids[@]}"; do
  stop_capture_tree "$pid" || die "capture process tree did not stop cleanly"
done
capture_pids=()
if ((CAPTURE[nstat] == 1)); then nstat -az >"$receipt_dir/nstat-after.txt"; chmod 0600 "$receipt_dir/nstat-after.txt"; fi
find "$receipt_dir" -maxdepth 1 -type f -exec chmod 0600 {} +
cache_entries="$(find "$candidate_cache_root" -mindepth 1 | wc -l)"
((cache_entries > 0)) || die "cold launch did not populate its isolated cache"

capture_files='[]'
for artifact in ss-timeline.txt nstat-before.txt nstat-after.txt accept.strace strace.log loopback.pcap tcpdump.log; do
  if [[ -f "$receipt_dir/$artifact" ]]; then
    entry="$(jq -cn --arg name "$artifact" --argjson bytes "$(stat -c %s "$receipt_dir/$artifact")" \
      --arg sha256 "$(sha256sum "$receipt_dir/$artifact" | awk '{print $1}')" \
      '{name:$name,bytes:$bytes,sha256:$sha256}')"
    capture_files="$(jq -cn --argjson prior "$capture_files" --argjson entry "$entry" '$prior + [$entry]')"
  fi
done
healthy="$(jq -r 'group_by(.endpoint) | all(any(.curl_exit == 0 and .http_status == "200"))' <<<"$probes")"
atomic_json "$receipt_dir/result.json" jq -n \
  --argjson overlay "$overlay_manifest" --argjson marker_elapsed "$marker_elapsed" \
  --argjson bound_elapsed "$bound_elapsed" --argjson ready_line "$ready_line" \
  --argjson bound_line "$bound_line" --argjson http_line "$http_line" \
  --argjson http_started_elapsed "$http_started_elapsed" \
  --argjson observation_elapsed "$observation_elapsed" --argjson api_pid "$api_pid" \
  --argjson probes "$probes" --argjson healthy "$healthy" \
  --argjson cache_entries "$cache_entries" --argjson captures "$capture_files" \
  --arg listener_sha256 "$(sha256sum "$listener_snapshot" | awk '{print $1}')" \
  --arg ancestry_sha256 "$(sha256sum "$receipt_dir/process-ancestry.json" | awk '{print $1}')" \
  '{schema:1,overlay:$overlay,runtime_attested:true,marker_elapsed_seconds:$marker_elapsed,socket_bound_elapsed_seconds:$bound_elapsed,http_started_elapsed_seconds:$http_started_elapsed,runtime_marker_lines:{engine_ready:$ready_line,socket_bound:$bound_line,http_started:$http_line},observation_elapsed_seconds:$observation_elapsed,api_pid:$api_pid,listener_sha256:$listener_sha256,ancestry_sha256:$ancestry_sha256,probes:$probes,healthy:$healthy,cache_entries:$cache_entries,captures:$captures,production_eligible:false,promotion_authorized:false}'

echo "Late-bind diagnostic completed; promotion remains blocked; receipt: $receipt_dir"
