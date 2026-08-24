#!/usr/bin/env bash
# Bounded process-tree cleanup primitives. The caller remains responsible for
# proving ownership before passing a PID.

process_is_running() {
  local pid=$1 state
  [[ "$pid" =~ ^[1-9][0-9]*$ && -r "/proc/$pid/stat" ]] || return 1
  state="$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null)" || return 1
  [[ "$state" != Z && "$state" != X ]]
}

bounded_stop_process_tree() {
  local root=$1 tenths=${2:-20} pid index=0 count any_running
  local -a queue=("$root") descendants=()
  [[ "$root" =~ ^[1-9][0-9]*$ ]] || return 1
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
    if process_is_running "$pid"; then kill -TERM "$pid" 2>/dev/null || true; fi
  done
  for ((count = 0; count < tenths; count++)); do
    any_running=false
    for pid in "${descendants[@]}" "$root"; do
      if process_is_running "$pid"; then any_running=true; break; fi
    done
    [[ "$any_running" == false ]] && break
    sleep 0.1
  done
  for pid in "${descendants[@]}" "$root"; do
    if process_is_running "$pid"; then kill -KILL "$pid" 2>/dev/null || true; fi
  done
  wait "$root" 2>/dev/null || true
  for pid in "${descendants[@]}" "$root"; do
    process_is_running "$pid" && return 1
  done
  return 0
}
