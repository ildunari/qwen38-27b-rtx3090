# Cold-start late-bind diagnostic

This candidate-only experiment tests whether vLLM's pre-engine HTTP socket bind
causes the WSL2 cold-cache accept hang. It changes only the direct frontend:
`setup_server()` runs after `build_async_engine_client()` reports readiness.
Target model, DFlash2 depth 3, selector top-k 16, one HTTP worker, and 131072
maximum context remain fixed. The overlay never edits the installed package.

The runner defaults to a dry run and never stops or starts production. An
external maintenance envelope must stop `llama-router.service`, verify the GPU
is idle, invoke the experiment once, and restore production in a finally path.
The runner itself owns and always cleans only its candidate process group,
capture jobs, and validated isolated cache.

## Future live command

After the external envelope has stopped production:

```bash
cd /home/kosta/LocalDev/.worktrees/qwen38-27b-rtx3090/perf-4090-eval
bench/diagnose_cold_start_late_bind.sh \
  --apply --production-stopped --capture ss,nstat,strace
```

`tcpdump` is an additional opt-in capture, but it is currently not installed.
After a reviewed exact-version installation, append `,tcpdump`; that path also
requires passwordless sudo. It is bounded to 64 packets, a 96-byte snap length,
and 45 seconds. Strace is limited to accept/epoll syscalls for five seconds and
a 2048 KiB file limit. HTTP response bodies, headers, environment variables,
and model output are never captured.

Receipts are written atomically under
`/var/log/agent-fabric/model-perf/cold-start-late-bind-<UTC>.<random>/`. A valid
run must attest ordered engine-ready, socket-bound, and HTTP-started runtime
markers, one exact loopback listener afterward, and one receipt-owned PID.
Results are diagnostic-only and cannot authorize promotion.

## Interpretation and risks

- Healthy late bind strongly attributes the failure to the long-lived bound
  socket shared by the prior direct and detached experiments.
- Another hang shifts attention to uvloop/libuv or WSL2 TCP readiness. The
  optional packet, queue/counter, and epoll/accept evidence distinguishes a
  missing kernel handshake from a frontend that never services readiness.
- This is a source overlay against an exact installed vLLM seam. Source drift,
  an already instrumented package, missing capture tools, active production,
  a non-idle GPU, extra listeners, or ambiguous ownership all fail before or
  during the bounded candidate and trigger cleanup.
- The experiment intentionally causes a model-serving outage until the
  external maintenance envelope restores and verifies production.

Offline validation:

```bash
python3 bench/test_prepare_vllm_late_bind_overlay.py
bench/test_diagnose_cold_start_late_bind.sh
```

## Production integration contract

The live diagnostic established that late binding removes the cold-cache accept
hang: the candidate kept port 18085 closed throughout engine initialization,
then logged engine-ready before socket-bound and returned HTTP 200 immediately
for both `/version` and `/health`. Production activation remains default-off.

Agent Fabric should generate the overlay at its final, root-controlled runtime
path while holding the model-router install lock:

```bash
cd /home/kosta/LocalDev/.worktrees/qwen38-27b-rtx3090/perf-4090-eval
venv/bin/python bench/prepare_vllm_late_bind_overlay.py \
  --production \
  --vllm-root venv/lib/python3.12/site-packages/vllm \
  --destination /var/lib/agent-fabric/model-router/vllm-late-bind-overlay \
  --expected-source-sha256 cd4b83e85dc9d5aae808348d336e59b3064bee697012750d23c786de082a1c53
```

Generate directly at the final path; the shadow package contains absolute
symlinks and its manifest attests the final Python path. Agent Fabric then sets
both variables in the managed Qwen environment:

```text
VLLM_DIRECT_LATE_BIND=1
VLLM_LATE_BIND_OVERLAY_DIR=/var/lib/agent-fabric/model-router/vllm-late-bind-overlay
CTX=long
SPEC=dflash2
DFLASH_MAX_LEN=131072
API_SERVERS=1
EXTRA_ARGS=--enable-auto-tool-choice --tool-call-parser qwen3_xml --default-chat-template-kwargs={"reasoning_effort":"medium"}
```

`single-user/start_qwen.sh` verifies the installed source hash, manifest,
instrumented hash, two runtime markers, direct single-worker topology, and
source-controlled approved hash before prepending the overlay to `PYTHONPATH`.
Any source/package drift fails before vLLM launches. This hook changes no model
arguments: the managed route must retain `CTX=long`, `DFLASH_MAX_LEN=131072`,
the medium reasoning template default, and the existing reasoning/tool parsers.

Rollback is exact and does not edit the vLLM installation: remove
`VLLM_DIRECT_LATE_BIND` from the managed environment and restart through the
normal Agent Fabric rollback envelope. Preserve the generated overlay and its
manifest with the deployment receipt until rollback verification completes;
then it may be removed as a version-owned generated artifact.
