# drafter/ — self-distillation data, calibrated int4 requant, MTP fine-tuning, DFlash2 requant

Tooling used to build the single-user "fast" variant of the model
(`models/Qwen3.8-27B-W4A16-AutoRound-fast`, prebuilt on the Hub as
`syvai/qwen3.8-27b-3090-fast-variant`; `prepare/fetch_fast_variant.py` assembles it). It also
contains a complete MTP-head fine-tuning pipeline that, honestly, did **not** move the
needle — kept because the negative result is informative and the same data feeds the
things that did work.

Everything here runs on the 3090 in the serving venv; ~6 h of GPU time end to end.

## What actually mattered (in order)

1. **The draft-head vocabulary.** The MTP drafter scores a 40,960-row slice of `lm_head`
   (`prepare/build_draft_vocab.py`); a token outside that slice can never be drafted, so every
   such token is a guaranteed rejection *and* truncates the chain. The originally shipped id
   list (counted over Danish web text, Wikipedia, Python, and 8.8M tokens of older outputs)
   covered 92.1% of what the model actually generates — 83% on code. A list counted over
   5.4M tokens of the model's own outputs (this pipeline, `gen_data.py`) covers 97.5%
   (96% on code). Nothing else changed: 98.0 → 108.6 tok/s greedy, 90.0 → 107.4 at
   default sampling. Coverage barely improves past 40k rows (49k: 98.2%; the model only
   ever emits ~54k distinct tokens), and 49k measured no faster.
2. **GPTQ-calibrated int4 for lm_head and the MTP module.** Round-to-nearest int4 costs
   +1.5% perplexity on lm_head (KL to the bf16 head 0.0068) and ~2% acceptance on the
   MTP module. GPTQ with a Hessian from 300k captured hidden states (`gptq_lm_head.py`)
   halves the lm_head KL (0.0029, +0.6% PPL, GSM8K 96.5% unchanged) and the MTP
   Hessians from `train_mtp.py --dump-hessians` keep acceptance intact
   (`requant_mtp_gptq.py`). Together: −1.8 ms per decode step (108.6 → 118.8 greedy).
3. **Fine-tuning the MTP head: no.** Distilling the target's own distribution into the
   drafter (KL over the draft vocab, unrolled depth-2 chains, 7M tokens, one epoch)
   halves the KL and looks great on the naive metric — until you score only response
   tokens against the *actual* next token, where top-1 agreement is unchanged
   (0.685 → 0.685) and vLLM's acceptance moves within noise. Qwen's head is already at the
   ceiling of a single-layer chain drafter for greedy top-1 on this data; the KL gains
   were on prompt tokens and on positions whose true token is outside the draft vocab.
   `train_mtp.py --eval-only` with `--depths 4` prints the greedy chain simulation that
   matches vLLM (2.5 vs 2.6 tok/step for the original head).

## Pipeline

### Frozen selector-data intake

`collect_prompts.py` is also the source-controlled intake stage for AEON-targeted
DFlash selector adaptation. Its default is a bounded, network-free dry run:

```bash
V=venv/bin/python
$V drafter/collect_prompts.py
$V drafter/collect_prompts.py --manifest-only
```

The plan comes from `selector_sources.json`. Every dataset is pinned to an exact
40-character revision and exact file path, size, SHA-256, dataset-card license
value, and source URL. A missing dataset-card license is represented as `null`
with `dataset-card-missing`; it is not silently relabeled. `da-instruction` and
`reasoning-v1` therefore remain personal-evaluation-only pending provenance,
and skolegpt remains personal-evaluation-only under CC-BY-NC-4.0. Their presence
makes the whole mixed corpus non-production. Both the per-source and aggregate
status are explicit in every plan/receipt. The current pinned download ceiling
is reported before collection.

Collection is explicit and refuses to replace existing generated data unless
`--overwrite` is supplied:

```bash
$V drafter/collect_prompts.py --apply --personal-evaluation-only
```

The acknowledgement does not make those sources production-eligible. A future
production corpus must resolve their provenance or remove them in a reviewed
manifest revision; the receipt will then derive a production-eligible status.

Alternatively, `--production-eligible-only` deterministically removes every
restricted source before calculating the download plan or calling the downloader:

```bash
$V drafter/collect_prompts.py --production-eligible-only
$V drafter/collect_prompts.py --apply --production-eligible-only
```

The receipt records the full manifest hash, resolved eligible-manifest hash,
exact included and filtered source sets, planned bytes, and prompt ceiling. This
mode needs no personal-evaluation acknowledgement and marks the aggregate corpus
production-eligible; the original mixed-corpus path and behavior remain available.

Apply mode verifies every downloaded file against the manifest before parsing.
It normalizes Unicode and line endings without collapsing prose/code whitespace,
deduplicates canonical conversations by SHA-256, applies deterministic source
selection, and freezes a source-stratified 60/20/20 train/validation/test split.
The split is assigned at prompt level, so no turns from one conversation cross
partitions. Thinking-mode assignment is independently hash-derived.

`fixture_exclusions.json` reserves exact normalized prompt hashes from the local
speed suite, Agent Fabric synthesis/copy speed fixtures, Pi harness tasks, the
quality battery, and long-context LABD tasks. It also records evaluation-only
dataset/corpus provenance. Refresh those hashes deliberately when an upstream
fixture changes; do not learn from evaluation trajectories or generated context
corpora. Both the canonical conversation and each individual user turn are
checked, so wrapping a reserved fixture in chat history cannot evade exclusion.
The output retains only public dataset messages plus provenance hashes.
The private receipt contains counts, pinned revisions, file/manifest hashes, and
split totals—not prompts, cache paths, environment values, credentials, or HTTP
headers. Dry-run and manifest-only modes write nothing and perform no downloads.

Run the CPU-only checks with:

```bash
$V drafter/tests/test_collect_prompts.py
```

### Hidden-projection rank-16 selector experiment

`selector_adaptation.py` is the CPU-only control plane for the first selector
experiment. It does not capture traces or train on the GPU. It first inspects the
actual local DFlash checkpoint and refuses to claim compatibility unless it finds
`DFlash2DraftModel`, hidden size 5120, selector rank 256/top-k 16/block size 8,
target taps 5/19/33/47/61, and the BF16 tensor
`candidate_selector.hidden_projection.weight` with shape `[256, 5120]`. The
checkpoint config and model hashes are retained in the plan.

```bash
$V drafter/selector_adaptation.py
$V drafter/selector_adaptation.py --receipt /tmp/selector-plan.json
```

The default is a network-free, GPU-free dry-run. The optional mode-0600 receipt
contains hashes, source-policy status, the exact capture contract, and three
frozen seed runs (17, 29, 43), but no prompt text, local absolute paths,
environment, headers, or credentials. Training remains ineligible until a trace
passes the oracle gates.

`selector_trace_schema.json` is the exact capture boundary. A future instrumented
DFlash run must write one record per target verification step as uncompressed
`.npy` arrays. It records stable prompt/source/split IDs, temperature, step and
anchor IDs, raw BF16 hidden-state bits, k=16 candidates, unary and selector
scores, proposal and target candidate log probabilities, realized tokens, valid
slots, and accepted count. It must not write prompt/messages/content. The trace
manifest pins both target and draft checkpoints, capture configuration, corpus
receipt/manifest, source revisions, frozen 60/20/20 split map, and every shard's
path, shape, byte size, and SHA-256. Validation uses memory maps and rejects path
traversal, undeclared sources, drifted draft checkpoints, and prompt-bearing
metadata.

```bash
$V drafter/selector_adaptation.py --trace-manifest /path/to/trace/manifest.json \
  --receipt /tmp/selector-oracle.json
```

Before any training, the CPU oracle computes greedy acceptance from exact target
membership in each slot's candidate set and sampled expected acceptance from the
target probability mass captured by those candidates. On the bottom acceptance
quartile it stops unless greedy oracle acceptance is at least 2.46 and at least
20% over baseline, sampled oracle expectation is at least 2.29, and each
temperature has at least eight distinct prompts. These are feasibility gates,
not quality claims. Passing them permits—but does not perform—the three-seed,
rank-16, alpha-16 training plan in `selector_adaptation_config.json`. That
contract freezes FP32 AdamW, batch/accumulation, clipping, constant scheduling,
deterministic algorithms, zero data workers, and prompt-ID-hash shuffling;
the loss teacher-forces anchor/target predecessors, uses target-candidate CE for
greedy rows and forward KL over renormalized target candidate mass for sampled
rows, and reports every missing-target exclusion. Validation selects a seed and
the test split is revealed once.

An adapter artifact contains exactly F32 `lora_A[16,5120]` and
`lora_B[256,16]`, plus base checkpoint, adaptation-config, trace-manifest, and
seed provenance. Export defaults to planning only. `--apply-export` writes a new
checkpoint atomically, leaves the base immutable, and verifies that the complete
tensor set is unchanged and only
`candidate_selector.hidden_projection.weight` differs:

```bash
$V drafter/selector_adaptation.py --adapter /path/to/adapter.safetensors \
  --export /path/to/new-candidate
$V drafter/selector_adaptation.py --adapter /path/to/adapter.safetensors \
  --export /path/to/new-candidate --apply-export --receipt /tmp/export.json
```

Because the currently pinned mixed prompt corpus includes unresolved-license and
CC-BY-NC sources, its plans and derived candidates remain
personal-evaluation-only. This scaffolding does not promote an export or claim
runtime compatibility. Capture, optimization, isolated quality evaluation, and
serving integration remain separate reviewed stages.

Run all selector CPU checks with:

```bash
$V drafter/tests/test_selector_adaptation.py
```

#### Real trace capture (deferred GPU stage)

`selector_trace_capture.py` is the bounded execution path for producing that
schema. Its default remains a read-only CPU plan:

```bash
$V drafter/selector_trace_capture.py
$V drafter/selector_trace_capture.py --receipt /tmp/selector-capture-plan.json
```

The plan statically verifies the three installed vLLM source surfaces it must
observe and hashes them, selects 48 corpus prompts deterministically across all
three eligible sources and all frozen splits, and reports 96 requests (greedy
and temperature 1), a 4,608-record ceiling, 256 MiB trace ceiling, 159,045,120
raw-byte worst case, and an estimated 20–35 minute GPU outage. Planning does not
import a model, use the GPU/network, write a trace, stop a service, or alter
site-packages.

The actual run is deliberately deferred until the active topology experiment
and RC evaluations have finished and an external operator has stopped the
production model service:

```bash
$V drafter/selector_trace_capture.py --apply --production-stopped
```

Apply mode is a single-request, eager, lookup-off DFlash2 run with depth 3 and
k=16. A source-controlled in-memory overlay observes the selector proposal and
the following rejection-verification event; it never patches files on disk.
The overlay is restored in `finally`, and process exit is the crash rollback.
The capture itself does not manage, restart, or modify the production service.

Every record contains prompt ID, source index, split, temperature, and numeric
selector/verifier tensors only—never messages or prompt text. Prompt tokens are
bounded at 4,096, output at 192, and verified steps at 48 per prompt. Each
256-record `.npy` shard is written to a private temporary directory, hashed and
size-checked, then atomically renamed; the mode-0600 progress receipt is replaced
after every shard. The final manifest hashes the corpus receipt, resolved corpus
manifest, adaptation/capture/schema configs, overlay and installed source files,
both checkpoints and every emitted array. A failed run retains only completed
atomic shards and a bounded failure receipt.

Offline coverage includes exact-schema replay, mmap validation, record/byte
ceilings, deterministic source/split selection, static installed-source checks,
and adversarial overlay rollback:

```bash
$V drafter/tests/test_selector_trace_capture.py
```

The downstream generation/capture commands below continue to consume
`drafter/data/prompts.jsonl`; existing data is left untouched by default.

```bash
V=venv/bin/python
$V drafter/collect_prompts.py --apply --personal-evaluation-only  # 6.8k ceiling; policy above
VLLM_MARLIN_INPUT_DTYPE=int8 VLLM_MARLIN_INT8_INCLUDE_RE=mlp $V drafter/gen_data.py   # 2.2 h, 5.4M output tokens
$V drafter/capture.py                         # 1.7 h: hidden states of every token (74 GB memmap), in-process
                                              #   vLLM hook on GPUModelRunner._model_forward
# draft vocab from the model's own outputs -> prepare/draft_vocab_ids.json (the shipped list)
$V drafter/train_mtp.py --out drafter/runs/e --eval-only 1 --draft-ids prepare/draft_vocab_ids.json \
     --max-seqs 400 --val-frac 0.4 --depths 2 --dump-hessians drafter/runs/e/mtp_hessians.pt
$V drafter/gptq_lm_head.py models/Qwen3.8-27B-W4A16-AutoRound models/tmp-lm4 --bits 4 --calib-rows 300000
$V prepare/build_draft_vocab.py models/tmp-lm4 --ids prepare/draft_vocab_ids.json   # int4 draft head from the int4 lm_head
$V drafter/requant_mtp_gptq.py models/tmp-lm4 models/Qwen3.8-27B-W4A16-AutoRound-fast drafter/runs/e/mtp_hessians.pt --bits 4
```

Optional fine-tune (for the record): `train_mtp.py --out runs/r --depths 2 --depth-weights 1,0.5
--epochs 1 --lr 3e-5 --micro-tokens 4096` (~30 min/epoch at 4k tok/s), then `export_mtp.py`.
The trainer reproduces vLLM's drafter to 1% (checked by replaying captured drafter calls
with their KV history) so its numbers are trustworthy; use `--eval-only` first, response
tokens only, true-token criterion.

## DFlash2 drafter: W4A16 requantization

`SPEC=dflash2` single-user mode uses [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)
(5 Qwen3-style layers, hidden 5120, 8 KV heads × 128, MLP 17408, an `fc` that projects the
target's layer 5/19/33/47/61 hidden states, dynamic convs, a candidate selector; 1.92B
params, 3.85 GB bf16). Read once per decode step that is ~5 ms on a 3090 and a 21k-token
KV pool, so it ships requantized to W4A16 compressed-tensors (Marlin), 1.19 GB:
[syvai/Qwen3.8-27B-DFlash2-W4A16](https://huggingface.co/syvai/Qwen3.8-27B-DFlash2-W4A16)
(`prepare/fetch_dflash2.py`). To rebuild it:

```bash
V=venv/bin/python
$V prepare/fetch_dflash2.py --bf16                               # models/Qwen3.8-27B-DFlash2 (3.85 GB)
# 1. Hessians from the drafter's OWN inputs: vLLM in-process, eager (hooks), the bf16 drafter
#    speculating on 400 prompts of data/gen.jsonl at model-default sampling, ~20 min;
#    hooks on qkv_proj / o_proj / gate_up_proj (GPU fp32 Hessians), down_proj / fc (rows
#    dumped to memmaps, reduced on the GPU in a re-exec'd process), plus the input of the
#    fused context-KV precompute (the k/v rows are applied to those too). ~56 GB of scratch.
DRAFT=models/Qwen3.8-27B-DFlash2 $V drafter/capture_dflash2.py --prompts 400 --max-tokens 384
# 2. GPTQ int4 g128 for the 35 layer matrices + fc (k/v blend the context Hessian in),
#    compressed-tensors export with the vLLM-prefix ignore list (~40 s, GPU must be free:
#    the fc Hessian is 25600^2)
$V drafter/quant_dflash2.py models/Qwen3.8-27B-DFlash2 models/Qwen3.8-27B-DFlash2-W4A16 drafter/runs/dflash2/hessians.pt
```

What the measurements said (8 realistic prompts × 1,024 tokens, fast-variant target):

- int4 GPTQ keeps greedy acceptance (3.34-3.65 vs 3.54 tokens per step for bf16) and loses
  ~5% at the model's default sampling (3.2 vs 3.4): noise in q hurts the acceptance
  *probability*, not the argmax. Per step it reads 2.7 GB less (31.4 → 28 ms with the base
  target, 26.5 ms with the fast variant), which is what turns DFlash2 from a wash into a
  win on this card.
- `fc` in bf16 instead of int4 (+0.26 GB): no acceptance difference (3.17 vs 3.17).
- Blending the context-KV input distribution into the k/v Hessians (the k/v rows are also
  applied to the context rows by the fused precompute, so on paper this is the right
  calibration): **7% worse** greedy acceptance, 3.34 → 3.12 tokens per step, 126 → 118 tok/s.
  It looked equal on a single default-sampling run, which is how it nearly shipped; greedy is
  the reproducible signal here (four repeats land within 1.5 tok/s, step counts identical).
  `quant_dflash2.py` still supports it — pass a Hessian file containing `ctx_kv` — but the
  shipped drafter does not use it.
- Applying the request's top-k/top-p to the selector walk's 16-candidate proposal (cached
  truncated, so the verify stays lossless — the DFlash2 analogue of the MTP draft
  truncation): +2%, inside the noise; on by default (`VLLM_DFLASH2_DRAFT_TOPK_TOPP=0` off).
- Relative weight error of the int4 matrices: 0.147 mean (Frobenius), like the MTP module.

## Notes that cost time

- `capture.py` aligns hidden states by vLLM's request ids, which are `"<counter>-<uuid>"`
  in 0.27, and by `input_batch.req_ids` order within a step.
- Decode-time hidden states differ from prefill ones by ~0.9% (fp16 recurrent state);
  training on either gives the same drafter.
- Positions right after a rejection are systematically harder: vLLM's per-position
  acceptance is measured there, so it sits ~5 points below a whole-sequence top-1 rate.
  The chain simulation in `train_mtp.py --eval-only` accounts for that.
- Greedy decoding with speculation is not bit-deterministic across drafter configs
  (verify batches of 5 vs 1 token round differently), so 8 prompts × 1k tokens has a
  ±3% spread on tokens/step. Repeat before believing a 2% difference. With DFlash2 the
  greedy spread is wider (3.1-3.6 tokens per step across launch configs), default sampling
  ±5% per run.
- `capture_dflash2.py`: an in-process vLLM engine does not give its GPU memory back on
  `del llm`; the Hessian reduction re-execs the process. The fused `qkv_proj.weight_shape`
  parameter only holds the last-loaded shard's shape — derive the dense shape from
  `weight_packed`/`input_size` (the backport's `_dense_kv_rows` does).
