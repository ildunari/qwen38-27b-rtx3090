#!/usr/bin/env python3
"""Plan or execute a bounded, prompt-free DFlash2 selector trace capture.

Default mode is CPU-only and read-only. ``--apply`` is an explicit, isolated,
single-process GPU workload; it never edits installed vLLM files or manages services.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
import time
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Iterator

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_CONFIG = HERE / "selector_capture_config.json"
DEFAULT_ADAPTATION = HERE / "selector_adaptation_config.json"
DEFAULT_SCHEMA = HERE / "selector_trace_schema.json"
DEFAULT_CORPUS = HERE / "data" / "prompts.jsonl"
DEFAULT_CORPUS_RECEIPT = HERE / "data" / "selector-collection-receipt.json"
DEFAULT_TARGET = REPO / "models" / "Qwen3.8-27B-AEON-W4A16-AutoRound"
DEFAULT_DRAFT = REPO / "models" / "Qwen3.8-27B-DFlash2-W4A16"
DEFAULT_OUTPUT = HERE / "runs" / "selector-trace-r16"
TRACE_SCHEMA_NAME = "aeon-dflash-selector-trace-v1"
SOURCE_FILES = {
    "selector": "model_executor/models/qwen3_dflash2.py",
    "speculator": "v1/worker/gpu/spec_decode/dflash2/speculator.py",
    "rejection_sampler": "v1/worker/gpu/spec_decode/rejection_sampler.py",
}


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def validate_capture_config(config: dict[str, Any], adaptation: dict[str, Any]) -> None:
    if config.get("schema") != 1 or config.get("capture_id") != TRACE_SCHEMA_NAME:
        raise ValueError("unsupported selector capture config")
    exact = {
        "depth": adaptation["capture"]["verify_depth"],
        "selector_top_k": adaptation["capture"]["selector_top_k"],
        "lookup": False,
        "temperatures": adaptation["capture"]["temperatures"],
    }
    if any(config.get(key) != value for key, value in exact.items()):
        raise ValueError("capture config conflicts with the frozen adaptation contract")
    if config["max_output_tokens"] > adaptation["capture"]["max_output_tokens"]:
        raise ValueError("capture output-token cap exceeds adaptation contract")
    if config["max_records"] != (
        config["prompt_limit"] * len(config["temperatures"]) * config["max_steps_per_prompt"]
    ):
        raise ValueError("record cap must equal prompt x temperature x step ceilings")
    if not 1 <= config["records_per_shard"] <= config["max_records"]:
        raise ValueError("invalid shard record limit")
    if config["engine"] != {
        "max_model_len": 8192, "max_num_seqs": 1, "max_num_batched_tokens": 2048,
        "gpu_memory_utilization": 0.93, "attention_backend": "FLASH_ATTN",
        "kv_cache_dtype": "bfloat16", "mamba_ssm_cache_dtype": "float16",
        "enforce_eager": True, "enable_prefix_caching": False,
    }:
        raise ValueError("capture engine must remain the frozen single-request eager plan")


def vllm_source_root() -> Path:
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.submodule_search_locations is None:
        raise RuntimeError("vLLM is not installed in the capture environment")
    return Path(next(iter(spec.submodule_search_locations)))


def inspect_runtime_sources(root: Path | None = None) -> dict[str, Any]:
    root = root or vllm_source_root()
    anchors = {
        "selector": ("class CandidateSelector", "hidden = self.hidden_projection(hidden_states)",
                     "return _score_edges("),
        "speculator": ("class DFlash2Speculator", "def _generate_draft(",
                       "scores = self.model.model.candidate_selector("),
        "rejection_sampler": ("class RejectionSampler", "def _verify(",
                              "processed_logits = self.sampler.apply_sampling_params("),
    }
    files = {}
    for label, relative in SOURCE_FILES.items():
        path = root / relative
        text = path.read_text(encoding="utf-8")
        missing = [anchor for anchor in anchors[label] if anchor not in text]
        if missing:
            raise RuntimeError(f"installed vLLM {label} source is incompatible: {missing}")
        files[label] = {"relative_path": f"vllm/{relative}", "sha256": sha256_file(path)}
    return {"compatible": True, "files": files}


def model_provenance(checkpoint: Path) -> dict[str, Any]:
    config_path = checkpoint / "config.json"
    weights = sorted(checkpoint.glob("model*.safetensors"))
    if not config_path.is_file() or not weights:
        raise FileNotFoundError(f"checkpoint is incomplete: {checkpoint.name}")
    entries = [{"name": path.name, "size": path.stat().st_size, "sha256": sha256_file(path)}
               for path in weights]
    model_hash = entries[0]["sha256"] if len(entries) == 1 and entries[0]["name"] == "model.safetensors" \
        else json_sha256(entries)
    return {
        "name": checkpoint.name, "config_sha256": sha256_file(config_path),
        "model_sha256": model_hash, "weight_files": entries,
    }


def load_corpus(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("selector corpus is empty or malformed")
    return rows


def choose_prompts(rows: list[dict[str, Any]], limit: int, seed: str) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["src"], row["split"])].append(row)
    for values in groups.values():
        values.sort(key=lambda row: hashlib.sha256(
            f"{seed}\0{row['content_sha256']}\0selector-trace".encode()
        ).hexdigest())
    queues = {key: deque(values) for key, values in sorted(groups.items())}
    selected = []
    while len(selected) < limit and any(queues.values()):
        for key in sorted(queues):
            if queues[key] and len(selected) < limit:
                selected.append(queues[key].popleft())
    if len(selected) < limit:
        raise ValueError(f"corpus has only {len(selected)} selectable prompts for limit {limit}")
    return selected


def record_nbytes(schema: dict[str, Any]) -> int:
    total = 0
    for contract in schema["arrays"].values():
        count = 1
        for dimension in contract["shape"][1:]:
            count *= dimension
        total += count * np.dtype(contract["dtype"]).itemsize
    return total


class TraceWriter:
    """Bounded shard writer: every shard and state receipt is atomically published."""

    def __init__(self, root: Path, schema: dict[str, Any], manifest_base: dict[str, Any],
                 max_records: int, max_bytes: int, records_per_shard: int):
        if root.exists():
            raise FileExistsError(f"refusing existing capture directory: {root}")
        root.mkdir(parents=True, mode=0o700)
        os.chmod(root, 0o700)
        self.root, self.schema, self.manifest_base = root, schema, manifest_base
        self.max_records, self.max_bytes = max_records, max_bytes
        self.records_per_shard = records_per_shard
        self.buffer: list[dict[str, np.ndarray]] = []
        self.shards: list[dict[str, Any]] = []
        self.records = 0
        self.bytes = 0
        self.started = time.time()
        self.overlay_restored = False
        self._write_receipt("running")

    def _coerce(self, record: dict[str, Any]) -> dict[str, np.ndarray]:
        if set(record) != set(self.schema["arrays"]):
            raise ValueError("capture record differs from selector trace schema")
        output = {}
        for name, contract in self.schema["arrays"].items():
            expected = tuple(contract["shape"][1:])
            value = np.asarray(record[name], dtype=contract["dtype"])
            if value.shape != expected:
                raise ValueError(f"capture record shape mismatch for {name}: {value.shape}")
            output[name] = value
        return output

    def append(self, record: dict[str, Any]) -> None:
        if self.records + len(self.buffer) >= self.max_records:
            raise RuntimeError("selector trace record ceiling reached")
        self.buffer.append(self._coerce(record))
        if len(self.buffer) >= self.records_per_shard:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        shard_name = f"shard-{len(self.shards):05d}"
        temporary = Path(tempfile.mkdtemp(prefix=f".{shard_name}.", dir=self.root))
        arrays, shard_bytes = {}, 0
        try:
            for name in self.schema["arrays"]:
                value = np.stack([record[name] for record in self.buffer], axis=0)
                path = temporary / f"{name}.npy"
                np.save(path, value, allow_pickle=False)
                with path.open("rb") as handle:
                    os.fsync(handle.fileno())
                size = path.stat().st_size
                shard_bytes += size
                arrays[name] = {"file": path.name, "shape": list(value.shape),
                                "size": size, "sha256": sha256_file(path)}
            if self.bytes + shard_bytes > self.max_bytes:
                raise RuntimeError("selector trace byte ceiling would be exceeded")
            os.replace(temporary, self.root / shard_name)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        self.shards.append({"path": shard_name, "arrays": arrays})
        self.records += len(self.buffer)
        self.bytes += shard_bytes
        self.buffer.clear()
        self._write_receipt("running")

    def _write_receipt(self, status: str, error: str | None = None) -> None:
        value = {
            "schema": 1, "capture_id": TRACE_SCHEMA_NAME, "status": status,
            "records": self.records, "shards": len(self.shards), "trace_bytes": self.bytes,
            "max_records": self.max_records, "max_trace_bytes": self.max_bytes,
            "started_unix": self.started, "prompt_text_written": False,
            "overlay_scope": "process-local-in-memory", "site_packages_modified": False,
            "overlay_source_sha256": self.manifest_base["runtime_overlay"]["source_sha256"],
            "installed_source_hashes": {
                key: value["sha256"]
                for key, value in self.manifest_base["runtime_overlay"]["files"].items()
            },
            "overlay_restored": self.overlay_restored,
        }
        if error:
            value["error_type"] = error
        atomic_json(self.root / "capture-receipt.json", value)

    def finish(self) -> Path:
        self.flush()
        manifest = {**self.manifest_base, "shards": self.shards}
        atomic_json(self.root / "manifest.json", manifest)
        self._write_receipt("validating")
        return self.root / "manifest.json"

    def mark_complete(self) -> None:
        self._write_receipt("complete")

    def fail(self, error: BaseException) -> None:
        self._write_receipt("failed", type(error).__name__)


class CaptureState:
    def __init__(self, writer: TraceWriter, max_steps_per_prompt: int):
        self.writer = writer
        self.max_steps = max_steps_per_prompt
        self.current: dict[str, Any] | None = None
        self.partial: dict[str, Any] | None = None
        self.pending: dict[str, Any] | None = None
        self.processed_verifications: list[dict[str, Any]] = []
        self.step = 0
        self.discarded_unverified = 0
        self.overlay_restored = False

    def begin(self, metadata: dict[str, Any], temperature: float) -> None:
        if self.current is not None:
            raise RuntimeError("capture prompt overlap is forbidden")
        self.current = {**metadata, "temperature": temperature}
        self.partial = self.pending = None
        self.step = 0

    def end(self) -> None:
        if self.pending is not None:
            self.discarded_unverified += 1
        self.current = self.partial = self.pending = None

    def selector(self, candidate_ids, unary_logits, hidden_states, anchor_token_ids, scores) -> None:
        if self.current is None or self.step >= self.max_steps:
            return
        if candidate_ids.shape[0] != 1:
            raise RuntimeError("selector capture requires max_num_seqs=1")
        self.partial = {
            "candidate_ids": candidate_ids.detach().cpu(),
            "unary_logits": unary_logits.detach().cpu(),
            "hidden": hidden_states.detach().cpu(),
            "anchor": anchor_token_ids.detach().cpu(),
            "scores": scores.detach().cpu(),
        }

    def drafted(self, speculator) -> None:
        if self.partial is None or self.current is None or self.step >= self.max_steps:
            return
        import torch
        depth = self.partial["candidate_ids"].shape[1]
        if depth != 3 or self.partial["candidate_ids"].shape[2] != 16:
            raise RuntimeError("live selector shape differs from depth3/k16 contract")
        req_state = int(speculator.sample_idx_mapping[0].item())
        candidates = self.partial["candidate_ids"][0].to(torch.int64)
        draft_logits = speculator.draft_logits[req_state, :depth].detach().float()
        # The live cache is -inf outside these k candidates, so normalizing the
        # gathered values is exactly the proposal distribution without copying V to CPU.
        candidate_logits = draft_logits.gather(-1, candidates.to(draft_logits.device))
        proposal = torch.log_softmax(candidate_logits, dim=-1).cpu()
        self.pending = {**self.partial,
                        "selected": speculator.draft_tokens[0, :depth].detach().cpu(),
                        "proposal": proposal}
        self.partial = None

    def processed(self, processed_logits, vocab_size: int | None = None) -> None:
        if self.pending is None or self.current is None:
            return
        import torch
        candidates = self.pending["candidate_ids"][0].to(
            device=processed_logits.device, dtype=torch.int64
        )
        # Match rejection_sample's min(target_vocab, draft_vocab) normalization.
        active = processed_logits[:3, :vocab_size].detach().float()
        target_logs = active.gather(-1, candidates) - torch.logsumexp(
            active, dim=-1, keepdim=True
        )
        self.processed_verifications.append({
            "target_logs": target_logs.cpu(),
            "greedy_ids": active.argmax(dim=-1).to(torch.int32).cpu(),
        })

    def verified(self, output) -> None:
        if self.pending is None or self.current is None:
            return
        import torch
        if len(self.processed_verifications) != 1:
            raise RuntimeError("capture requires one unchunked rejection verification")
        processed = self.processed_verifications[0]
        event, depth = self.pending, 3
        target_logs = processed["target_logs"]
        accepted = max(0, min(depth, int(output.num_sampled[0].item()) - 1))
        valid_count = depth if accepted == depth else accepted + 1
        valid = torch.zeros(depth, dtype=torch.uint8); valid[:valid_count] = 1
        if self.current["temperature"] == 0.0:
            target_ids = processed["greedy_ids"]
        else:
            target_ids = torch.zeros(depth, dtype=torch.int32)
            target_ids[:valid_count] = output.sampled_token_ids[0, :valid_count].detach().cpu().to(torch.int32)
        hidden = event["hidden"][0].to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        record = {
            "prompt_id": self.current["prompt_id"], "source_id": self.current["source_id"],
            "split_id": self.current["split_id"], "temperature": self.current["temperature"],
            "step_index": self.step, "anchor_token_id": int(event["anchor"][0]),
            "hidden_bf16_bits": hidden,
            "candidate_ids": event["candidate_ids"][0].numpy(),
            "unary_logits": event["unary_logits"][0].numpy(),
            "selector_scores": event["scores"][0].numpy(),
            "proposal_logprobs": event["proposal"].numpy(),
            "target_candidate_logprobs": target_logs.numpy(),
            "selected_token_ids": event["selected"].numpy(),
            "target_token_ids": target_ids.numpy(), "valid_slots": valid.numpy(),
            "accepted_count": accepted,
        }
        self.writer.append(record)
        self.step += 1
        self.pending = None


@contextlib.contextmanager
def capture_overlay(state: CaptureState) -> Iterator[dict[str, Any]]:
    """Install process-local wrappers and restore originals in every exit path."""
    from vllm.model_executor.models.qwen3_dflash2 import CandidateSelector
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    originals = {
        "selector": CandidateSelector.forward,
        "draft": DFlash2Speculator._generate_draft,
        "verify": RejectionSampler._verify,
        "call": RejectionSampler.__call__,
    }

    def selector_forward(self, candidate_ids, unary_logits, hidden_states, anchor_token_ids):
        scores = originals["selector"](self, candidate_ids, unary_logits, hidden_states, anchor_token_ids)
        state.selector(candidate_ids, unary_logits, hidden_states, anchor_token_ids, scores)
        return scores

    def generate_draft(self, *args, **kwargs):
        result = originals["draft"](self, *args, **kwargs)
        state.drafted(self)
        return result

    def verify(self, *args, **kwargs):
        result = originals["verify"](self, *args, **kwargs)
        draft_logits = args[1] if len(args) > 1 else kwargs.get("draft_logits")
        vocab_size = None if draft_logits is None else draft_logits.shape[-1]
        state.processed(result[0], vocab_size)
        return result

    def reject_call(self, *args, **kwargs):
        state.processed_verifications = []
        output = originals["call"](self, *args, **kwargs)
        state.verified(output)
        return output

    CandidateSelector.forward = selector_forward
    DFlash2Speculator._generate_draft = generate_draft
    RejectionSampler._verify = verify
    RejectionSampler.__call__ = reject_call
    try:
        yield {"installed": True, "scope": "process-local-in-memory"}
    finally:
        CandidateSelector.forward = originals["selector"]
        DFlash2Speculator._generate_draft = originals["draft"]
        RejectionSampler._verify = originals["verify"]
        RejectionSampler.__call__ = originals["call"]
        state.overlay_restored = True
        if CandidateSelector.forward is not originals["selector"]:
            raise RuntimeError("selector capture overlay rollback failed")


def build_manifest_base(args: argparse.Namespace, config: dict[str, Any], schema: dict[str, Any],
                        corpus_receipt: dict[str, Any], runtime: dict[str, Any],
                        hash_checkpoints: bool) -> dict[str, Any]:
    if corpus_receipt.get("production_eligible") is not True:
        raise ValueError("trace capture requires a production-eligible corpus receipt")
    if corpus_receipt.get("source_mode") != "production-eligible-only":
        raise ValueError("trace capture requires the filtered production corpus mode")
    source_map = [{"index": index, "id": source["id"], "revision": source["revision"]}
                  for index, source in enumerate(corpus_receipt["sources"])]
    base = {
        "trace_schema": schema["trace_schema"],
        "corpus_manifest_sha256": corpus_receipt["resolved_manifest_sha256"],
        "corpus_receipt_sha256": sha256_file(args.corpus_receipt),
        "corpus_use_policy": "production-eligible",
        "capture_config_sha256": sha256_file(args.adaptation_config),
        "capture_runner_config_sha256": sha256_file(args.config),
        "trace_schema_sha256": sha256_file(args.schema),
        "sources": source_map, "splits": {"0": "train", "1": "validation", "2": "test"},
        "runtime_overlay": {"source_sha256": sha256_file(Path(__file__)), **runtime},
    }
    if hash_checkpoints:
        base["target_checkpoint"] = model_provenance(args.target)
        base["draft_checkpoint"] = model_provenance(args.draft)
    return base


def dry_run_plan(args: argparse.Namespace) -> dict[str, Any]:
    config, adaptation, schema = load_json(args.config), load_json(args.adaptation_config), load_json(args.schema)
    validate_capture_config(config, adaptation)
    corpus_receipt = load_json(args.corpus_receipt)
    runtime = inspect_runtime_sources()
    manifest = build_manifest_base(args, config, schema, corpus_receipt, runtime, False)
    rows = load_corpus(args.corpus)
    selected = choose_prompts(rows, config["prompt_limit"], corpus_receipt["selection_seed"])
    raw_bytes = record_nbytes(schema) * config["max_records"]
    return {
        "schema": 1, "mode": "dry-run-plan", "capture_id": TRACE_SCHEMA_NAME,
        "gpu_used": False, "network_used": False, "service_action": False,
        "site_packages_modified": False, "production_rollback": "process-exit-or-finally",
        "runtime": runtime, "capture_config_sha256": sha256_file(args.config),
        "adaptation_config_sha256": sha256_file(args.adaptation_config),
        "trace_schema_sha256": sha256_file(args.schema),
        "corpus_receipt_sha256": sha256_file(args.corpus_receipt),
        "corpus_output_sha256": sha256_file(args.corpus),
        "selected_prompt_count": len(selected),
        "selected_source_counts": dict(sorted(Counter(
            row["src"] for row in selected).items())),
        "selected_split_counts": dict(sorted(Counter(
            row["split"] for row in selected).items())),
        "temperatures": config["temperatures"], "request_count": len(selected) * 2,
        "limits": {key: config[key] for key in (
            "prompt_limit", "max_prompt_tokens", "max_output_tokens", "max_steps_per_prompt",
            "max_records", "max_trace_bytes", "records_per_shard")},
        "raw_record_bytes": record_nbytes(schema), "worst_case_raw_trace_bytes": raw_bytes,
        "estimated_gpu_outage_minutes": config["estimated_gpu_outage_minutes"],
        "manifest_preview": manifest,
        "apply_preconditions": ["active topology experiment complete", "RC evals complete",
                                "production model service stopped by external operator"],
    }


def execute_capture(args: argparse.Namespace, plan: dict[str, Any]) -> dict[str, Any]:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_DFLASH2_LOOKUP"] = "0"
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    config, schema = load_json(args.config), load_json(args.schema)
    corpus_receipt = load_json(args.corpus_receipt)
    runtime = inspect_runtime_sources()
    manifest = build_manifest_base(args, config, schema, corpus_receipt, runtime, True)
    rows = choose_prompts(load_corpus(args.corpus), config["prompt_limit"], corpus_receipt["selection_seed"])
    source_index = {entry["id"]: entry["index"] for entry in manifest["sources"]}
    split_index = {"train": 0, "validation": 1, "test": 2}
    writer = TraceWriter(args.output, schema, manifest, config["max_records"],
                         config["max_trace_bytes"], config["records_per_shard"])
    state = CaptureState(writer, config["max_steps_per_prompt"])
    try:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        tokenizer = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
        engine = config["engine"]
        with capture_overlay(state):
            llm = LLM(
                model=str(args.target), served_model_name="selector-trace-target",
                speculative_config={"method": "dflash", "model": str(args.draft),
                                    "num_speculative_tokens": config["depth"]},
                enforce_eager=engine["enforce_eager"],
                gpu_memory_utilization=engine["gpu_memory_utilization"],
                max_model_len=engine["max_model_len"], max_num_seqs=engine["max_num_seqs"],
                max_num_batched_tokens=engine["max_num_batched_tokens"],
                attention_backend=engine["attention_backend"], kv_cache_dtype=engine["kv_cache_dtype"],
                mamba_ssm_cache_dtype=engine["mamba_ssm_cache_dtype"], language_model_only=True,
                enable_prefix_caching=engine["enable_prefix_caching"],
            )
            completed, skipped = 0, 0
            for temperature in config["temperatures"]:
                for row in rows:
                    token_ids = tokenizer.apply_chat_template(
                        row["messages"], tokenize=True, add_generation_prompt=True
                    )
                    if len(token_ids) > config["max_prompt_tokens"]:
                        skipped += 1
                        continue
                    state.begin({"prompt_id": row["id"], "source_id": source_index[row["src"]],
                                 "split_id": split_index[row["split"]]}, temperature)
                    try:
                        seed = int(hashlib.sha256(
                            f"{row['content_sha256']}\0{temperature}".encode()
                        ).hexdigest()[:8], 16)
                        sampling = SamplingParams(
                            max_tokens=config["max_output_tokens"], temperature=temperature,
                            top_p=config["sampling"]["top_p"], top_k=config["sampling"]["top_k"], seed=seed,
                        )
                        llm.generate([{"prompt_token_ids": token_ids}], sampling, use_tqdm=False)
                        completed += 1
                    finally:
                        state.end()
            if completed < len(config["temperatures"]) * 8:
                raise RuntimeError("fewer than eight prompts per temperature completed")
        writer.overlay_restored = state.overlay_restored
        manifest_path = writer.finish()
        from selector_adaptation import validate_trace_manifest
        validate_trace_manifest(
            manifest_path, schema, manifest["draft_checkpoint"],
            sha256_file(args.adaptation_config),
        )
        writer.mark_complete()
        return {**plan, "mode": "capture-complete", "gpu_used": True,
                "completed_requests": completed, "skipped_long_requests": skipped,
                "records": writer.records, "trace_bytes": writer.bytes,
                "manifest_sha256": sha256_file(manifest_path),
                "discarded_unverified_proposals": state.discarded_unverified}
    except BaseException as error:
        writer.overlay_restored = state.overlay_restored
        writer.fail(error)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument(
        "--production-stopped", action="store_true",
        help="required apply acknowledgement; this capture never stops/restarts the service",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--adaptation-config", type=Path, default=DEFAULT_ADAPTATION)
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--corpus-receipt", type=Path, default=DEFAULT_CORPUS_RECEIPT)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--draft", type=Path, default=DEFAULT_DRAFT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--receipt", type=Path, help="optional mode-0600 plan/final receipt")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.apply and not args.production_stopped:
        raise SystemExit("--apply requires --production-stopped after topology and RC work finish")
    plan = dry_run_plan(args)
    result = execute_capture(args, plan) if args.apply else plan
    if args.receipt:
        if args.receipt.exists():
            raise FileExistsError(f"refusing to replace receipt: {args.receipt}")
        atomic_json(args.receipt, result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
