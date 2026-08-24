#!/usr/bin/env python3
"""CPU-only contracts, oracle analysis, and reversible export for DFlash selector LoRA."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open


HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_CONFIG = HERE / "selector_adaptation_config.json"
DEFAULT_TRACE_SCHEMA = HERE / "selector_trace_schema.json"
DEFAULT_CHECKPOINT = REPO / "models" / "Qwen3.8-27B-DFlash2-W4A16"
TARGET_TENSOR = "candidate_selector.hidden_projection.weight"
SPLITS = {0: "train", 1: "validation", 2: "test"}
SHA256_LENGTH = 64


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


def validate_config(config: dict[str, Any]) -> None:
    if config.get("schema") != 1:
        raise ValueError("unsupported adaptation config schema")
    req = config["model_requirements"]
    if req["target_tensor"] != TARGET_TENSOR or req["target_shape"] != [256, 5120]:
        raise ValueError("adaptation target must be the inspected hidden projection")
    training = config["training"]
    if training["rank"] != 16 or training["seeds"] != [17, 29, 43]:
        raise ValueError("first experiment must use rank 16 and exactly three frozen seeds")
    deterministic = {
        "optimizer": "adamw", "optimizer_betas": [0.9, 0.999], "optimizer_eps": 1e-8,
        "scheduler": "constant", "microbatch_records": 64,
        "gradient_accumulation_steps": 1, "gradient_clip_norm": 1.0,
        "compute_dtype": "float32", "deterministic_algorithms": True,
        "data_workers": 0, "shuffle": "seeded-prompt-id-hash",
        "predecessor_policy": "anchor-then-teacher-forced-target-candidate",
        "greedy_objective": "cross-entropy-over-target-candidate-index",
        "sampled_objective": "forward-kl-target-mass-renormalized-over-candidates",
        "missing_target_policy": "exclude-slot-and-report-count",
        "validation_metric": "mean-hard-tail-accepted-per-step",
    }
    if any(training.get(key) != value for key, value in deterministic.items()):
        raise ValueError("training execution contract is not the frozen deterministic v1 plan")
    expected = training["rank"] * (req["target_shape"][0] + req["target_shape"][1])
    if training["trainable_parameter_count"] != expected:
        raise ValueError("LoRA trainable parameter count is inconsistent")
    export = config["export"]
    if export["allowed_changed_tensors"] != [TARGET_TENSOR]:
        raise ValueError("export allowlist must contain only the hidden projection")
    if export["merge_scale"] != training["alpha"] / training["rank"]:
        raise ValueError("export merge scale must equal alpha/rank")


def inspect_checkpoint(checkpoint: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Verify compatibility from actual local config and safetensors metadata."""
    config_path, model_path = checkpoint / "config.json", checkpoint / "model.safetensors"
    if not config_path.is_file() or not model_path.is_file():
        raise FileNotFoundError("checkpoint requires config.json and model.safetensors")
    model_config = load_json(config_path)
    requirements = config["model_requirements"]
    failures = []
    if model_config.get("architectures") != [requirements["architecture"]]:
        failures.append("architecture")
    if model_config.get("hidden_size") != requirements["hidden_size"]:
        failures.append("hidden_size")
    draft_config = model_config.get("dflash_config") or {}
    for key in ("selector_rank", "selector_top_k", "block_size", "target_layer_ids"):
        if draft_config.get(key) != requirements[key]:
            failures.append(f"dflash_config.{key}")
    ignore = (model_config.get("quantization_config") or {}).get("ignore") or []
    if requirements["must_be_quantization_ignored"] and not any(
        "hidden_projection" in item for item in ignore
    ):
        failures.append("quantization_ignore")
    with safe_open(model_path, framework="pt", device="cpu") as tensors:
        if TARGET_TENSOR not in tensors.keys():
            failures.append("target_tensor_missing")
            shape, dtype = None, None
        else:
            view = tensors.get_slice(TARGET_TENSOR)
            shape, dtype = list(view.get_shape()), view.get_dtype()
            if shape != requirements["target_shape"]:
                failures.append("target_shape")
            if dtype != requirements["target_dtype"]:
                failures.append("target_dtype")
    if failures:
        raise ValueError("checkpoint is not compatible: " + ", ".join(failures))
    return {
        "checkpoint_name": checkpoint.name,
        "architecture": requirements["architecture"],
        "target_tensor": TARGET_TENSOR,
        "target_shape": shape,
        "target_dtype": dtype,
        "config_sha256": sha256_file(config_path),
        "model_sha256": sha256_file(model_path),
        "compatibility_verified": True,
    }


def validate_trace_schema(schema: dict[str, Any], config: dict[str, Any]) -> None:
    if schema.get("schema") != 1 or schema.get("trace_schema") != "aeon-dflash-selector-trace-v1":
        raise ValueError("unsupported trace schema")
    if schema.get("prompt_text_forbidden") is not True:
        raise ValueError("trace schema must forbid prompt text")
    arrays = schema.get("arrays") or {}
    required = {
        "prompt_id", "source_id", "split_id", "temperature", "step_index", "anchor_token_id",
        "hidden_bf16_bits", "candidate_ids", "unary_logits", "selector_scores",
        "proposal_logprobs", "target_candidate_logprobs", "selected_token_ids",
        "target_token_ids", "valid_slots", "accepted_count",
    }
    if set(arrays) != required:
        raise ValueError("trace array contract differs from the exact v1 schema")
    depth = config["capture"]["verify_depth"]
    top_k = config["capture"]["selector_top_k"]
    hidden = config["model_requirements"]["hidden_size"]
    if arrays["hidden_bf16_bits"]["shape"] != ["N", depth, hidden]:
        raise ValueError("trace hidden-state shape conflicts with capture config")
    if arrays["candidate_ids"]["shape"] != ["N", depth, top_k]:
        raise ValueError("trace candidate shape conflicts with capture config")


def _contains_prompt_text(value: Any, path: str = "") -> bool:
    if isinstance(value, dict):
        for key, child in value.items():
            lowered = key.lower()
            if lowered in {"prompt", "prompt_text", "messages", "content"}:
                return True
            if _contains_prompt_text(child, f"{path}.{key}"):
                return True
    elif isinstance(value, list):
        return any(_contains_prompt_text(child, path) for child in value)
    return False


def _require_sha256(value: Any, label: str) -> None:
    if not isinstance(value, str) or len(value) != SHA256_LENGTH:
        raise ValueError(f"{label} must be a lowercase SHA256")
    if any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{label} must be a lowercase SHA256")


def _safe_child(root: Path, relative: Any, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"{label} must be a non-empty relative path")
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe {label}")
    candidate = root / path
    if not candidate.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"unsafe {label}")
    return candidate


def validate_trace_manifest(
    manifest_path: Path,
    schema: dict[str, Any],
    checkpoint_info: dict[str, Any] | None = None,
    adaptation_config_sha256: str | None = None,
) -> list[dict[str, np.ndarray]]:
    manifest = load_json(manifest_path)
    if _contains_prompt_text(manifest):
        raise ValueError("trace manifest must not contain prompt text or messages")
    for key in schema["manifest_required"]:
        if key not in manifest:
            raise ValueError(f"trace manifest missing {key}")
    if manifest["trace_schema"] != schema["trace_schema"]:
        raise ValueError("trace manifest schema mismatch")
    if manifest["corpus_use_policy"] not in {"personal-evaluation-only", "production-eligible"}:
        raise ValueError("trace manifest has invalid corpus use policy")
    for key in (
        "corpus_manifest_sha256", "corpus_receipt_sha256", "capture_config_sha256",
        "capture_runner_config_sha256",
    ):
        _require_sha256(manifest[key], key)
    if adaptation_config_sha256 and manifest["capture_config_sha256"] != adaptation_config_sha256:
        raise ValueError("trace capture config does not match the inspected adaptation contract")
    for label in ("target_checkpoint", "draft_checkpoint"):
        record = manifest[label]
        if not isinstance(record, dict):
            raise ValueError(f"{label} must be a provenance object")
        _require_sha256(record.get("config_sha256"), f"{label}.config_sha256")
        _require_sha256(record.get("model_sha256"), f"{label}.model_sha256")
    if checkpoint_info is not None:
        draft = manifest["draft_checkpoint"]
        if draft["config_sha256"] != checkpoint_info["config_sha256"]:
            raise ValueError("trace draft config does not match the inspected checkpoint")
        if draft["model_sha256"] != checkpoint_info["model_sha256"]:
            raise ValueError("trace draft model does not match the inspected checkpoint")
    if not isinstance(manifest["sources"], list) or not manifest["sources"]:
        raise ValueError("trace manifest has no sources")
    source_indexes = {entry["index"] for entry in manifest["sources"]}
    source_ids = {entry["id"] for entry in manifest["sources"]}
    if len(source_indexes) != len(manifest["sources"]) or len(source_ids) != len(manifest["sources"]):
        raise ValueError("trace source indexes and ids must be unique")
    if source_indexes != set(range(len(source_indexes))):
        raise ValueError("trace source indexes must be contiguous")
    if manifest["splits"] != {"0": "train", "1": "validation", "2": "test"}:
        raise ValueError("trace split mapping must be frozen")
    bundles = []
    base = manifest_path.parent
    for shard in manifest["shards"]:
        shard_root = _safe_child(base, shard["path"], "trace shard path")
        actual: dict[str, np.ndarray] = {}
        if set(shard["arrays"]) != set(schema["arrays"]):
            raise ValueError("trace shard array set differs from schema")
        n = None
        for name, contract in schema["arrays"].items():
            entry = shard["arrays"][name]
            path = _safe_child(shard_root, entry["file"], f"trace array path for {name}")
            _require_sha256(entry.get("sha256"), f"trace array hash for {name}")
            if path.stat().st_size != entry["size"] or sha256_file(path) != entry["sha256"]:
                raise ValueError(f"trace shard hash/size mismatch for {name}")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if str(array.dtype) != contract["dtype"] or list(array.shape) != entry["shape"]:
                raise ValueError(f"trace array dtype/shape mismatch for {name}")
            expected = [array.shape[0] if dim == "N" else dim for dim in contract["shape"]]
            if list(array.shape) != expected:
                raise ValueError(f"trace array violates exact schema for {name}")
            n = array.shape[0] if n is None else n
            if array.shape[0] != n:
                raise ValueError("trace arrays do not share record axis")
            actual[name] = array
        if not set(np.unique(actual["source_id"])).issubset(source_indexes):
            raise ValueError("trace contains undeclared source id")
        if not set(np.unique(actual["split_id"])).issubset(SPLITS):
            raise ValueError("trace contains invalid split id")
        bundles.append(actual)
    if not bundles:
        raise ValueError("trace manifest has no shards")
    return bundles


def consecutive_count(mask: np.ndarray) -> np.ndarray:
    """Count consecutive true slots from slot zero for every record."""
    return np.cumprod(mask.astype(np.uint8), axis=1).sum(axis=1)


def _per_prompt(prompt_ids: np.ndarray, values: np.ndarray) -> dict[int, float]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for prompt_id, value in zip(prompt_ids.tolist(), values.tolist(), strict=True):
        grouped[int(prompt_id)].append(float(value))
    return {prompt_id: float(np.mean(items)) for prompt_id, items in grouped.items()}


def _hard_tail(baseline: dict[int, float], quantile: float) -> list[int]:
    count = max(1, math.ceil(len(baseline) * quantile))
    return [prompt_id for prompt_id, _ in sorted(baseline.items(), key=lambda item: (item[1], item[0]))[:count]]


def oracle_metrics(arrays: dict[str, np.ndarray], gates: dict[str, Any]) -> dict[str, Any]:
    valid = arrays["valid_slots"].astype(bool)
    selected = (arrays["selected_token_ids"] == arrays["target_token_ids"]) & valid
    member = (arrays["candidate_ids"] == arrays["target_token_ids"][..., None]).any(axis=-1) & valid
    baseline_greedy = consecutive_count(selected)
    oracle_greedy = consecutive_count(member)
    if "accepted_count" in arrays:
        observed = arrays["accepted_count"].astype(np.int64)
        if (observed < 0).any() or (observed > valid.shape[1]).any():
            raise ValueError("trace accepted_count is outside capture depth")
        greedy_rows = arrays["temperature"] == 0.0
        if not np.array_equal(observed[greedy_rows], baseline_greedy[greedy_rows]):
            raise ValueError("greedy accepted_count conflicts with realized path")
        baseline_greedy = observed

    target_logs = arrays["target_candidate_logprobs"].astype(np.float64)
    proposal_logs = arrays["proposal_logprobs"].astype(np.float64)
    if np.isnan(target_logs).any() or np.isposinf(target_logs).any():
        raise ValueError("target candidate log probabilities contain NaN or positive infinity")
    if np.isnan(proposal_logs).any() or np.isposinf(proposal_logs).any():
        raise ValueError("proposal log probabilities contain NaN or positive infinity")
    target_p = np.exp(target_logs)
    proposal_p = np.exp(proposal_logs)
    target_p = np.where(valid[..., None], target_p, 0.0)
    proposal_p = np.where(valid[..., None], proposal_p, 0.0)
    acceptance = np.minimum(target_p, proposal_p).sum(axis=-1).clip(0.0, 1.0)
    candidate_mass = target_p.sum(axis=-1).clip(0.0, 1.0)
    baseline_sampled = np.cumprod(acceptance, axis=1).sum(axis=1)
    oracle_sampled = np.cumprod(candidate_mass, axis=1).sum(axis=1)

    prompt_ids, temperature = arrays["prompt_id"], arrays["temperature"]
    greedy_mask, sampled_mask = temperature == 0.0, temperature > 0.0
    result: dict[str, Any] = {"stop": False, "stop_reasons": []}
    for label, row_mask, baseline_values, oracle_values in (
        ("greedy", greedy_mask, baseline_greedy, oracle_greedy),
        ("sampled", sampled_mask, baseline_sampled, oracle_sampled),
    ):
        if not row_mask.any():
            result[label] = {"prompt_count": 0}
            result["stop_reasons"].append(f"{label}-records-missing")
            continue
        baseline_by_prompt = _per_prompt(prompt_ids[row_mask], baseline_values[row_mask])
        oracle_by_prompt = _per_prompt(prompt_ids[row_mask], oracle_values[row_mask])
        tail = _hard_tail(baseline_by_prompt, gates["greedy_hard_tail_quantile"])
        baseline_tail = float(np.mean([baseline_by_prompt[prompt_id] for prompt_id in tail]))
        oracle_tail = float(np.mean([oracle_by_prompt[prompt_id] for prompt_id in tail]))
        result[label] = {
            "prompt_count": len(baseline_by_prompt),
            "hard_tail_prompt_ids": tail,
            "baseline_hard_tail_accepted_per_step": round(baseline_tail, 6),
            "oracle_hard_tail_accepted_per_step": round(oracle_tail, 6),
            "oracle_relative_gain": round(
                (oracle_tail - baseline_tail) / baseline_tail, 6
            ) if baseline_tail else None,
        }
    greedy = result.get("greedy", {})
    if greedy.get("prompt_count", 0):
        required = max(
            gates["greedy_hard_tail_min_accepted_per_step"],
            greedy["baseline_hard_tail_accepted_per_step"]
            * (1 + gates["greedy_hard_tail_min_relative_oracle_gain"]),
        )
        greedy["required_oracle_accepted_per_step"] = round(required, 6)
        if greedy["oracle_hard_tail_accepted_per_step"] < required:
            result["stop_reasons"].append("greedy-oracle-headroom-insufficient")
    sampled = result.get("sampled", {})
    if sampled.get("prompt_count", 0):
        required = gates["sampled_hard_tail_min_expected_accepted_per_step"]
        sampled["required_oracle_accepted_per_step"] = required
        if sampled["oracle_hard_tail_accepted_per_step"] < required:
            result["stop_reasons"].append("sampled-oracle-headroom-insufficient")
    minimum = gates["minimum_prompt_count_per_temperature"]
    for label in ("greedy", "sampled"):
        if result.get(label, {}).get("prompt_count", 0) < minimum:
            result["stop_reasons"].append(f"{label}-prompt-count-below-{minimum}")
    result["stop_reasons"] = sorted(set(result["stop_reasons"]))
    result["stop"] = bool(result["stop_reasons"])
    return result


def combine_oracle_bundles(bundles: list[dict[str, np.ndarray]], gates: dict[str, Any]) -> dict[str, Any]:
    names = bundles[0].keys()
    combined = {name: np.concatenate([bundle[name] for bundle in bundles], axis=0) for name in names}
    return oracle_metrics(combined, gates)


def merge_lora(base, lora_a, lora_b, alpha: float, rank: int):
    import torch
    if tuple(lora_a.shape) != (rank, base.shape[1]) or tuple(lora_b.shape) != (base.shape[0], rank):
        raise ValueError("LoRA tensor shape mismatch")
    merged = base.float() + (lora_b.float() @ lora_a.float()) * (alpha / rank)
    return merged.to(base.dtype)


def inspect_adapter(
    adapter_path: Path,
    checkpoint_info: dict[str, Any],
    config: dict[str, Any],
    adaptation_config_sha256: str | None = None,
) -> dict[str, Any]:
    with safe_open(adapter_path, framework="pt", device="cpu") as adapter:
        metadata = adapter.metadata() or {}
        if set(adapter.keys()) != {"lora_A", "lora_B"}:
            raise ValueError("adapter must contain exactly lora_A and lora_B")
        a, b = adapter.get_slice("lora_A"), adapter.get_slice("lora_B")
        expected = config["export"]["adapter_tensors"]
        if list(a.get_shape()) != expected["lora_A"]["shape"] or a.get_dtype() != expected["lora_A"]["dtype"]:
            raise ValueError("lora_A contract mismatch")
        if list(b.get_shape()) != expected["lora_B"]["shape"] or b.get_dtype() != expected["lora_B"]["dtype"]:
            raise ValueError("lora_B contract mismatch")
    required_metadata = {
        "target_tensor": TARGET_TENSOR,
        "rank": str(config["training"]["rank"]),
        "alpha": str(config["training"]["alpha"]),
        "base_model_sha256": checkpoint_info["model_sha256"],
        "base_config_sha256": checkpoint_info["config_sha256"],
    }
    for key, value in required_metadata.items():
        if metadata.get(key) != value:
            raise ValueError(f"adapter metadata mismatch for {key}")
    for key in ("adaptation_config_sha256", "trace_manifest_sha256", "seed"):
        if not metadata.get(key):
            raise ValueError(f"adapter metadata missing {key}")
    _require_sha256(metadata["adaptation_config_sha256"], "adapter adaptation_config_sha256")
    _require_sha256(metadata["trace_manifest_sha256"], "adapter trace_manifest_sha256")
    if adaptation_config_sha256 and metadata["adaptation_config_sha256"] != adaptation_config_sha256:
        raise ValueError("adapter adaptation config hash does not match the inspected contract")
    if int(metadata["seed"]) not in config["training"]["seeds"]:
        raise ValueError("adapter seed is outside the frozen three-seed experiment")
    return {"adapter_sha256": sha256_file(adapter_path), "metadata": metadata}


def export_checkpoint(base: Path, destination: Path, adapter_path: Path, config: dict[str, Any],
                      checkpoint_info: dict[str, Any], apply: bool,
                      adaptation_config_sha256: str | None = None) -> dict[str, Any]:
    adapter_info = inspect_adapter(
        adapter_path, checkpoint_info, config, adaptation_config_sha256
    )
    plan = {
        "apply": apply, "base_checkpoint": base.name, "destination_name": destination.name,
        "allowed_changed_tensors": [TARGET_TENSOR], "base_model_sha256": checkpoint_info["model_sha256"],
        "adapter_sha256": adapter_info["adapter_sha256"], "base_checkpoint_immutable": True,
    }
    if not apply:
        return plan
    if destination.exists():
        raise FileExistsError(f"refusing to replace export destination: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    import torch
    from safetensors.torch import save_file
    temporary = Path(tempfile.mkdtemp(prefix=destination.name + ".", dir=destination.parent))
    try:
        with safe_open(base / "model.safetensors", framework="pt", device="cpu") as source:
            source_metadata = source.metadata() or {"format": "pt"}
            tensors = {name: source.get_tensor(name) for name in source.keys()}
        with safe_open(adapter_path, framework="pt", device="cpu") as adapter:
            tensors[TARGET_TENSOR] = merge_lora(
                tensors[TARGET_TENSOR], adapter.get_tensor("lora_A"), adapter.get_tensor("lora_B"),
                config["training"]["alpha"], config["training"]["rank"],
            )
        save_file(tensors, temporary / "model.safetensors", metadata=source_metadata)
        for path in base.iterdir():
            if path.is_file() and path.name != "model.safetensors":
                shutil.copy2(path, temporary / path.name)
        changed = []
        with safe_open(base / "model.safetensors", framework="pt", device="cpu") as before, safe_open(
            temporary / "model.safetensors", framework="pt", device="cpu"
        ) as after:
            if set(before.keys()) != set(after.keys()):
                raise RuntimeError("export changed checkpoint tensor set")
            for name in before.keys():
                if not torch.equal(before.get_tensor(name), after.get_tensor(name)):
                    changed.append(name)
        if changed != [TARGET_TENSOR]:
            raise RuntimeError(f"export changed tensors outside allowlist: {changed}")
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    plan.update({
        "export_model_sha256": sha256_file(destination / "model.safetensors"),
        "export_config_sha256": sha256_file(destination / "config.json"),
        "changed_tensors": [TARGET_TENSOR],
    })
    return plan


def atomic_receipt(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite receipt: {path}")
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


def training_plan(config: dict[str, Any], oracle: dict[str, Any] | None) -> dict[str, Any]:
    blocked = oracle is None or oracle["stop"]
    reason = "capture-and-oracle-required" if oracle is None else (
        "oracle-stop-gate" if oracle["stop"] else None
    )
    return {
        "eligible": not blocked,
        "blocked_reason": reason,
        "runs": [
            {
                "seed": seed,
                "adapter_name": f"hidden-projection-r16-seed-{seed}.safetensors",
                "rank": config["training"]["rank"],
                "epochs_max": config["training"]["epochs_max"],
            }
            for seed in config["training"]["seeds"]
        ],
        "selection_policy": config["training"]["selection_policy"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--trace-schema", type=Path, default=DEFAULT_TRACE_SCHEMA)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--trace-manifest", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--apply-export", action="store_true")
    parser.add_argument("--receipt", type=Path, help="optional explicit mode-0600 receipt")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config, schema = load_json(args.config), load_json(args.trace_schema)
    validate_config(config)
    validate_trace_schema(schema, config)
    checkpoint = inspect_checkpoint(args.checkpoint, config)
    corpus_manifest = load_json(HERE / "selector_sources.json")
    restricted = [source["id"] for source in corpus_manifest["sources"] if not source["production_eligible"]]
    adaptation_config_sha256 = sha256_file(args.config)
    receipt: dict[str, Any] = {
        "schema": 1, "mode": "dry-run-plan", "gpu_used": False, "network_used": False,
        "service_action": False, "adaptation_config_sha256": adaptation_config_sha256,
        "trace_schema_sha256": sha256_file(args.trace_schema), "checkpoint": checkpoint,
        "training_contract": config["training"], "capture_contract": config["capture"],
        "export_contract": config["export"], "corpus_use_policy": (
            "personal-evaluation-only" if restricted else "production-eligible"
        ), "production_eligible": not restricted, "restricted_sources": restricted,
    }
    if args.trace_manifest:
        bundles = validate_trace_manifest(
            args.trace_manifest, schema, checkpoint, adaptation_config_sha256
        )
        receipt["trace_manifest_sha256"] = sha256_file(args.trace_manifest)
        receipt["oracle"] = combine_oracle_bundles(bundles, config["oracle_gates"])
    receipt["training_plan"] = training_plan(config, receipt.get("oracle"))
    if args.adapter or args.export or args.apply_export:
        if not args.adapter or not args.export:
            raise SystemExit("--adapter and --export are both required for export planning")
        receipt["export"] = export_checkpoint(
            args.checkpoint, args.export, args.adapter, config, checkpoint, args.apply_export,
            adaptation_config_sha256,
        )
        receipt["mode"] = "export" if args.apply_export else "dry-run-export-plan"
    if args.receipt:
        atomic_receipt(args.receipt, receipt)
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
