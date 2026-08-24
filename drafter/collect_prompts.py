#!/usr/bin/env python3
"""Build a pinned, deduplicated prompt corpus for AEON DFlash adaptation.

The default is a network-free dry run. ``--manifest-only`` validates provenance;
``--apply`` is the only mode that downloads pinned files and writes generated data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "selector_sources.json"
DEFAULT_EXCLUSIONS = HERE / "fixture_exclusions.json"
DEFAULT_OUTPUT = HERE / "data" / "prompts.jsonl"
DEFAULT_RECEIPT = HERE / "data" / "selector-collection-receipt.json"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
ROLES = {"system", "user", "assistant", "tool"}


def normalize_text(value: str) -> str:
    """Normalize representation without rewriting prose or code semantics."""
    value = unicodedata.normalize("NFKC", value).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in value.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    output: list[str] = []
    blank = False
    for line in lines:
        if not line:
            if not blank:
                output.append("")
            blank = True
        else:
            output.append(line)
            blank = False
    return "\n".join(output)


def normalize_messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    normalized = []
    for message in messages:
        role = str(message.get("role", "")).strip().lower()
        content = message.get("content")
        if role not in ROLES or not isinstance(content, str):
            raise ValueError("messages require a supported role and string content")
        content = normalize_text(content)
        if not content:
            raise ValueError("message content is empty after normalization")
        normalized.append({"role": role, "content": content})
    if not normalized or normalized[0]["role"] not in {"system", "user"}:
        raise ValueError("a conversation must begin with system or user")
    return normalized


def canonical_bytes(messages: list[dict[str, str]]) -> bytes:
    return json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def content_hash(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(canonical_bytes(messages)).hexdigest()


def candidate_exclusion_hashes(messages: list[dict[str, str]]) -> set[str]:
    """Hash the whole conversation and each user turn to prevent wrapped-fixture leaks."""
    hashes = {content_hash(messages)}
    hashes.update(content_hash([message]) for message in messages if message["role"] == "user")
    return hashes


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def validate_manifest(manifest: dict[str, Any]) -> None:
    if manifest.get("schema") != 1 or manifest.get("normalization") != "nfkc-lines-v1":
        raise ValueError("unsupported source manifest schema or normalization")
    if manifest.get("split") != {"train": 60, "validation": 20, "test": 20}:
        raise ValueError("split must be the frozen 60/20/20 policy")
    if not isinstance(manifest.get("selection_seed"), str) or not manifest["selection_seed"]:
        raise ValueError("selection_seed must be a non-empty string")
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("source manifest must contain sources")
    seen_ids: set[str] = set()
    for source in sources:
        source_id = source.get("id")
        if not isinstance(source_id, str) or not source_id or source_id in seen_ids:
            raise ValueError("source ids must be unique non-empty strings")
        seen_ids.add(source_id)
        if not isinstance(source.get("repo_id"), str) or "/" not in source["repo_id"]:
            raise ValueError(f"source {source_id} has an invalid repo_id")
        if not isinstance(source.get("homepage"), str) or not source["homepage"].startswith("https://"):
            raise ValueError(f"source {source_id} has an invalid homepage")
        if not REVISION_RE.fullmatch(str(source.get("revision", ""))):
            raise ValueError(f"source {source_id} must pin a 40-character revision")
        license_value = source.get("license")
        if not (
            license_value is None
            or isinstance(license_value, str)
            or (
                isinstance(license_value, list)
                and license_value
                and all(isinstance(item, str) and item for item in license_value)
            )
        ):
            raise ValueError(f"source {source_id} license must preserve the card string/list/null")
        if source.get("license_evidence") not in {"dataset-card", "dataset-card-missing"}:
            raise ValueError(f"source {source_id} must state license evidence")
        restricted = source.get("license_evidence") == "dataset-card-missing" or (
            isinstance(license_value, str) and "-nc-" in license_value.lower()
        )
        expected_policy = "personal-evaluation-only" if restricted else "production-eligible"
        if source.get("use_policy") != expected_policy:
            raise ValueError(f"source {source_id} use_policy conflicts with license metadata")
        if source.get("production_eligible") is not (not restricted):
            raise ValueError(f"source {source_id} production eligibility conflicts with license metadata")
        if not isinstance(source.get("policy_reason"), str) or not source["policy_reason"]:
            raise ValueError(f"source {source_id} must explain its use policy")
        if source.get("adapter") not in {
            "ultrachat", "magicoder", "da_instruction", "reasoning", "skolegpt", "gsm8k"
        }:
            raise ValueError(f"source {source_id} has an unsupported adapter")
        if not isinstance(source.get("limit"), int) or not 0 < source["limit"] <= 5000:
            raise ValueError(f"source {source_id} limit must be between 1 and 5000")
        files = source.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError(f"source {source_id} must pin files")
        seen_files: set[str] = set()
        for entry in files:
            name = entry.get("path")
            if not isinstance(name, str) or name.startswith("/") or ".." in Path(name).parts:
                raise ValueError(f"source {source_id} has an unsafe file path")
            if name in seen_files:
                raise ValueError(f"source {source_id} repeats file {name}")
            seen_files.add(name)
            if not isinstance(entry.get("size"), int) or entry["size"] <= 0:
                raise ValueError(f"source {source_id} file {name} has invalid size")
            if not SHA256_RE.fullmatch(str(entry.get("sha256", ""))):
                raise ValueError(f"source {source_id} file {name} has invalid sha256")


def load_exclusion_hashes(exclusions: dict[str, Any]) -> set[str]:
    if exclusions.get("schema") != 1 or exclusions.get("normalization") != "nfkc-lines-v1":
        raise ValueError("unsupported fixture exclusion schema or normalization")
    entries = exclusions.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("fixture exclusions must contain entries")
    hashes: set[str] = set()
    for entry in entries:
        digest = entry.get("sha256")
        if not SHA256_RE.fullmatch(str(digest or "")):
            raise ValueError("fixture exclusion has invalid sha256")
        if entry.get("category") not in {"speed", "pi", "quality", "context"}:
            raise ValueError("fixture exclusion has invalid category")
        hashes.add(digest)
    return hashes


def provenance_summary(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    return [{
        "id": source["id"], "repo_id": source["repo_id"], "revision": source["revision"],
        "license": source["license"], "license_evidence": source["license_evidence"],
        "use_policy": source["use_policy"], "production_eligible": source["production_eligible"],
        "policy_reason": source["policy_reason"],
        "file_count": len(source["files"]),
        "download_bytes": sum(entry["size"] for entry in source["files"]),
        "limit": source["limit"],
    } for source in manifest["sources"]]


def resolve_sources(manifest: dict[str, Any], production_eligible_only: bool
                    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Filter restricted sources before any download planning or collection."""
    if not production_eligible_only:
        return manifest, []
    eligible = [source for source in manifest["sources"] if source["production_eligible"]]
    excluded = [source for source in manifest["sources"] if not source["production_eligible"]]
    if not eligible:
        raise ValueError("manifest has no production-eligible sources")
    return {**manifest, "sources": eligible}, [{
        "id": source["id"], "use_policy": source["use_policy"],
        "policy_reason": source["policy_reason"],
    } for source in excluded]


def base_receipt(mode: str, manifest_path: Path, manifest: dict[str, Any],
                 exclusions_path: Path, exclusions: dict[str, Any]) -> dict[str, Any]:
    sources = provenance_summary(manifest)
    restricted = [source for source in sources if not source["production_eligible"]]
    return {
        "schema": 1, "mode": mode, "network_access_allowed": False, "data_written": False,
        "manifest_sha256": file_sha256(manifest_path),
        "exclusions_sha256": file_sha256(exclusions_path),
        "exclusion_count": len(exclusions["entries"]),
        "normalization": manifest["normalization"], "split": manifest["split"],
        "selection_seed": manifest["selection_seed"], "source_count": len(sources),
        "planned_download_bytes": sum(source["download_bytes"] for source in sources),
        "planned_prompt_limit": sum(source["limit"] for source in sources),
        "corpus_use_policy": "personal-evaluation-only" if restricted else "production-eligible",
        "production_eligible": not restricted,
        "restricted_sources": [{
            "id": source["id"], "use_policy": source["use_policy"],
            "policy_reason": source["policy_reason"],
        } for source in restricted],
        "sources": sources,
    }


def parquet_rows(paths: list[Path]) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as parquet
    for path in paths:
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=2048):
            yield from batch.to_pylist()


def jsonl_rows(paths: list[Path]) -> Iterator[dict[str, Any]]:
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                value = json.loads(line)
                if isinstance(value, dict):
                    yield value


def stable_digest(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def stable_percent(*parts: str) -> int:
    return int(stable_digest(*parts)[:8], 16) % 100


def adapt_rows(source: dict[str, Any], paths: list[Path]) -> Iterator[dict[str, Any]]:
    adapter = source["adapter"]
    rows = jsonl_rows(paths) if adapter == "magicoder" else parquet_rows(paths)
    for row in rows:
        try:
            metadata: dict[str, str] = {}
            if adapter == "ultrachat":
                messages = row["messages"]
                if len(messages) >= 3 and stable_percent(source["id"], str(messages[0]), "history") < 25:
                    messages = messages[:3]
                else:
                    messages = [messages[0]]
            elif adapter == "magicoder":
                messages = [{"role": "user", "content": row["problem"]}]
            elif adapter in {"da_instruction", "reasoning"}:
                conversation = row["conversations"]
                messages = [{"role": "user", "content": conversation[0]["content"]}]
                if adapter == "da_instruction":
                    answer = conversation[1]["content"] if len(conversation) > 1 else ""
                    if len(answer) < 150 and stable_percent(source["id"], row.get("task", ""), answer) >= 15:
                        continue
                    metadata["task"] = normalize_text(str(row.get("task", "")))
            elif adapter == "skolegpt":
                messages = []
                if row.get("system_prompt"):
                    messages.append({"role": "system", "content": row["system_prompt"]})
                messages.append({"role": "user", "content": row["question"]})
            elif adapter == "gsm8k":
                messages = [{"role": "user", "content": row["question"]}]
            else:
                raise AssertionError(adapter)
            normalized = normalize_messages(messages)
            user = next(message["content"] for message in normalized if message["role"] == "user")
            if len(user) < 20:
                continue
            yield {"messages": normalized, "metadata": metadata}
        except (IndexError, KeyError, TypeError, ValueError):
            continue


def select_source(source: dict[str, Any], paths: list[Path], exclusion_hashes: set[str],
                  seed: str) -> tuple[list[dict[str, Any]], Counter[str]]:
    counts: Counter[str] = Counter()
    unique: dict[str, dict[str, Any]] = {}
    for candidate in adapt_rows(source, paths):
        counts["adapted"] += 1
        digest = content_hash(candidate["messages"])
        if candidate_exclusion_hashes(candidate["messages"]) & exclusion_hashes:
            counts["fixture_excluded"] += 1
            continue
        if digest in unique:
            counts["within_source_duplicate"] += 1
            continue
        candidate["content_sha256"] = digest
        candidate["selection_key"] = stable_digest(seed, source["id"], digest, "select")
        unique[digest] = candidate
    ordered = sorted(unique.values(), key=lambda row: (row["selection_key"], row["content_sha256"]))
    selected: list[dict[str, Any]] = []
    task_counts: Counter[str] = Counter()
    for row in ordered:
        task = row["metadata"].get("task", "")
        if source["adapter"] == "da_instruction" and task_counts[task] >= 200:
            counts["task_cap_excluded"] += 1
            continue
        task_counts[task] += 1
        selected.append(row)
        if len(selected) == source["limit"]:
            break
    counts["selected_before_global_dedup"] = len(selected)
    return selected, counts


def assign_splits(rows: list[dict[str, Any]], seed: str) -> None:
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_source[row["src"]].append(row)
    for source_rows in by_source.values():
        source_rows.sort(key=lambda row: stable_digest(seed, row["content_sha256"], "split"))
        size = len(source_rows)
        train_end, validation_end = size * 60 // 100, size * 80 // 100
        for index, row in enumerate(source_rows):
            row["split"] = "train" if index < train_end else "validation" if index < validation_end else "test"


def collect(manifest: dict[str, Any], exclusion_hashes: set[str], cache: Path
            ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from huggingface_hub import snapshot_download
    all_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    source_counts: dict[str, dict[str, int]] = {}
    for source in manifest["sources"]:
        root = Path(snapshot_download(
            source["repo_id"], repo_type="dataset", revision=source["revision"],
            allow_patterns=[entry["path"] for entry in source["files"]],
            local_dir=cache / source["id"] / source["revision"],
        ))
        paths = []
        for entry in source["files"]:
            path = root / entry["path"]
            if path.stat().st_size != entry["size"] or file_sha256(path) != entry["sha256"]:
                raise RuntimeError(f"pinned file verification failed: {source['id']}/{entry['path']}")
            paths.append(path)
        selected, counts = select_source(source, paths, exclusion_hashes, manifest["selection_seed"])
        for row in selected:
            if row["content_sha256"] in seen:
                counts["cross_source_duplicate"] += 1
                continue
            seen.add(row["content_sha256"])
            think_rate = 70 if source["adapter"] in {"reasoning", "gsm8k"} else 40
            row.update({
                "src": source["id"], "dataset_revision": source["revision"],
                "think": stable_percent(manifest["selection_seed"], row["content_sha256"], "think") < think_rate,
            })
            all_rows.append(row)
        source_counts[source["id"]] = dict(counts)
    assign_splits(all_rows, manifest["selection_seed"])
    all_rows.sort(key=lambda row: (row["split"], row["src"], row["selection_key"]))
    for index, row in enumerate(all_rows):
        row["id"] = index
        row.pop("selection_key", None)
        row.pop("metadata", None)
    return all_rows, {"sources": source_counts,
                      "splits": dict(Counter(row["split"] for row in all_rows))}


def atomic_write(path: Path, lines: Iterable[str], overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for line in lines:
                handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--manifest-only", action="store_true", help="validate and report pinned metadata")
    mode.add_argument("--apply", action="store_true", help="download pinned files and write the corpus")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--exclusions", type=Path, default=DEFAULT_EXCLUSIONS)
    parser.add_argument("--cache", type=Path, default=HERE / "data" / "hf")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--overwrite", action="store_true", help="replace only output and receipt")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument(
        "--personal-evaluation-only",
        action="store_true",
        help="acknowledge that restricted-license sources make the corpus non-production",
    )
    policy.add_argument(
        "--production-eligible-only",
        action="store_true",
        help="exclude all restricted sources before planning or downloading",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_manifest, exclusions = load_json(args.manifest), load_json(args.exclusions)
    validate_manifest(source_manifest)
    manifest, filtered_sources = resolve_sources(source_manifest, args.production_eligible_only)
    exclusion_hashes = load_exclusion_hashes(exclusions)
    mode = "apply" if args.apply else "manifest-only" if args.manifest_only else "dry-run"
    receipt = base_receipt(mode, args.manifest, manifest, args.exclusions, exclusions)
    if args.production_eligible_only:
        receipt.update({
            "source_mode": "production-eligible-only",
            "resolved_manifest_sha256": json_sha256(manifest),
            "filtered_sources": filtered_sources,
        })
    if not args.apply:
        print(json.dumps(receipt, sort_keys=True))
        return 0
    if not receipt["production_eligible"] and not args.personal_evaluation_only:
        raise SystemExit(
            "manifest contains personal-evaluation-only sources; pass "
            "--personal-evaluation-only or resolve/remove their provenance"
        )
    for path in (args.output, args.receipt):
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"refusing to overwrite existing file: {path}")
    rows, counts = collect(manifest, exclusion_hashes, args.cache)
    atomic_write(args.output,
                 (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                 args.overwrite)
    receipt.update({"network_access_allowed": True, "data_written": True,
                    "output_sha256": file_sha256(args.output), "output_count": len(rows),
                    "collection": counts})
    try:
        atomic_write(args.receipt, [json.dumps(receipt, indent=2, sort_keys=True) + "\n"],
                     args.overwrite)
    except Exception:
        if not args.overwrite:
            args.output.unlink(missing_ok=True)
        raise
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
