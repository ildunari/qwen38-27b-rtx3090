#!/usr/bin/env python3
"""Build and verify a guarded overlay that binds HTTP after engine readiness."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


API_SERVER = Path("entrypoints/openai/api_server.py")
APPROVED_SOURCE_SHA256 = "cd4b83e85dc9d5aae808348d336e59b3064bee697012750d23c786de082a1c53"
RUNTIME_MARKERS = [
    "QWEN_COLD_START_BIND mode=late engine_ready=true workers=1",
    "QWEN_COLD_START_BIND mode=late socket_bound=true workers=1",
]
EARLY_BIND = """    listen_address, sock = setup_server(args, reuse_port=False)\n    await run_server_worker(listen_address, sock, args, **uvicorn_kwargs)\n"""
LATE_BIND = """    sock = None
    async with build_async_engine_client(args) as engine_client:
        logger.info(
            "QWEN_COLD_START_BIND mode=late engine_ready=true workers=1"
        )
        listen_address, sock = setup_server(args, reuse_port=False)
        logger.info(
            "QWEN_COLD_START_BIND mode=late socket_bound=true workers=1"
        )
        shutdown_task = await build_and_serve(
            engine_client, listen_address, sock, args, **uvicorn_kwargs
        )
    try:
        await shutdown_task
    finally:
        if sock is not None:
            sock.close()
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def shadow_file(source_root: Path, overlay_root: Path, relative: Path) -> Path:
    source_directory = source_root
    destination_directory = overlay_root / "vllm"
    destination_directory.mkdir(parents=True, mode=0o700)
    for component in relative.parts[:-1]:
        for entry in source_directory.iterdir():
            if entry.name != component:
                os.symlink(entry, destination_directory / entry.name)
        source_directory /= component
        destination_directory /= component
        destination_directory.mkdir(mode=0o700)
    for entry in source_directory.iterdir():
        if entry.name != relative.name:
            os.symlink(entry, destination_directory / entry.name)
    return destination_directory / relative.name


def build_overlay(
    vllm_root: Path,
    destination: Path,
    *,
    expected_source_sha256: str | None = None,
    production: bool = False,
) -> dict[str, object]:
    vllm_root = vllm_root.resolve()
    destination = destination.resolve()
    source = vllm_root / API_SERVER
    if not source.is_file():
        raise ValueError(f"vLLM API server source is absent: {source}")
    source_digest = sha256(source)
    if production and not expected_source_sha256:
        raise ValueError("production overlay requires an expected source SHA-256")
    if production and expected_source_sha256 != APPROVED_SOURCE_SHA256:
        raise ValueError("production source SHA-256 is not the source-controlled approval")
    if expected_source_sha256 and source_digest != expected_source_sha256:
        raise ValueError(
            "installed vLLM source SHA-256 does not match the approved source"
        )
    if destination.exists() and any(destination.iterdir()):
        raise ValueError(f"destination must be absent or empty: {destination}")
    body = source.read_text(encoding="utf-8")
    if body.count(EARLY_BIND) != 1:
        raise ValueError("direct early-bind seam is absent or ambiguous")
    if "QWEN_COLD_START_BIND" in body:
        raise ValueError("installed source already contains late-bind attestation")

    destination.mkdir(parents=True, mode=0o700, exist_ok=True)
    shadow = shadow_file(vllm_root, destination, API_SERVER)
    shadow.write_text(body.replace(EARLY_BIND, LATE_BIND), encoding="utf-8")
    os.chmod(shadow, 0o600)
    manifest: dict[str, object] = {
        "schema": 1,
        "experimental": not production,
        "production_eligible": production,
        "mode": "direct-late-bind",
        "source": str(source),
        "source_sha256": source_digest,
        "expected_source_sha256": expected_source_sha256,
        "source_hash_match": expected_source_sha256 is None
        or source_digest == expected_source_sha256,
        "instrumented": str(shadow.relative_to(destination)),
        "instrumented_sha256": sha256(shadow),
        "pythonpath": str(destination),
        "runtime_markers": RUNTIME_MARKERS,
        "rollback": "unset VLLM_DIRECT_LATE_BIND and restart with the unmodified installed package",
    }
    atomic_json(destination / "late-bind-overlay-manifest.json", manifest)
    return manifest


def verify_overlay(
    vllm_root: Path,
    destination: Path,
    *,
    expected_source_sha256: str,
    require_production: bool = False,
) -> dict[str, object]:
    vllm_root = vllm_root.resolve()
    destination = destination.resolve()
    manifest_path = destination / "late-bind-overlay-manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"overlay manifest is unavailable or invalid: {error}") from error
    if manifest.get("schema") != 1 or manifest.get("mode") != "direct-late-bind":
        raise ValueError("overlay manifest identity is invalid")
    if require_production and expected_source_sha256 != APPROVED_SOURCE_SHA256:
        raise ValueError("production source SHA-256 is not the source-controlled approval")
    source = vllm_root / API_SERVER
    instrumented = destination / "vllm" / API_SERVER
    if manifest.get("source") != str(source):
        raise ValueError("overlay manifest source path does not match")
    if manifest.get("pythonpath") != str(destination):
        raise ValueError("overlay manifest Python path does not match")
    if manifest.get("instrumented") != str(Path("vllm") / API_SERVER):
        raise ValueError("overlay manifest instrumented path does not match")
    if not source.is_file() or not instrumented.is_file() or instrumented.is_symlink():
        raise ValueError("overlay source or instrumented file is invalid")
    actual_source = sha256(source)
    actual_instrumented = sha256(instrumented)
    if actual_source != expected_source_sha256:
        raise ValueError("installed vLLM source drifted from the approved SHA-256")
    if manifest.get("source_sha256") != actual_source:
        raise ValueError("overlay manifest source provenance does not match")
    if manifest.get("expected_source_sha256") != expected_source_sha256:
        raise ValueError("overlay manifest approved source provenance does not match")
    if manifest.get("instrumented_sha256") != actual_instrumented:
        raise ValueError("instrumented overlay SHA-256 does not match its manifest")
    if manifest.get("source_hash_match") is not True:
        raise ValueError("overlay manifest does not attest source-hash parity")
    if require_production and manifest.get("production_eligible") is not True:
        raise ValueError("overlay manifest is not production eligible")
    if require_production and manifest.get("experimental") is not False:
        raise ValueError("production overlay manifest remains experimental")
    body = instrumented.read_text(encoding="utf-8")
    if manifest.get("runtime_markers") != RUNTIME_MARKERS:
        raise ValueError("overlay runtime marker provenance does not match")
    for marker in RUNTIME_MARKERS:
        if marker not in body:
            raise ValueError("instrumented overlay is missing a runtime marker")
    if body.count("QWEN_COLD_START_BIND") != 2 or EARLY_BIND in body:
        raise ValueError("instrumented overlay no longer has the approved late-bind shape")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--expected-source-sha256")
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--verify", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.verify:
        if not args.expected_source_sha256:
            raise ValueError("verification requires --expected-source-sha256")
        result = verify_overlay(
            args.vllm_root,
            args.destination,
            expected_source_sha256=args.expected_source_sha256,
            require_production=args.production,
        )
    else:
        result = build_overlay(
            args.vllm_root,
            args.destination,
            expected_source_sha256=args.expected_source_sha256,
            production=args.production,
        )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
