#!/usr/bin/env python3
"""Build a candidate-only overlay that binds direct HTTP after engine readiness."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


API_SERVER = Path("entrypoints/openai/api_server.py")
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


def build_overlay(vllm_root: Path, destination: Path) -> dict[str, object]:
    vllm_root = vllm_root.resolve()
    destination = destination.resolve()
    source = vllm_root / API_SERVER
    if not source.is_file():
        raise ValueError(f"vLLM API server source is absent: {source}")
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
        "experimental": True,
        "production_eligible": False,
        "mode": "direct-late-bind",
        "source": str(source),
        "source_sha256": sha256(source),
        "instrumented": str(shadow.relative_to(destination)),
        "instrumented_sha256": sha256(shadow),
        "pythonpath": str(destination),
        "runtime_markers": [
            "QWEN_COLD_START_BIND mode=late engine_ready=true workers=1",
            "QWEN_COLD_START_BIND mode=late socket_bound=true workers=1",
        ],
        "rollback": "stop the candidate and discard this receipt-owned overlay",
    }
    atomic_json(destination / "late-bind-overlay-manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(json.dumps(build_overlay(args.vllm_root, args.destination), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
