#!/usr/bin/env python3
"""Layer Qwen thinking-budget compatibility onto a verified vLLM overlay."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


PROTOCOL_SHADOW = Path("entrypoints/openai/chat_completion/protocol.py")
V2_RUNNER_SHADOWS = (
    Path("v1/engine/input_processor.py"),
    Path("v1/worker/gpu/model_runner.py"),
    Path("v1/worker/gpu/sample/sampler.py"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_runtime_permissions(overlay_root: Path) -> None:
    """Make non-secret overlay code readable by the unprivileged backend."""
    for root, directories, files in os.walk(overlay_root, followlinks=False):
        root_path = Path(root)
        os.chmod(root_path, 0o755)
        for directory in directories:
            path = root_path / directory
            if not path.is_symlink():
                os.chmod(path, 0o755)
        for filename in files:
            path = root_path / filename
            if not path.is_symlink():
                os.chmod(path, 0o644)


def materialize_shadow(
    source_root: Path, overlay_root: Path, relative_path: Path
) -> Path:
    source_directory = source_root
    destination_directory = overlay_root / "vllm"
    for component in relative_path.parts[:-1]:
        source_directory /= component
        destination_directory /= component
        if destination_directory.is_symlink():
            destination_directory.unlink()
            destination_directory.mkdir(mode=0o755)
            for entry in source_directory.iterdir():
                os.symlink(entry, destination_directory / entry.name)
        elif not destination_directory.is_dir():
            raise ValueError(f"overlay parent is not a directory: {destination_directory}")
        os.chmod(destination_directory, 0o755)

    source = source_root / relative_path
    destination = overlay_root / "vllm" / relative_path
    if destination.is_symlink():
        destination.unlink()
    elif destination.exists():
        raise ValueError(f"overlay shadow already exists: {destination}")
    shutil.copy2(source, destination)
    os.chmod(destination, 0o644)
    return destination


def build(
    source_root: Path,
    base_overlay: Path,
    destination: Path,
    patch: Path,
    runner_patch: Path | None,
) -> dict:
    source_root = source_root.resolve()
    base_overlay = base_overlay.resolve()
    destination = destination.resolve()
    patch = patch.resolve()
    runner_patch = runner_patch.resolve() if runner_patch is not None else None
    if destination.exists():
        raise ValueError(f"destination must be absent: {destination}")
    if not (base_overlay / "late-bind-overlay-manifest.json").is_file():
        raise ValueError("base late-bind overlay manifest is absent")
    if not patch.is_file():
        raise ValueError(f"Qwen budget patch is absent: {patch}")
    if runner_patch is not None and not runner_patch.is_file():
        raise ValueError(f"Qwen V2 runner patch is absent: {runner_patch}")

    shutil.copytree(base_overlay, destination, symlinks=True)
    os.chmod(destination, 0o755)
    os.chmod(destination / "vllm", 0o755)
    late_bind_manifest_path = destination / "late-bind-overlay-manifest.json"
    late_bind_manifest = json.loads(late_bind_manifest_path.read_text(encoding="utf-8"))
    late_bind_manifest["pythonpath"] = str(destination)
    late_bind_manifest_path.write_text(
        json.dumps(late_bind_manifest, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.chmod(late_bind_manifest_path, 0o644)
    protocol_shadow = materialize_shadow(source_root, destination, PROTOCOL_SHADOW)
    runner_shadows = []
    if runner_patch is not None:
        runner_shadows = [
            materialize_shadow(source_root, destination, relative)
            for relative in V2_RUNNER_SHADOWS
        ]
    subprocess.run(
        ["patch", "--batch", "--forward", "-p1", "-d", str(destination / "vllm")],
        input=patch.read_bytes(),
        check=True,
    )
    if runner_patch is not None:
        subprocess.run(
            ["patch", "--batch", "--forward", "-p1", "-d", str(destination / "vllm")],
            input=runner_patch.read_bytes(),
            check=True,
        )
    shadows = [protocol_shadow, *runner_shadows]
    manifest = {
        "schema": 2,
        "mode": "direct-late-bind-qwen-thinking-budget-compat",
        "source_root": str(source_root),
        "base_overlay": str(base_overlay),
        "base_manifest_sha256": sha256(base_overlay / "late-bind-overlay-manifest.json"),
        "patch": str(patch),
        "patch_sha256": sha256(patch),
        "shadows": {
            str(shadow.relative_to(destination)): sha256(shadow) for shadow in shadows
        },
        "runner_patch": str(runner_patch) if runner_patch is not None else None,
        "runner_patch_sha256": sha256(runner_patch) if runner_patch is not None else None,
        "runner_requirement": (
            "VLLM_USE_V2_MODEL_RUNNER=1" if runner_patch is not None
            else "VLLM_USE_V2_MODEL_RUNNER=0"
        ),
        "rollback": "restore the prior VLLM_LATE_BIND_OVERLAY_DIR and restart",
    }
    manifest_path = destination / "qwen-thinking-budget-overlay-manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")
    normalize_runtime_permissions(destination)
    return manifest


def verify(
    source_root: Path,
    destination: Path,
    patch: Path,
    runner_patch: Path | None,
) -> dict:
    source_root = source_root.resolve()
    destination = destination.resolve()
    patch = patch.resolve()
    runner_patch = runner_patch.resolve() if runner_patch is not None else None
    manifest_path = destination / "qwen-thinking-budget-overlay-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema") not in (1, 2)
        or manifest.get("mode")
        != "direct-late-bind-qwen-thinking-budget-compat"
    ):
        raise ValueError("Qwen budget overlay identity is invalid")
    if manifest.get("source_root") != str(source_root):
        raise ValueError("Qwen budget source root drifted")
    if manifest.get("patch_sha256") != sha256(patch):
        raise ValueError("Qwen budget patch drifted")
    late_bind_manifest = json.loads(
        (destination / "late-bind-overlay-manifest.json").read_text(encoding="utf-8")
    )
    if late_bind_manifest.get("pythonpath") != str(destination):
        raise ValueError("late-bind manifest Python path drifted")
    if manifest.get("schema") == 1:
        shadow_hashes = {str(manifest["shadow"]): manifest.get("shadow_sha256")}
    else:
        shadow_hashes = manifest.get("shadows", {})
    for relative, expected_hash in shadow_hashes.items():
        shadow = destination / relative
        if not shadow.is_file() or shadow.is_symlink() or sha256(shadow) != expected_hash:
            raise ValueError(f"Qwen budget shadow drifted: {relative}")
    protocol = (destination / "vllm" / PROTOCOL_SHADOW).read_text(encoding="utf-8")
    if "def translate_qwen_thinking_controls" not in protocol:
        raise ValueError("Qwen control translation is absent")
    if "thinking_token_budget is not yet supported by the V2" in protocol:
        raise ValueError("protocol unexpectedly shadows runner validation")
    expected_runner_hash = manifest.get("runner_patch_sha256")
    expected_runner_requirement = (
        "VLLM_USE_V2_MODEL_RUNNER=1"
        if runner_patch is not None
        else "VLLM_USE_V2_MODEL_RUNNER=0"
    )
    if manifest.get("runner_requirement") != expected_runner_requirement:
        raise ValueError("Qwen budget runner requirement drifted")
    if expected_runner_hash is not None:
        if runner_patch is None or sha256(runner_patch) != expected_runner_hash:
            raise ValueError("Qwen V2 runner patch drifted")
        input_processor = (
            destination / "vllm" / V2_RUNNER_SHADOWS[0]
        ).read_text(encoding="utf-8")
        sampler = (
            destination / "vllm" / V2_RUNNER_SHADOWS[2]
        ).read_text(encoding="utf-8")
        if "thinking_token_budget is not yet supported by the V2" in input_processor:
            raise ValueError("V2 input processor still rejects thinking budgets")
        if "def _apply_thinking_budget" not in sampler:
            raise ValueError("V2 thinking-budget sampler hook is absent")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-root", type=Path, required=True)
    parser.add_argument("--base-overlay", type=Path)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--runner-patch", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        result = verify(
            args.vllm_root, args.destination, args.patch, args.runner_patch
        )
    else:
        if args.base_overlay is None:
            parser.error("--base-overlay is required when building")
        result = build(
            args.vllm_root,
            args.base_overlay,
            args.destination,
            args.patch,
            args.runner_patch,
        )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
