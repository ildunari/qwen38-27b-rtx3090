#!/usr/bin/env python3
"""Hermetic tests for the direct late-bind vLLM overlay."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path


HELPER = Path(__file__).with_name("prepare_vllm_late_bind_overlay.py")
SPEC = importlib.util.spec_from_file_location("late_bind_overlay", HELPER)
assert SPEC and SPEC.loader
overlay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(overlay)


class LateBindOverlayTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.vllm = self.root / "site-packages/vllm"
        source = self.vllm / overlay.API_SERVER
        source.parent.mkdir(parents=True)
        (self.vllm / "__init__.py").write_text("", encoding="utf-8")
        (source.parent / "sibling.py").write_text("SENTINEL = 1\n", encoding="utf-8")
        source.write_text(
            "async def run_server(args, **uvicorn_kwargs):\n"
            + overlay.EARLY_BIND,
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_moves_bind_inside_ready_engine_context(self) -> None:
        destination = self.root / "overlay"
        manifest = overlay.build_overlay(self.vllm, destination)
        shadow = destination / "vllm" / overlay.API_SERVER
        body = shadow.read_text(encoding="utf-8")
        self.assertNotIn(overlay.EARLY_BIND, body)
        self.assertIn("async with build_async_engine_client(args)", body)
        self.assertLess(
            body.index("async with build_async_engine_client(args)"),
            body.index("listen_address, sock = setup_server"),
        )
        for marker in manifest["runtime_markers"]:
            self.assertIn(marker, body)
        self.assertLess(
            body.index(manifest["runtime_markers"][0]),
            body.index("listen_address, sock = setup_server"),
        )
        self.assertLess(
            body.index("listen_address, sock = setup_server"),
            body.index(manifest["runtime_markers"][1]),
        )
        self.assertFalse(manifest["production_eligible"])
        self.assertTrue((shadow.parent / "sibling.py").is_symlink())

    def test_rejects_ambiguous_or_already_instrumented_source(self) -> None:
        source = self.vllm / overlay.API_SERVER
        source.write_text(overlay.EARLY_BIND * 2, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "absent or ambiguous"):
            overlay.build_overlay(self.vllm, self.root / "ambiguous")
        source.write_text(overlay.EARLY_BIND + "QWEN_COLD_START_BIND\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "already contains"):
            overlay.build_overlay(self.vllm, self.root / "instrumented")

    def test_rejects_nonempty_destination_and_missing_source(self) -> None:
        destination = self.root / "occupied"
        destination.mkdir()
        (destination / "owned").write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "absent or empty"):
            overlay.build_overlay(self.vllm, destination)
        with self.assertRaisesRegex(ValueError, "source is absent"):
            overlay.build_overlay(self.root / "missing", self.root / "other")


if __name__ == "__main__":
    unittest.main()
