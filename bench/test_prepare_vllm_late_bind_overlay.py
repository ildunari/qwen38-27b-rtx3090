#!/usr/bin/env python3
"""Hermetic tests for the direct late-bind vLLM overlay."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock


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

    def test_production_overlay_is_pinned_and_verifiable(self) -> None:
        source = self.vllm / overlay.API_SERVER
        approved = overlay.sha256(source)
        destination = self.root / "production"
        with mock.patch.object(overlay, "APPROVED_SOURCE_SHA256", approved):
            manifest = overlay.build_overlay(
                self.vllm,
                destination,
                expected_source_sha256=approved,
                production=True,
            )
        self.assertTrue(manifest["production_eligible"])
        self.assertFalse(manifest["experimental"])
        with mock.patch.object(overlay, "APPROVED_SOURCE_SHA256", approved):
            verified = overlay.verify_overlay(
                self.vllm,
                destination,
                expected_source_sha256=approved,
                require_production=True,
            )
        self.assertEqual(verified["source_sha256"], approved)

    def test_production_overlay_fails_closed_on_source_or_overlay_drift(self) -> None:
        source = self.vllm / overlay.API_SERVER
        approved = overlay.sha256(source)
        with self.assertRaisesRegex(ValueError, "source-controlled approval"):
            overlay.build_overlay(
                self.vllm,
                self.root / "wrong-source",
                expected_source_sha256="0" * 64,
                production=True,
            )
        with self.assertRaisesRegex(ValueError, "requires an expected"):
            overlay.build_overlay(
                self.vllm,
                self.root / "unpinned",
                production=True,
            )
        destination = self.root / "drift"
        with mock.patch.object(overlay, "APPROVED_SOURCE_SHA256", approved):
            overlay.build_overlay(
                self.vllm,
                destination,
                expected_source_sha256=approved,
                production=True,
            )
        source.write_text(source.read_text(encoding="utf-8") + "# drift\n", encoding="utf-8")
        with mock.patch.object(overlay, "APPROVED_SOURCE_SHA256", approved):
            with self.assertRaisesRegex(ValueError, "source drifted"):
                overlay.verify_overlay(
                    self.vllm,
                    destination,
                    expected_source_sha256=approved,
                    require_production=True,
                )

        source.write_text(
            "async def run_server(args, **uvicorn_kwargs):\n" + overlay.EARLY_BIND,
            encoding="utf-8",
        )
        instrumented = destination / "vllm" / overlay.API_SERVER
        instrumented.write_text(
            instrumented.read_text(encoding="utf-8") + "# tampered\n",
            encoding="utf-8",
        )
        with mock.patch.object(overlay, "APPROVED_SOURCE_SHA256", approved):
            with self.assertRaisesRegex(ValueError, "instrumented overlay"):
                overlay.verify_overlay(
                    self.vllm,
                    destination,
                    expected_source_sha256=approved,
                    require_production=True,
                )


if __name__ == "__main__":
    unittest.main()
