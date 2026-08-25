#!/usr/bin/env python3
"""Hermetic tests for the Qwen thinking-budget overlay helper."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import stat
import tempfile
import unittest


HELPER = Path(__file__).with_name("prepare_vllm_qwen_budget_overlay.py")
SPEC = importlib.util.spec_from_file_location("qwen_budget_overlay", HELPER)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class RuntimePermissionTests(unittest.TestCase):
    def test_normalizes_materialized_code_without_following_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            overlay = Path(temporary) / "overlay"
            nested = overlay / "vllm" / "entrypoints"
            nested.mkdir(parents=True, mode=0o700)
            code = nested / "api_server.py"
            code.write_text("pass\n", encoding="utf-8")
            code.chmod(0o600)
            target = Path(temporary) / "target.py"
            target.write_text("secret mode sentinel\n", encoding="utf-8")
            target.chmod(0o600)
            link = nested / "linked.py"
            os.symlink(target, link)

            MODULE.normalize_runtime_permissions(overlay)

            self.assertEqual(stat.S_IMODE(overlay.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(nested.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(code.stat().st_mode), 0o644)
            self.assertTrue(link.is_symlink())
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
