#!/usr/bin/env python3
"""Offline reproducibility tests for int8_spec_attn_load_ab.py."""

from __future__ import annotations

import importlib.util
import io
import json
import pathlib
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock


SCRIPT = pathlib.Path(__file__).with_name("int8_spec_attn_load_ab.py")
SPEC = importlib.util.spec_from_file_location("int8_spec_attn_load_ab", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class OfflineHarnessTests(unittest.TestCase):
    def test_default_matrix_is_complete_and_stable(self):
        matrix = MODULE.cases()
        self.assertEqual(len(matrix), 12)
        self.assertEqual(
            [(case.context, case.segments) for case in matrix],
            [
                (context, segments)
                for context in (1_000, 8_000, 32_000, 64_000, 115_000, 128_000)
                for segments in (16, 32)
            ],
        )
        self.assertTrue(all(case.query_len == 4 for case in matrix))

    def test_signed_int32_round_trip_covers_extremes(self):
        samples = (
            (-128, -1, 0, 127),
            (127, 0, -1, -128),
            (-127, 42, -42, 126),
            (0, 0, 0, 0),
        )
        for sample in samples:
            with self.subTest(sample=sample):
                word = MODULE.u32_from_signed_bytes(sample)
                self.assertEqual(MODULE.signed_bytes_from_u32(word), sample)

    def test_signed_unpack_never_wraps_negative_bytes(self):
        self.assertEqual(
            MODULE.signed_bytes_from_u32(0xFF80_7F00), (0, 127, -128, -1)
        )

    def test_signed_round_trip_is_exhaustive_per_lane(self):
        for lane in range(4):
            for value in range(-128, 128):
                sample = [17, -23, 61, -79]
                sample[lane] = value
                word = MODULE.u32_from_signed_bytes(sample)
                self.assertEqual(MODULE.signed_bytes_from_u32(word), tuple(sample))

    def test_production_head_stride_is_int32_aligned_but_not_16_byte_aligned(self):
        self.assertEqual(MODULE.PADDED_HEAD_DIM, 260)
        self.assertEqual(MODULE.PADDED_HEAD_DIM % 4, 0)
        self.assertNotEqual(MODULE.PADDED_HEAD_DIM % 16, 0)
        self.assertEqual(MODULE.PADDED_HEAD_DIM // 4, 65)

    def test_plan_subprocess_is_json_and_does_not_import_torch(self):
        command = [sys.executable, "-I", str(SCRIPT), "--plan"]
        first = subprocess.run(command, check=True, text=True, capture_output=True)
        second = subprocess.run(command, check=True, text=True, capture_output=True)
        one = json.loads(first.stdout)
        two = json.loads(second.stdout)
        self.assertEqual(one, two)
        self.assertEqual(one["schema"], 1)
        self.assertEqual(len(one["cases"]), 12)
        self.assertEqual(one["parity"]["byte_vs_packed"], "exact")
        self.assertEqual(
            one["diagnosis"]["compiled_ir_evidence"]["current_byte_dot_k_width"],
            4,
        )
        self.assertEqual(
            one["diagnosis"]["compiled_ir_evidence"]["packed_int32_dot_k_width"],
            2,
        )
        self.assertEqual(
            one["shape"]["scales"],
            "inline-fp32-alias-of-final-four-head-bytes",
        )
        self.assertNotIn("torch", sys.modules)

    def test_atomic_receipt_replaces_complete_json(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = pathlib.Path(directory) / "nested" / "receipt.json"
            MODULE._atomic_json(receipt, {"status": "running", "results": [1]})
            MODULE._atomic_json(receipt, {"status": "failed", "results": [1, 2]})
            self.assertEqual(
                json.loads(receipt.read_text(encoding="utf-8")),
                {"status": "failed", "results": [1, 2]},
            )
            self.assertEqual(list(receipt.parent.glob(".*.tmp-*")), [])

    def test_gpu_run_requires_durable_output_before_importing_torch(self):
        result = subprocess.run(
            [sys.executable, "-I", str(SCRIPT), "--run", "--contexts", "1000"],
            text=True,
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--run requires --output", result.stderr)

    def test_probe_classification_requires_successful_load_evidence(self):
        exact = {"exact": True, "mismatch_count": 0}
        different = {"exact": False, "mismatch_count": 1}
        error = {"diagnostic_error": "compile failed"}
        self.assertEqual(
            MODULE.classify_probe_results(exact, exact, different),
            "dot-layout-rounding",
        )
        self.assertEqual(
            MODULE.classify_probe_results(different, exact, different),
            "load-or-unpack-bytes-differ",
        )
        self.assertEqual(
            MODULE.classify_probe_results(exact, exact, exact),
            "post-dot-softmax-or-reduction-layout",
        )
        self.assertEqual(
            MODULE.classify_probe_results(error, exact, different),
            "inconclusive-probe-error",
        )

    def test_unexpected_gpu_error_keeps_durable_failure_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = pathlib.Path(directory) / "partial.json"
            with mock.patch.object(
                MODULE, "run_gpu", side_effect=RuntimeError("synthetic failure")
            ):
                with redirect_stdout(io.StringIO()):
                    status = MODULE.main(
                        [
                            "--run",
                            "--contexts",
                            "1000",
                            "--segments",
                            "16",
                            "--output",
                            str(receipt),
                        ]
                    )
            self.assertEqual(status, 1)
            payload = json.loads(receipt.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "failed")
            self.assertFalse(payload["passed"])
            self.assertEqual(payload["failure"]["kind"], "unexpected-error")
            self.assertEqual(payload["failure"]["error_type"], "RuntimeError")
            self.assertEqual(payload["receipt_path"], str(receipt.resolve()))
            self.assertIsInstance(payload["updated_unix"], float)

    def test_invalid_matrix_is_rejected(self):
        invalid = (
            ((), (16,), 4),
            ((1,), (), 4),
            ((0,), (16,), 4),
            ((1,), (16,), 0),
        )
        for contexts, segments, query_len in invalid:
            with self.subTest(contexts=contexts, segments=segments, query_len=query_len):
                with self.assertRaises(ValueError):
                    MODULE.cases(contexts, segments, query_len)


if __name__ == "__main__":
    unittest.main()
