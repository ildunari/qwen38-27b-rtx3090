#!/usr/bin/env python3
"""CPU-only tests for bounded selector trace capture and rollback."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


HERE = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CAPTURE = load_module("selector_trace_capture", HERE / "selector_trace_capture.py")
ADAPT = load_module("selector_adaptation_capture_test", HERE / "selector_adaptation.py")


class SelectorTraceCaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = CAPTURE.load_json(CAPTURE.DEFAULT_CONFIG)
        self.adaptation = CAPTURE.load_json(CAPTURE.DEFAULT_ADAPTATION)
        self.schema = CAPTURE.load_json(CAPTURE.DEFAULT_SCHEMA)

    def record(self, prompt_id: int = 1) -> dict:
        output = {}
        for name, contract in self.schema["arrays"].items():
            shape = tuple(contract["shape"][1:])
            output[name] = np.zeros(shape, dtype=contract["dtype"])
        output["prompt_id"] = prompt_id
        output["source_id"] = 0
        output["split_id"] = 0
        output["temperature"] = 0.0
        output["accepted_count"] = 0
        return output

    def manifest_base(self) -> dict:
        digest = "a" * 64
        return {
            "trace_schema": self.schema["trace_schema"],
            "corpus_manifest_sha256": digest, "corpus_receipt_sha256": digest,
            "corpus_use_policy": "production-eligible",
            "target_checkpoint": {"config_sha256": digest, "model_sha256": digest},
            "draft_checkpoint": {"config_sha256": digest, "model_sha256": digest},
            "capture_config_sha256": digest, "capture_runner_config_sha256": digest,
            "sources": [{"index": 0, "id": "fixture", "revision": "b" * 40}],
            "splits": {"0": "train", "1": "validation", "2": "test"},
            "runtime_overlay": {
                "source_sha256": digest, "compatible": True,
                "files": {"selector": {"sha256": digest}},
            },
        }

    def test_config_and_installed_source_contract_are_compatible(self) -> None:
        CAPTURE.validate_capture_config(self.config, self.adaptation)
        runtime = CAPTURE.inspect_runtime_sources()
        self.assertTrue(runtime["compatible"])
        self.assertEqual(set(runtime["files"]), {"selector", "speculator", "rejection_sampler"})
        self.assertEqual(CAPTURE.record_nbytes(self.schema), 34515)

    def test_writer_atomically_emits_exact_schema_and_private_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "trace"
            writer = CAPTURE.TraceWriter(
                root, self.schema, self.manifest_base(), max_records=3,
                max_bytes=1_000_000, records_per_shard=1,
            )
            writer.append(self.record(7))
            writer.append(self.record(8))
            writer.overlay_restored = True
            manifest_path = writer.finish()
            self.assertEqual(json.loads((root / "capture-receipt.json").read_text())["status"], "validating")
            writer.mark_complete()
            self.assertEqual([path.name for path in root.glob("shard-*")], ["shard-00000", "shard-00001"])
            self.assertEqual(manifest_path.stat().st_mode & 0o777, 0o600)
            receipt = json.loads((root / "capture-receipt.json").read_text())
            self.assertEqual(receipt["status"], "complete")
            self.assertTrue(receipt["overlay_restored"])
            self.assertFalse(receipt["site_packages_modified"])
            bundles = ADAPT.validate_trace_manifest(manifest_path, self.schema)
            self.assertEqual(sum(bundle["prompt_id"].shape[0] for bundle in bundles), 2)
            self.assertIsInstance(bundles[0]["prompt_id"], np.memmap)

    def test_writer_caps_records_bytes_and_rejects_schema_drift(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            writer = CAPTURE.TraceWriter(
                Path(directory) / "trace", self.schema, self.manifest_base(),
                max_records=1, max_bytes=1, records_per_shard=1,
            )
            with self.assertRaisesRegex(RuntimeError, "byte ceiling"):
                writer.append(self.record())
            bad = self.record(); bad["prompt_text"] = "forbidden"
            with self.assertRaisesRegex(ValueError, "differs"):
                writer._coerce(bad)

    def test_prompt_selection_is_deterministic_and_source_split_stratified(self) -> None:
        rows = []
        for source in ("a", "b", "c"):
            for split in ("train", "validation", "test"):
                for index in range(10):
                    rows.append({"id": len(rows), "src": source, "split": split,
                                 "content_sha256": f"{len(rows):064x}"})
        first = CAPTURE.choose_prompts(rows, 45, "seed")
        second = CAPTURE.choose_prompts(list(reversed(rows)), 45, "seed")
        self.assertEqual([row["id"] for row in first], [row["id"] for row in second])
        counts = __import__("collections").Counter((row["src"], row["split"]) for row in first)
        self.assertEqual(set(counts.values()), {5})

    def test_cpu_replay_pairs_proposal_with_next_verification_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            writer = CAPTURE.TraceWriter(
                Path(directory) / "trace", self.schema, self.manifest_base(),
                max_records=2, max_bytes=1_000_000, records_per_shard=2,
            )
            state = CAPTURE.CaptureState(writer, max_steps_per_prompt=2)
            state.begin({"prompt_id": 41, "source_id": 0, "split_id": 1}, 0.0)
            candidates = torch.arange(16, dtype=torch.int32).repeat(3, 1).unsqueeze(0)
            selected = torch.tensor([0, 1, 2], dtype=torch.int32)
            state.pending = {
                "candidate_ids": candidates,
                "unary_logits": torch.zeros((1, 3, 16), dtype=torch.float16),
                "hidden": torch.zeros((1, 3, 5120), dtype=torch.bfloat16),
                "anchor": torch.tensor([17], dtype=torch.int32),
                "scores": torch.zeros((1, 3, 16, 16), dtype=torch.float32),
                "selected": selected,
                "proposal": torch.log_softmax(torch.zeros((3, 16)), dim=-1),
            }
            processed = torch.full((4, 32), -10.0)
            processed[0, 0] = 10.0
            processed[1, 9] = 10.0
            processed[2, 2] = 10.0
            state.processed(processed)
            output = SimpleNamespace(
                num_sampled=torch.tensor([2]),
                sampled_token_ids=torch.tensor([[0, 9, 0, 0]], dtype=torch.int64),
            )
            state.verified(output)
            record = writer.buffer[0]
            self.assertEqual(int(record["prompt_id"]), 41)
            self.assertEqual(int(record["accepted_count"]), 1)
            self.assertEqual(record["valid_slots"].tolist(), [1, 1, 0])
            self.assertEqual(record["target_token_ids"].tolist(), [0, 9, 2])
            self.assertEqual(record["hidden_bf16_bits"].dtype, np.uint16)
            self.assertEqual(record["target_candidate_logprobs"].shape, (3, 16))
            self.assertEqual(state.step, 1)

    def test_process_local_overlay_restores_every_class_method(self) -> None:
        from vllm.model_executor.models.qwen3_dflash2 import CandidateSelector
        from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

        originals = (CandidateSelector.forward, DFlash2Speculator._generate_draft,
                     RejectionSampler._verify, RejectionSampler.__call__)
        source_hashes = CAPTURE.inspect_runtime_sources()
        state = type("State", (), {"overlay_restored": False})()
        with self.assertRaisesRegex(RuntimeError, "fixture abort"):
            with CAPTURE.capture_overlay(state):
                self.assertIsNot(CandidateSelector.forward, originals[0])
                raise RuntimeError("fixture abort")
        self.assertEqual(
            (CandidateSelector.forward, DFlash2Speculator._generate_draft,
             RejectionSampler._verify, RejectionSampler.__call__),
            originals,
        )
        self.assertTrue(state.overlay_restored)
        self.assertEqual(CAPTURE.inspect_runtime_sources(), source_hashes)


if __name__ == "__main__":
    unittest.main()
