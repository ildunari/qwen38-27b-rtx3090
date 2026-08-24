#!/usr/bin/env python3
"""Hermetic CPU tests for the DFlash selector-adaptation contracts."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file


SCRIPT = Path(__file__).resolve().parents[1] / "selector_adaptation.py"
SPEC = importlib.util.spec_from_file_location("selector_adaptation", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class SelectorAdaptationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = MODULE.load_json(MODULE.DEFAULT_CONFIG)
        self.schema = MODULE.load_json(MODULE.DEFAULT_TRACE_SCHEMA)

    def test_frozen_rank16_three_seed_and_trace_contracts(self) -> None:
        MODULE.validate_config(self.config)
        MODULE.validate_trace_schema(self.schema, self.config)
        self.assertEqual(self.config["training"]["rank"], 16)
        self.assertEqual(self.config["training"]["seeds"], [17, 29, 43])
        self.assertEqual(self.config["training"]["trainable_parameter_count"], 86016)
        self.assertEqual(self.config["export"]["allowed_changed_tensors"], [MODULE.TARGET_TENSOR])
        self.assertTrue(self.schema["prompt_text_forbidden"])

    def test_oracle_headroom_and_hard_tail_stop_gates(self) -> None:
        count, depth, top_k = 16, 3, 16
        prompt_ids = np.arange(count, dtype=np.int64)
        temperature = np.concatenate((np.zeros(8), np.ones(8))).astype(np.float32)
        target = np.tile(np.arange(10, 13, dtype=np.int32), (count, 1))
        selected = target.copy()
        selected[:, 1:] += 100
        candidates = np.zeros((count, depth, top_k), dtype=np.int32)
        candidates[:, :, 0] = target
        log_target = np.full((count, depth, top_k), -100.0, dtype=np.float32)
        log_target[:, :, 0] = np.log(0.95)
        log_proposal = np.full_like(log_target, -100.0)
        log_proposal[:, :, 0] = np.log(0.50)
        arrays = {
            "prompt_id": prompt_ids, "temperature": temperature,
            "target_token_ids": target, "selected_token_ids": selected,
            "candidate_ids": candidates, "valid_slots": np.ones((count, depth), dtype=np.uint8),
            "target_candidate_logprobs": log_target, "proposal_logprobs": log_proposal,
        }
        metrics = MODULE.oracle_metrics(arrays, self.config["oracle_gates"])
        self.assertFalse(metrics["stop"])
        self.assertEqual(metrics["greedy"]["oracle_hard_tail_accepted_per_step"], 3.0)
        self.assertGreater(metrics["sampled"]["oracle_hard_tail_accepted_per_step"], 2.29)

        candidates[:, :, 0] = 999
        low = MODULE.oracle_metrics(arrays, self.config["oracle_gates"])
        self.assertTrue(low["stop"])
        self.assertIn("greedy-oracle-headroom-insufficient", low["stop_reasons"])
        json.dumps(low, allow_nan=False)

    def test_trace_manifest_is_prompt_free_hash_bound_and_memory_mapped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shard = root / "shard-00000"
            shard.mkdir()
            arrays = {}
            for name, contract in self.schema["arrays"].items():
                shape = tuple(2 if dim == "N" else dim for dim in contract["shape"])
                value = np.zeros(shape, dtype=contract["dtype"])
                if name == "source_id":
                    value[:] = 0
                np.save(shard / f"{name}.npy", value, allow_pickle=False)
                path = shard / f"{name}.npy"
                arrays[name] = {
                    "file": path.name, "shape": list(shape), "size": path.stat().st_size,
                    "sha256": MODULE.sha256_file(path),
                }
            digest = "a" * 64
            checkpoint = {"config_sha256": "b" * 64, "model_sha256": "c" * 64}
            manifest = {
                "trace_schema": self.schema["trace_schema"],
                "corpus_manifest_sha256": digest, "corpus_receipt_sha256": digest,
                "corpus_use_policy": "personal-evaluation-only",
                "target_checkpoint": {"config_sha256": digest, "model_sha256": digest},
                "draft_checkpoint": dict(checkpoint), "capture_config_sha256": digest,
                "capture_runner_config_sha256": digest,
                "sources": [{"index": 0, "id": "fixture", "revision": "d" * 40}],
                "splits": {"0": "train", "1": "validation", "2": "test"},
                "shards": [{"path": shard.name, "arrays": arrays}],
            }
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            bundles = MODULE.validate_trace_manifest(path, self.schema, checkpoint)
            self.assertIsInstance(bundles[0]["prompt_id"], np.memmap)

            manifest["prompt_text"] = "must never enter trace evidence"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must not contain prompt text"):
                MODULE.validate_trace_manifest(path, self.schema, checkpoint)
            manifest.pop("prompt_text")
            manifest["draft_checkpoint"]["model_sha256"] = "e" * 64
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                MODULE.validate_trace_manifest(path, self.schema, checkpoint)

    def _checkpoint(self, root: Path) -> tuple[Path, dict]:
        checkpoint = root / "base"
        checkpoint.mkdir()
        config = {
            "architectures": ["DFlash2DraftModel"], "hidden_size": 5120,
            "dflash_config": {"selector_rank": 256, "selector_top_k": 16, "block_size": 8,
                              "target_layer_ids": [5, 19, 33, 47, 61]},
            "quantization_config": {"ignore": ["candidate_selector.hidden_projection"]},
        }
        (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
        save_file({MODULE.TARGET_TENSOR: torch.ones((256, 5120), dtype=torch.bfloat16),
                   "unchanged.weight": torch.arange(4, dtype=torch.float32)},
                  checkpoint / "model.safetensors")
        return checkpoint, MODULE.inspect_checkpoint(checkpoint, self.config)

    def test_checkpoint_compatibility_is_inspected_not_assumed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint, info = self._checkpoint(Path(directory))
            self.assertTrue(info["compatibility_verified"])
            self.assertEqual(info["target_shape"], [256, 5120])
            config = json.loads((checkpoint / "config.json").read_text())
            config["hidden_size"] = 4096
            (checkpoint / "config.json").write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hidden_size"):
                MODULE.inspect_checkpoint(checkpoint, self.config)

    def test_export_is_reversible_and_changes_only_hidden_projection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, info = self._checkpoint(root)
            adapter = root / "adapter.safetensors"
            metadata = {
                "target_tensor": MODULE.TARGET_TENSOR, "rank": "16", "alpha": "16.0",
                "base_model_sha256": info["model_sha256"],
                "base_config_sha256": info["config_sha256"],
                "adaptation_config_sha256": MODULE.sha256_file(MODULE.DEFAULT_CONFIG),
                "trace_manifest_sha256": "f" * 64, "seed": "17",
            }
            save_file({"lora_A": torch.ones((16, 5120), dtype=torch.float32) * 0.1,
                       "lora_B": torch.ones((256, 16), dtype=torch.float32) * 0.1},
                      adapter, metadata=metadata)
            export = root / "candidate"
            plan = MODULE.export_checkpoint(checkpoint, export, adapter, self.config, info, False)
            self.assertFalse(plan["apply"])
            self.assertFalse(export.exists())
            before_hash = MODULE.sha256_file(checkpoint / "model.safetensors")
            result = MODULE.export_checkpoint(checkpoint, export, adapter, self.config, info, True)
            self.assertEqual(result["changed_tensors"], [MODULE.TARGET_TENSOR])
            self.assertEqual(MODULE.sha256_file(checkpoint / "model.safetensors"), before_hash)
            base_tensors, exported = load_file(checkpoint / "model.safetensors"), load_file(export / "model.safetensors")
            self.assertTrue(torch.equal(base_tensors["unchanged.weight"], exported["unchanged.weight"]))
            self.assertFalse(torch.equal(base_tensors[MODULE.TARGET_TENSOR], exported[MODULE.TARGET_TENSOR]))
            self.assertEqual((export / "config.json").read_bytes(), (checkpoint / "config.json").read_bytes())

    def test_adapter_rejects_wrong_base_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, info = self._checkpoint(root)
            adapter = root / "adapter.safetensors"
            save_file({"lora_A": torch.zeros((16, 5120)), "lora_B": torch.zeros((256, 16))}, adapter,
                      metadata={"target_tensor": MODULE.TARGET_TENSOR, "rank": "16", "alpha": "16.0",
                                "base_model_sha256": "0" * 64,
                                "base_config_sha256": info["config_sha256"],
                                "adaptation_config_sha256": "1" * 64,
                                "trace_manifest_sha256": "2" * 64, "seed": "17"})
            with self.assertRaisesRegex(ValueError, "base_model_sha256"):
                MODULE.inspect_adapter(adapter, info, self.config)


if __name__ == "__main__":
    unittest.main()
