#!/usr/bin/env python3
"""Offline tests for the selector prompt collector."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / "collect_prompts.py"
SPEC = importlib.util.spec_from_file_location("collect_prompts", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def messages(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": text}]


class CollectPromptsTests(unittest.TestCase):
    def test_normalization_hash_and_fixture_exclusions_are_stable(self) -> None:
        left = MODULE.normalize_messages(messages("① line  \r\n\r\n\r\nnext\t \r\n"))
        right = MODULE.normalize_messages(messages("1 line\n\nnext"))
        self.assertEqual(left, right)
        self.assertEqual(MODULE.content_hash(left), MODULE.content_hash(right))

        exclusions = MODULE.load_json(MODULE.DEFAULT_EXCLUSIONS)
        hashes = MODULE.load_exclusion_hashes(exclusions)
        prompt = json.loads((SCRIPT.parents[1] / "bench/prompts_real.jsonl").read_text().splitlines()[0])
        digest = MODULE.content_hash(MODULE.normalize_messages(messages(prompt["prompt"])))
        self.assertIn(digest, hashes)
        self.assertEqual(len(hashes), len(exclusions["entries"]))

    def test_manifest_is_pinned_and_reports_missing_license_metadata(self) -> None:
        manifest = MODULE.load_json(MODULE.DEFAULT_MANIFEST)
        MODULE.validate_manifest(manifest)
        self.assertEqual(sum(source["limit"] for source in manifest["sources"]), 6800)
        self.assertTrue(all(len(source["revision"]) == 40 for source in manifest["sources"]))
        self.assertEqual(
            {source["id"] for source in manifest["sources"] if source["license"] is None},
            {"da-instruction", "reasoning-v1"},
        )
        self.assertEqual(next(source for source in manifest["sources"] if source["id"] == "gsm8k")["license"],
                         ["mit"])
        self.assertEqual(
            {source["id"] for source in manifest["sources"] if not source["production_eligible"]},
            {"da-instruction", "reasoning-v1", "skolegpt"},
        )
        self.assertTrue(all(entry["sha256"] for source in manifest["sources"] for entry in source["files"]))

    def test_source_selection_deduplicates_excludes_and_splits_deterministically(self) -> None:
        source = {
            "id": "fixture", "adapter": "magicoder", "limit": 10,
            "revision": "a" * 40,
        }
        candidates = [
            {"messages": MODULE.normalize_messages(messages(f"fixture prompt number {index}")), "metadata": {}}
            for index in range(12)
        ]
        candidates.append(candidates[0])
        excluded = MODULE.content_hash(candidates[1]["messages"])
        candidates.append({
            "messages": MODULE.normalize_messages([
                *candidates[1]["messages"],
                {"role": "assistant", "content": "This wrapper must not evade the fixture hash."},
                {"role": "user", "content": "Continue with a different request."},
            ]),
            "metadata": {},
        })

        with mock.patch.object(MODULE, "adapt_rows", return_value=iter(candidates)):
            selected, counts = MODULE.select_source(source, [], {excluded}, "seed")
        self.assertEqual(len(selected), 10)
        self.assertEqual(counts["fixture_excluded"], 2)
        self.assertEqual(counts["within_source_duplicate"], 1)

        rows = [dict(row, src="fixture") for row in selected]
        reversed_rows = [dict(row, src="fixture") for row in reversed(selected)]
        MODULE.assign_splits(rows, "seed")
        MODULE.assign_splits(reversed_rows, "seed")
        split_by_hash = {row["content_sha256"]: row["split"] for row in rows}
        self.assertEqual(
            split_by_hash,
            {row["content_sha256"]: row["split"] for row in reversed_rows},
        )
        self.assertEqual({name: list(split_by_hash.values()).count(name) for name in set(split_by_hash.values())},
                         {"train": 6, "validation": 2, "test": 2})

    def test_dry_run_and_manifest_only_do_not_write_or_access_network(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, receipt, cache = root / "out.jsonl", root / "receipt.json", root / "cache"
            for flag, expected_mode in (([], "dry-run"), (["--manifest-only"], "manifest-only")):
                argv = [
                    str(SCRIPT), *flag, "--output", str(output), "--receipt", str(receipt),
                    "--cache", str(cache),
                ]
                stdout = io.StringIO()
                with (
                    mock.patch.object(sys, "argv", argv),
                    mock.patch.object(MODULE, "collect", side_effect=AssertionError("network path called")),
                    contextlib.redirect_stdout(stdout),
                ):
                    self.assertEqual(MODULE.main(), 0)
                result = json.loads(stdout.getvalue())
                self.assertEqual(result["mode"], expected_mode)
                self.assertFalse(result["network_access_allowed"])
                self.assertFalse(result["data_written"])
                self.assertFalse(result["production_eligible"])
                self.assertEqual(result["corpus_use_policy"], "personal-evaluation-only")
                self.assertEqual(
                    {source["id"] for source in result["restricted_sources"]},
                    {"da-instruction", "reasoning-v1", "skolegpt"},
                )
                self.assertFalse(output.exists())
                self.assertFalse(receipt.exists())
                self.assertFalse(cache.exists())
                self.assertNotIn(str(root), stdout.getvalue())

            argv = [str(SCRIPT), "--apply", "--output", str(output), "--receipt", str(receipt)]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(MODULE, "collect", side_effect=AssertionError("must acknowledge first")),
            ):
                with self.assertRaisesRegex(SystemExit, "personal-evaluation-only"):
                    MODULE.main()
            self.assertFalse(output.exists())
            self.assertFalse(receipt.exists())

    def test_apply_writes_private_secret_free_receipt_and_preserves_existing_output(self) -> None:
        fixture_rows = [{
            "id": 0, "src": "fixture", "split": "train", "think": False,
            "dataset_revision": "a" * 40, "content_sha256": "b" * 64,
            "messages": messages("ordinary public fixture prompt"),
        }]
        fixture_counts = {"sources": {"fixture": {"adapted": 1}}, "splits": {"train": 1}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, receipt = root / "out.jsonl", root / "receipt.json"
            argv = [
                str(SCRIPT), "--apply", "--personal-evaluation-only",
                "--output", str(output), "--receipt", str(receipt),
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(MODULE, "collect", return_value=(fixture_rows, fixture_counts)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(MODULE.main(), 0)
            result = json.loads(receipt.read_text())
            self.assertTrue(result["network_access_allowed"])
            self.assertTrue(result["data_written"])
            self.assertEqual(result["output_count"], 1)
            self.assertEqual(receipt.stat().st_mode & 0o777, 0o600)
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            serialized = receipt.read_text().lower()
            self.assertNotIn("authorization", serialized)
            self.assertNotIn("api_key", serialized)
            self.assertNotIn("ordinary public fixture prompt", serialized)

            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(MODULE, "collect", side_effect=AssertionError("preflight failed")),
            ):
                with self.assertRaises(FileExistsError):
                    MODULE.main()
            self.assertEqual(len(output.read_text().splitlines()), 1)

    def test_collect_pins_snapshot_revision_paths_size_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset_file = root / "data.jsonl"
            dataset_file.write_text(
                "\n".join(
                    json.dumps({"problem": f"Write a complete fixture function number {index}."})
                    for index in range(5)
                ) + "\n",
                encoding="utf-8",
            )
            source = {
                "id": "fixture", "repo_id": "owner/fixture", "revision": "a" * 40,
                "homepage": "https://example.invalid/fixture", "license": "mit",
                "license_evidence": "dataset-card", "use_policy": "production-eligible",
                "production_eligible": True, "policy_reason": "MIT fixture",
                "adapter": "magicoder", "limit": 5,
                "files": [{
                    "path": "data.jsonl", "size": dataset_file.stat().st_size,
                    "sha256": MODULE.file_sha256(dataset_file),
                }],
            }
            manifest = {
                "schema": 1, "normalization": "nfkc-lines-v1", "selection_seed": "seed",
                "split": {"train": 60, "validation": 20, "test": 20}, "sources": [source],
            }
            MODULE.validate_manifest(manifest)
            with mock.patch("huggingface_hub.snapshot_download", return_value=str(root)) as download:
                rows, counts = MODULE.collect(manifest, set(), root / "cache")
            download.assert_called_once_with(
                "owner/fixture", repo_type="dataset", revision="a" * 40,
                allow_patterns=["data.jsonl"], local_dir=root / "cache" / "fixture" / ("a" * 40),
            )
            self.assertEqual(len(rows), 5)
            self.assertEqual(counts["splits"], {"train": 3, "validation": 1, "test": 1})
            self.assertEqual(len({row["content_sha256"] for row in rows}), 5)

            source["files"][0]["sha256"] = "0" * 64
            with mock.patch("huggingface_hub.snapshot_download", return_value=str(root)):
                with self.assertRaisesRegex(RuntimeError, "pinned file verification failed"):
                    MODULE.collect(manifest, set(), root / "cache")

    def test_manifest_rejects_mutable_revision_and_unsafe_path(self) -> None:
        manifest = MODULE.load_json(MODULE.DEFAULT_MANIFEST)
        manifest["sources"][0]["revision"] = "main"
        with self.assertRaisesRegex(ValueError, "40-character revision"):
            MODULE.validate_manifest(manifest)
        manifest = MODULE.load_json(MODULE.DEFAULT_MANIFEST)
        manifest["sources"][0]["files"][0]["path"] = "../escape.parquet"
        with self.assertRaisesRegex(ValueError, "unsafe file path"):
            MODULE.validate_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
