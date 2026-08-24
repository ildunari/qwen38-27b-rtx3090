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

    def test_production_only_plan_and_apply_use_exact_eligible_source_set(self) -> None:
        manifest = MODULE.load_json(MODULE.DEFAULT_MANIFEST)
        eligible = [source for source in manifest["sources"] if source["production_eligible"]]
        expected_ids = {"ultrachat", "magicoder", "gsm8k"}
        expected_bytes = sum(entry["size"] for source in eligible for entry in source["files"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output, receipt = root / "out.jsonl", root / "receipt.json"
            argv = [
                str(SCRIPT), "--production-eligible-only",
                "--output", str(output), "--receipt", str(receipt),
            ]
            stdout = io.StringIO()
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(MODULE, "collect", side_effect=AssertionError("dry run downloaded")),
                contextlib.redirect_stdout(stdout),
            ):
                self.assertEqual(MODULE.main(), 0)
            plan = json.loads(stdout.getvalue())
            self.assertTrue(plan["production_eligible"])
            self.assertEqual(plan["corpus_use_policy"], "production-eligible")
            self.assertEqual(plan["source_mode"], "production-eligible-only")
            self.assertEqual({source["id"] for source in plan["sources"]}, expected_ids)
            self.assertEqual(plan["source_count"], 3)
            self.assertEqual(plan["planned_prompt_limit"], 3900)
            self.assertEqual(plan["planned_download_bytes"], expected_bytes)
            self.assertEqual(
                {source["id"] for source in plan["filtered_sources"]},
                {"da-instruction", "reasoning-v1", "skolegpt"},
            )
            self.assertEqual(plan["restricted_sources"], [])

            rows = [{
                "id": 0, "src": "gsm8k", "split": "test", "think": True,
                "dataset_revision": "a" * 40, "content_sha256": "b" * 64,
                "messages": messages("production eligible fixture prompt"),
            }]
            counts = {"sources": {"gsm8k": {"adapted": 1}}, "splits": {"test": 1}}
            argv.insert(1, "--apply")
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(MODULE, "collect", return_value=(rows, counts)) as collect,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(MODULE.main(), 0)
            resolved = collect.call_args.args[0]
            self.assertEqual({source["id"] for source in resolved["sources"]}, expected_ids)
            written = json.loads(receipt.read_text())
            self.assertTrue(written["production_eligible"])
            self.assertTrue(written["data_written"])
            self.assertEqual(receipt.stat().st_mode & 0o777, 0o600)
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)

    def test_production_filter_prevents_restricted_download_requests(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            eligible_file = root / "eligible.jsonl"
            eligible_file.write_text(
                json.dumps({"problem": "Write a complete production fixture function."}) + "\n",
                encoding="utf-8",
            )
            common = {
                "adapter": "magicoder", "limit": 1, "revision": "a" * 40,
                "use_policy": "production-eligible", "policy_reason": "fixture",
            }
            eligible = {
                **common, "id": "eligible", "repo_id": "owner/eligible",
                "production_eligible": True,
                "files": [{"path": eligible_file.name, "size": eligible_file.stat().st_size,
                           "sha256": MODULE.file_sha256(eligible_file)}],
            }
            restricted = {
                **common, "id": "restricted", "repo_id": "owner/restricted",
                "production_eligible": False, "use_policy": "personal-evaluation-only",
                "files": [{"path": "restricted-never-request.jsonl", "size": 1,
                           "sha256": "0" * 64}],
            }
            manifest = {
                "selection_seed": "seed", "sources": [eligible, restricted],
            }
            resolved, excluded = MODULE.resolve_sources(manifest, True)
            with mock.patch("huggingface_hub.snapshot_download", return_value=str(root)) as download:
                rows, counts = MODULE.collect(resolved, set(), root / "cache")
            download.assert_called_once_with(
                "owner/eligible", repo_type="dataset", revision="a" * 40,
                allow_patterns=["eligible.jsonl"], local_dir=root / "cache" / "eligible" / ("a" * 40),
            )
            self.assertEqual([entry["id"] for entry in excluded], ["restricted"])
            self.assertEqual(len(rows), 1)
            self.assertEqual(set(counts["sources"]), {"eligible"})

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
