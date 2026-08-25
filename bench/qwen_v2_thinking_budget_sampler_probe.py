#!/usr/bin/env python3
"""Exercise the V2 Qwen thinking-budget sampler seam on CUDA."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import torch

from vllm.v1.worker.gpu.sample.sampler import Sampler


END_TOKEN = 248069


def make_sampler() -> Sampler:
    sampler = Sampler.__new__(Sampler)
    sampler.thinking_end_token_id = END_TOKEN
    sampler.thinking_budgets = np.array([1, 3], dtype=np.int64)
    sampler.thinking_budgets_gpu = torch.tensor(
        [1, 3], dtype=torch.int64, device="cuda"
    )
    sampler.thinking_active_gpu = torch.tensor(
        [True, True], dtype=torch.bool, device="cuda"
    )
    sampler.req_states = SimpleNamespace(
        prompt_len=SimpleNamespace(
            gpu=torch.tensor([10, 20], dtype=torch.int64, device="cuda")
        )
    )
    return sampler


def main() -> int:
    if not torch.cuda.is_available():
        print(json.dumps({"passed": False, "error": "CUDA is unavailable"}))
        return 2

    sampler = make_sampler()
    logits = torch.zeros((4, END_TOKEN + 2), device="cuda")
    expanded = torch.tensor([0, 0, 1, 1], dtype=torch.int64, device="cuda")
    positions = torch.tensor([10, 11, 21, 22], dtype=torch.int64, device="cuda")
    input_ids = torch.tensor([123, 456, 789, END_TOKEN], device="cuda")
    sampler._apply_thinking_budget(
        logits,
        expanded,
        np.array([0, 1], dtype=np.int64),
        positions,
        input_ids,
    )

    forced = torch.isfinite(logits[:, END_TOKEN]).cpu().tolist()
    finite_counts = torch.isfinite(logits).sum(dim=1).cpu().tolist()
    # Request 0 is at its budget on both speculative rows. Request 1 reaches its
    # budget only on row 3, where the prefix already contains a natural end.
    expected_forced = [True, True, True, True]
    expected_counts = [1, 1, END_TOKEN + 2, END_TOKEN + 2]

    accepted = torch.tensor(
        [[END_TOKEN, 0], [777, 0]], dtype=torch.int64, device="cuda"
    )
    num_sampled = torch.tensor([1, 1], dtype=torch.int64, device="cuda")
    sampler.update_thinking_state(
        torch.tensor([0, 1], dtype=torch.int64, device="cuda"),
        accepted,
        num_sampled,
    )
    active = sampler.thinking_active_gpu.cpu().tolist()

    passed = (
        forced == expected_forced
        and finite_counts == expected_counts
        and active == [False, True]
    )
    result = {
        "passed": passed,
        "end_token_finite": forced,
        "finite_logit_counts": finite_counts,
        "thinking_active_after_accept": active,
    }
    print(json.dumps(result, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
