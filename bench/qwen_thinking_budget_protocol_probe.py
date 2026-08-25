#!/usr/bin/env python3
"""Assert Qwen thinking-control precedence in an activated vLLM overlay."""

from __future__ import annotations

import json

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest


def resolved(**kwargs) -> dict:
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "probe"}],
        model="qwen3.8-27b",
        **kwargs,
    )
    return {
        "budget": request.thinking_token_budget,
        "enable": request.enable_thinking,
        "template": request.chat_template_kwargs or {},
    }


def main() -> int:
    cases = {
        "native_precedence": resolved(
            thinking_token_budget=11,
            thinking_budget=22,
            extra_body={"thinking_budget": 33},
            enable_thinking=True,
        ),
        "qwen_root": resolved(thinking_budget=22, enable_thinking=True),
        "native_nested": resolved(
            extra_body={"thinking_token_budget": 33, "enable_thinking": True}
        ),
        "qwen_nested": resolved(
            extra_body={"thinking_budget": 44, "enable_thinking": True}
        ),
        "medium_default": resolved(
            chat_template_kwargs={"reasoning_effort": "medium"}
        ),
        "explicit_enable_default": resolved(enable_thinking=True),
        "disabled": resolved(
            enable_thinking=False,
            chat_template_kwargs={"reasoning_effort": "medium"},
        ),
        "none_effort": resolved(reasoning_effort="none"),
    }
    expected = {
        "native_precedence": 11,
        "qwen_root": 22,
        "native_nested": 33,
        "qwen_nested": 44,
        "medium_default": 14336,
        "explicit_enable_default": 14336,
        "disabled": None,
        "none_effort": None,
    }
    failures = {
        name: {"expected": expected[name], "observed": value["budget"]}
        for name, value in cases.items()
        if value["budget"] != expected[name]
    }
    if cases["disabled"]["template"].get("enable_thinking") is not False:
        failures["disabled_template"] = cases["disabled"]
    print(json.dumps({"passed": not failures, "cases": cases, "failures": failures}, indent=2, sort_keys=True))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
