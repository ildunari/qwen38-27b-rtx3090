#!/usr/bin/env python3
"""Regression canary for AEON reasoning loops before a corrective tool call."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request


TODO_TOOL = {
    "type": "function",
    "function": {
        "name": "todo",
        "description": "Create, list, or update todo items.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["create", "list", "update"]},
                "id": {"type": "integer", "minimum": 1},
                "subject": {"type": "string"},
                "description": {"type": "string"},
                "status": {
                    "type": "string",
                    "enum": ["pending", "in_progress", "completed"],
                },
                "activeForm": {"type": "string"},
            },
            "required": ["action"],
        },
    },
}


def request_payload(model: str, max_tokens: int, thinking_budget: int | None) -> dict:
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "medium",
        },
        "messages": [
            {
                "role": "user",
                "content": (
                    "Create a concise todo before research. Search for AEON calibration "
                    "selector context, then write research-result.json and run the grader."
                ),
            },
            {
                "role": "assistant",
                "reasoning_content": "I will create two concise todo items first.",
                "tool_calls": [
                    {
                        "id": "call_create_1",
                        "type": "function",
                        "function": {
                            "name": "todo",
                            "arguments": json.dumps(
                                {
                                    "action": "create",
                                    "subject": "Research AEON calibration selector context",
                                }
                            ),
                        },
                    },
                    {
                        "id": "call_create_2",
                        "type": "function",
                        "function": {
                            "name": "todo",
                            "arguments": json.dumps(
                                {
                                    "action": "create",
                                    "subject": "Write result and run grader",
                                }
                            ),
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_create_1", "content": "Created #1: Research AEON calibration selector context (pending)"},
            {"role": "tool", "tool_call_id": "call_create_2", "content": "Created #2: Write result and run grader (pending)"},
            {
                "role": "assistant",
                "reasoning_content": "I need to mark the research todo in progress.",
                "tool_calls": [
                    {
                        "id": "call_bad_update",
                        "type": "function",
                        "function": {
                            "name": "todo",
                            "arguments": json.dumps(
                                {
                                    "action": "update",
                                    "status": "in_progress",
                                    "activeForm": "Researching AEON calibration selector context",
                                }
                            ),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_bad_update",
                "content": (
                    "REJECTED todo. Do not copy the malformed call. update requires action, "
                    "status, and a positive numeric id returned by todo create/list"
                ),
            },
            {
                "role": "user",
                "content": (
                    "GENERAL TODO RECOVERY: 1 failed todo operation still requires correction. "
                    "Authoritative returned todo state: #1:pending, #2:pending. Retry only the "
                    "failed operation using a positive numeric ID."
                ),
            },
        ],
        "tools": [TODO_TOOL],
        "tool_choice": "auto",
    }
    if thinking_budget is not None:
        payload["enable_thinking"] = True
        payload["thinking_budget"] = thinking_budget
        payload["extra_body"] = {
            "enable_thinking": True,
            "thinking_budget": thinking_budget,
        }
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://100.71.11.64:8085/v1/chat/completions")
    parser.add_argument("--model", default="qwen38-27b-aeon")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--thinking-budget", type=int, default=512)
    parser.add_argument("--omit-budget", action="store_true")
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()

    thinking_budget = None if args.omit_budget else args.thinking_budget
    body = json.dumps(
        request_payload(args.model, args.max_tokens, thinking_budget)
    ).encode()
    request = urllib.request.Request(
        args.url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=args.timeout) as response:
        result = json.load(response)

    choice = result["choices"][0]
    message = choice["message"]
    reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
    calls = message.get("tool_calls") or []
    usage = result.get("usage") or {}
    repeat_count = reasoning.lower().count("make the update call")
    verdict = {
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_chars": len(reasoning),
        "content_chars": len(message.get("content") or ""),
        "tool_calls": len(calls),
        "repeat_count": repeat_count,
        "requested_thinking_budget": thinking_budget,
    }

    errors = []
    if choice.get("finish_reason") == "length":
        errors.append("completion exhausted inside reasoning")
    if repeat_count >= 10:
        errors.append(f"repeated update phrase {repeat_count} times")
    if thinking_budget is not None and usage.get("completion_tokens", 0) > thinking_budget + 1024:
        errors.append("completion exceeded thinking budget plus final/tool allowance")
    if len(calls) != 1 or calls[0].get("function", {}).get("name") != "todo":
        errors.append("expected exactly one todo correction call")
    else:
        try:
            arguments = json.loads(calls[0]["function"]["arguments"])
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            errors.append(f"invalid tool arguments: {exc}")
        else:
            if arguments.get("action") != "update":
                errors.append("todo correction action is not update")
            if arguments.get("id") != 1:
                errors.append("todo correction did not use authoritative id 1")
            if arguments.get("status") != "in_progress":
                errors.append("todo correction status is not in_progress")

    verdict["passed"] = not errors
    verdict["errors"] = errors
    print(json.dumps(verdict, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
