"""Tool-call compatibility smoke test for OpenAI-compatible model endpoints."""

import argparse
import json
import os
import sys
from datetime import date, timedelta
from typing import Any

from openai import OpenAI


DEFAULT_BASE_URL = "https://api.openai.com/v1"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_date",
            "description": "Get the current date.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather for a location and date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
                },
                "required": ["location", "date"],
                "additionalProperties": False,
            },
        },
    },
]


def env_default(name: str, fallback_name: str | None = None, default: str | None = None) -> str | None:
    return os.environ.get(name) or (os.environ.get(fallback_name) if fallback_name else None) or default


def get_date() -> str:
    return date.today().isoformat()


def get_weather(location: str, date: str) -> str:
    return json.dumps(
        {
            "location": location,
            "date": date,
            "condition": "cloudy",
            "temperature_c": 18,
        }
    )


TOOL_MAP = {
    "get_date": get_date,
    "get_weather": get_weather,
}


def assistant_message_to_dict(message: Any) -> dict[str, Any]:
    """Convert an OpenAI SDK assistant message to a reusable chat message."""
    if hasattr(message, "model_dump"):
        data = message.model_dump(exclude_none=True)
    else:
        data = dict(message)

    reasoning_content = getattr(message, "reasoning_content", None)
    if reasoning_content:
        data["reasoning_content"] = reasoning_content

    if data.get("tool_calls") and data.get("content") is None:
        data["content"] = ""

    return data


def build_extra_body(
    thinking: bool,
    think_mode: str,
    reasoning_effort: str | None,
    extra_body: dict[str, Any] | None,
) -> dict[str, Any]:
    body: dict[str, Any] = {}
    if think_mode == "chat-template":
        body["chat_template_kwargs"] = {"thinking": thinking}
    elif think_mode == "thinking-param":
        body["thinking"] = {"type": "enabled" if thinking else "disabled"}

    if thinking and reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if extra_body:
        body.update(extra_body)
    return body


def run_tool_call_smoke(
    client: OpenAI,
    model: str,
    thinking: bool,
    think_mode: str,
    reasoning_effort: str | None,
    extra_body: dict[str, Any] | None,
    max_rounds: int,
    require_reasoning_content: bool,
) -> bool:
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": (
                "Use the available tools to answer this: what is the weather in "
                "Hangzhou tomorrow? Keep the final answer concise."
            ),
        }
    ]
    tool_call_count = 0
    schema_errors: list[str] = []
    reasoning_seen = False
    final_content = ""

    for round_index in range(1, max_rounds + 1):
        request: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": TOOLS,
            "max_tokens": 2048,
        }
        request_extra_body = build_extra_body(thinking, think_mode, reasoning_effort, extra_body)
        if request_extra_body:
            request["extra_body"] = request_extra_body

        response = client.chat.completions.create(**request)
        message = response.choices[0].message
        finish_reason = response.choices[0].finish_reason
        reasoning_seen = reasoning_seen or bool(getattr(message, "reasoning_content", None))
        messages.append(assistant_message_to_dict(message))

        tool_calls = message.tool_calls or []
        print(f"round={round_index} finish_reason={finish_reason} tool_calls={len(tool_calls)}")

        if not tool_calls:
            final_content = message.content or ""
            break

        tool_call_count += len(tool_calls)
        for tool_call in tool_calls:
            name = tool_call.function.name
            raw_args = tool_call.function.arguments or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                schema_errors.append(f"{name}: invalid JSON args: {exc}")
                args = {}

            if name not in TOOL_MAP:
                schema_errors.append(f"{name}: unknown tool")
                result = json.dumps({"error": f"unknown tool: {name}"})
            else:
                try:
                    if name == "get_weather":
                        missing = [key for key in ("location", "date") if key not in args]
                        if missing:
                            schema_errors.append(f"{name}: missing args {missing}")
                        result = TOOL_MAP[name](**args)
                    else:
                        result = TOOL_MAP[name]()
                except Exception as exc:
                    schema_errors.append(f"{name}: execution failed: {exc}")
                    result = json.dumps({"error": str(exc)})

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

    passed = True
    if tool_call_count == 0:
        print("FAIL: model did not trigger any tool calls")
        passed = False
    if schema_errors:
        print("FAIL: tool-call schema errors:")
        for error in schema_errors:
            print(f"  - {error}")
        passed = False
    if thinking and require_reasoning_content and not reasoning_seen:
        print("FAIL: thinking response did not include reasoning_content")
        passed = False
    if not final_content:
        print("FAIL: model did not return a final answer after tool calls")
        passed = False

    if passed:
        tomorrow = (date.today() + timedelta(days=1)).isoformat()
        print(f"PASS: tool calls={tool_call_count}, reasoning_content={reasoning_seen}, expected_date={tomorrow}")

    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description="Tool-call compatibility smoke test")
    parser.add_argument(
        "--model",
        default=env_default("MODEL_VERIFIER_MODEL"),
        help="Raw model name for the target API (default: $MODEL_VERIFIER_MODEL)",
    )
    parser.add_argument(
        "--base-url",
        default=env_default("MODEL_VERIFIER_BASE_URL", "OPENAI_BASE_URL", DEFAULT_BASE_URL),
        help="API base URL (default: $MODEL_VERIFIER_BASE_URL, $OPENAI_BASE_URL, or OpenAI)",
    )
    parser.add_argument(
        "--api-key",
        default=env_default("MODEL_VERIFIER_API_KEY", "OPENAI_API_KEY"),
        help="API key (default: $MODEL_VERIFIER_API_KEY or $OPENAI_API_KEY)",
    )
    parser.add_argument("--thinking", action="store_true", help="Enable provider thinking mode")
    parser.add_argument(
        "--think-mode",
        choices=["none", "thinking-param", "chat-template"],
        default="none",
        help="Thinking toggle format for the target endpoint (default: none)",
    )
    parser.add_argument(
        "--reasoning-effort",
        help="Optional reasoning effort value added to the request body when --thinking is enabled",
    )
    parser.add_argument(
        "--require-reasoning-content",
        action="store_true",
        help="Fail thinking probes when reasoning_content is absent",
    )
    parser.add_argument(
        "--extra-body",
        help="JSON object merged into extra_body for vendor routing or provider-specific params",
    )
    parser.add_argument("--max-rounds", type=int, default=6, help="Max tool-call rounds (default: 6)")
    args = parser.parse_args()

    if not args.model:
        print("Error: pass --model or set MODEL_VERIFIER_MODEL")
        sys.exit(1)
    if not args.api_key:
        print("Error: pass --api-key or set MODEL_VERIFIER_API_KEY / OPENAI_API_KEY")
        sys.exit(1)

    extra_body = json.loads(args.extra_body) if args.extra_body else None
    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    passed = run_tool_call_smoke(
        client=client,
        model=args.model,
        thinking=args.thinking,
        think_mode=args.think_mode,
        reasoning_effort=args.reasoning_effort if args.thinking else None,
        extra_body=extra_body,
        max_rounds=args.max_rounds,
        require_reasoning_content=args.require_reasoning_content,
    )
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
