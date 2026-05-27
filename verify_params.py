"""Preflight compatibility probes for OpenAI-compatible model endpoints."""

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any

import httpx
from openai import BadRequestError, OpenAI


DEFAULT_BASE_URL = "https://api.openai.com/v1"
SAMPLING_PROBE_PARAMS: dict[str, Any] = {
    "temperature": 0.2,
    "top_p": 0.8,
    "presence_penalty": 0.5,
    "frequency_penalty": 0.5,
}


@dataclass
class ProbeResult:
    accepted: bool
    message: str
    reasoning_seen: bool = False
    rejected: bool = False


def env_default(name: str, fallback_name: str | None = None, default: str | None = None) -> str | None:
    return os.environ.get(name) or (os.environ.get(fallback_name) if fallback_name else None) or default


def get_client(base_url: str, api_key: str) -> OpenAI:
    return OpenAI(
        base_url=base_url,
        api_key=api_key,
        http_client=httpx.Client(timeout=60.0),
    )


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


def make_request(
    client: OpenAI,
    model: str,
    thinking: bool,
    think_mode: str,
    reasoning_effort: str | None,
    extra_body: dict[str, Any] | None = None,
    extra_params: dict[str, Any] | None = None,
) -> ProbeResult:
    """Send one small probe request."""
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": "Calculate 17 * 19, then answer with only the final number.",
            }
        ],
        "max_tokens": 256,
    }

    request_extra_body = build_extra_body(thinking, think_mode, reasoning_effort, extra_body)
    if request_extra_body:
        kwargs["extra_body"] = request_extra_body
    if extra_params:
        kwargs.update(extra_params)

    try:
        response = client.chat.completions.create(**kwargs)
        if not response.choices:
            return ProbeResult(False, "response had no choices")
        msg = response.choices[0].message
        content = (msg.content or "")[:80]
        reasoning_content = getattr(msg, "reasoning_content", None)
        return ProbeResult(True, f"accepted; content={content!r}", bool(reasoning_content))
    except BadRequestError as e:
        return ProbeResult(False, f"rejected(400): {e.message}", rejected=True)
    except Exception as e:
        return ProbeResult(False, f"error: {type(e).__name__}: {e}")


def run_basic_probe(
    label: str,
    client: OpenAI,
    model: str,
    thinking: bool,
    think_mode: str,
    reasoning_effort: str | None,
    extra_body: dict[str, Any] | None,
    require_reasoning_content: bool,
) -> bool:
    result = make_request(client, model, thinking, think_mode, reasoning_effort, extra_body)
    if not result.accepted:
        print(f"  FAIL {label}: {result.message}")
        return False
    if require_reasoning_content and not result.reasoning_seen:
        print(f"  FAIL {label}: accepted but no reasoning_content was returned")
        return False

    reasoning_note = "reasoning_content=yes" if result.reasoning_seen else "reasoning_content=no"
    print(f"  PASS {label}: {result.message}; {reasoning_note}")
    return True


def run_sampling_probe(
    client: OpenAI,
    model: str,
    thinking: bool,
    think_mode: str,
    reasoning_effort: str | None,
    extra_body: dict[str, Any] | None,
    sampling_policy: str,
) -> bool:
    if sampling_policy == "skip":
        return True

    all_passed = True
    print("\nSampling parameter probes:")
    for name, value in SAMPLING_PROBE_PARAMS.items():
        result = make_request(
            client=client,
            model=model,
            thinking=thinking,
            think_mode=think_mode,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
            extra_params={name: value},
        )
        if sampling_policy == "accept":
            passed = result.accepted
            prefix = "PASS" if passed else "FAIL"
            print(f"  {prefix} {name}={value}: expected accept; {result.message}")
        elif sampling_policy == "reject":
            passed = result.rejected
            prefix = "PASS" if passed else "FAIL"
            print(f"  {prefix} {name}={value}: expected reject; {result.message}")
        else:
            passed = True
            outcome = "accepted" if result.accepted else "not accepted"
            print(f"  INFO {name}={value}: {outcome}; {result.message}")

        all_passed = all_passed and passed

    return all_passed


def run_verification(
    base_url: str,
    api_key: str,
    model: str,
    thinking: bool,
    think_mode: str,
    reasoning_effort: str | None,
    extra_body: dict[str, Any] | None,
    require_reasoning_content: bool,
    sampling_policy: str,
) -> bool:
    client = get_client(base_url, api_key)
    mode_str = "thinking" if thinking else "non-thinking"

    print(f"\n{'=' * 72}")
    print(f"Mode: {mode_str} (think-mode: {think_mode})")
    print(f"Model: {model}")
    print(f"Base URL: {base_url}")
    print(f"{'=' * 72}\n")

    all_passed = run_basic_probe(
        "basic request",
        client,
        model,
        thinking,
        think_mode,
        reasoning_effort,
        extra_body,
        require_reasoning_content and thinking,
    )
    all_passed = (
        run_sampling_probe(
            client,
            model,
            thinking,
            think_mode,
            reasoning_effort,
            extra_body,
            sampling_policy,
        )
        and all_passed
    )

    print(f"\nResult: {'ALL PASSED' if all_passed else 'SOME FAILED'}")
    return all_passed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify an OpenAI-compatible model endpoint before benchmark runs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python verify_params.py --model your-model-id
  python verify_params.py --model your-model-id --all --sampling-policy report
  python verify_params.py --model your-model-id --thinking --think-mode thinking-param --reasoning-effort high
  python verify_params.py --model your-model-id --thinking --think-mode chat-template --base-url http://localhost:8000/v1
""",
    )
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
    parser.add_argument("--thinking", action="store_true", help="Probe thinking mode")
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
        help="Fail thinking probes if the API does not return reasoning_content",
    )
    parser.add_argument(
        "--sampling-policy",
        choices=["skip", "report", "accept", "reject"],
        default="report",
        help="How to treat temperature/top_p/penalty probes (default: report)",
    )
    parser.add_argument(
        "--extra-body",
        help="JSON object merged into extra_body for vendor routing or provider-specific params",
    )
    parser.add_argument("--all", action="store_true", help="Verify both thinking and non-thinking modes")

    args = parser.parse_args()

    if not args.model:
        print("Error: pass --model or set MODEL_VERIFIER_MODEL")
        sys.exit(1)
    if not args.api_key:
        print("Error: pass --api-key or set MODEL_VERIFIER_API_KEY / OPENAI_API_KEY")
        sys.exit(1)

    extra_body = json.loads(args.extra_body) if args.extra_body else None
    modes = [False, True] if args.all else [args.thinking]

    all_passed = True
    for thinking in modes:
        if not run_verification(
            args.base_url,
            args.api_key,
            args.model,
            thinking,
            args.think_mode,
            args.reasoning_effort if thinking else None,
            extra_body,
            args.require_reasoning_content,
            args.sampling_policy,
        ):
            all_passed = False

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
