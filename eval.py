import argparse
import json

from inspect_ai import eval

from aime2025 import aime2025
from mmmu_pro_vision import mmmu_pro_10c
from ocr_bench import ocrbench

import model_verifier_api  # noqa: F401 - registers verifier model API

BENCHMARKS = {
    "ocrbench": ocrbench,
    "mmmu": mmmu_pro_10c,
    "aime2025": aime2025,
}

# Default configs per benchmark (max_connections, epochs)
BENCH_CONFIGS = {
    "ocrbench": {"max_connections": 100, "epochs": 1},
    "mmmu": {"max_connections": 100, "epochs": 1},
    "aime2025": {"max_connections": 100, "epochs": 32},
}


def get_extra_body(
    thinking: bool,
    mode: str,
    reasoning_effort: str | None = None,
    extra_body: dict | None = None,
) -> dict:
    """Build provider-specific OpenAI-compatible request extensions."""
    body = {}
    if mode == "none":
        pass
    elif mode == "chat-template":
        # Open-source inference frameworks (vLLM, SGLang, KTransformers, etc.)
        body["chat_template_kwargs"] = {"thinking": thinking}
    elif mode == "thinking-param":
        body["thinking"] = {"type": "enabled" if thinking else "disabled"}

    if thinking and reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if extra_body:
        body.update(extra_body)

    return body


def run_eval(
    bench_name: str,
    model: str,
    max_tokens: int,
    thinking: bool,
    think_mode: str,
    client_timeout: int,
    reasoning_effort: str | None,
    extra_body_override: dict | None,
    stream: bool = False,
    temperature: float | None = None,
    top_p: float | None = None,
    **overrides,
):
    """Run a single benchmark evaluation."""
    task = BENCHMARKS[bench_name]
    config = BENCH_CONFIGS[bench_name]

    max_connections = overrides.get("max_connections", config["max_connections"])
    epochs = overrides.get("epochs", config["epochs"])

    extra_body = get_extra_body(thinking, think_mode, reasoning_effort, extra_body_override)

    print(f"\n{'='*60}")
    print(f"Running: {bench_name} | thinking={thinking} | mode={think_mode}")
    print(f"Model: {model}")
    print(f"max_tokens={max_tokens}, max_connections={max_connections}, epochs={epochs}")
    print(f"temperature={temperature}, top_p={top_p}, reasoning_effort={reasoning_effort}")
    print(f"stream={stream}, extra_body={extra_body}")
    print(f"{'='*60}\n")

    eval(
        [task],
        [model],
        max_tokens=max_tokens,
        max_connections=max_connections,
        epochs=epochs,
        extra_body=extra_body,
        retry_on_error=3,
        continue_on_error=True,
        fail_on_error=True,
        temperature=temperature,
        top_p=top_p,
        model_args={
            "stream": stream,
            "max_retries": 0,
            "timeout": client_timeout,
        },
    )


def main():
    parser = argparse.ArgumentParser(
        description="General model benchmark evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "bench",
        nargs="?",
        choices=list(BENCHMARKS.keys()),
        default="ocrbench",
        help="Benchmark to run (default: ocrbench)",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Inspect model identifier (e.g., verifier/<model-id>)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        required=True,
        help="Max output tokens (see README for recommended values per benchmark)",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable thinking mode (requires --think-mode for hybrid models)",
    )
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
        "--extra-body",
        help="JSON object merged into extra_body for vendor routing or provider-specific params",
    )
    parser.add_argument(
        "--max-connections",
        type=int,
        help="Max concurrent connections",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Number of sampling epochs",
    )
    parser.add_argument(
        "--client-timeout",
        type=int,
        default=86400,
        help="HTTP request timeout in seconds (default: 86400)",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Enable streaming (keeps connection alive for long inference)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        help="Top-p sampling (default: 0.95)",
    )

    args = parser.parse_args()

    overrides = {}
    if args.max_connections is not None:
        overrides["max_connections"] = args.max_connections
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    extra_body_override = json.loads(args.extra_body) if args.extra_body else None

    run_eval(
        args.bench,
        args.model,
        args.max_tokens,
        args.thinking,
        args.think_mode,
        args.client_timeout,
        args.reasoning_effort if args.thinking else None,
        extra_body_override,
        args.stream,
        args.temperature,
        args.top_p,
        **overrides,
    )


if __name__ == "__main__":
    main()
