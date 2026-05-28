# Model Verifier

General OpenAI-compatible model and vendor verification tooling.

This project helps model users and infrastructure providers verify that an API endpoint behaves correctly before trusting benchmark results. It includes lightweight preflight probes, a tool-call smoke test, and `inspect-ai` benchmark runners.

This repo is derived from [MoonshotAI/Kimi-Vendor-Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier), which was released with the [Kimi Vendor Verifier](https://www.kimi.com/blog/kimi-vendor-verifier) announcement. The original MIT license is retained.

## Supported Checks

| Check | Purpose |
| --- | --- |
| `verify_params.py` | Small request probes for base compatibility, thinking toggles, reasoning output, and sampling parameter behavior |
| `tool_calls_verify.py` | Tool-call trigger, JSON argument, multi-turn replay, and final-answer smoke test |
| `concurrency_ramp.py` | OpenAI-compatible streaming throughput ramp across concurrency levels |
| `eval.py aime2025` | Text reasoning benchmark using AIME 2025 |
| `eval.py mmmu` | Vision multiple-choice benchmark using MMMU Pro |
| `eval.py ocrbench` | Vision OCR benchmark using OCRBench |

Vision benchmarks require an endpoint that accepts OpenAI-style image inputs. Text-only models should start with `verify_params.py`, `tool_calls_verify.py`, and `aime2025`.

## Setup

```bash
uv sync && uv pip install -e .
cp .env.example .env
```

Configure either generic env vars:

```bash
export MODEL_VERIFIER_API_KEY="your-api-key"
export MODEL_VERIFIER_BASE_URL="https://api.example.com/v1"
export MODEL_VERIFIER_MODEL="your-model-id"
```

Or use OpenAI-compatible fallbacks:

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.example.com/v1"
```

## Preflight

Run direct API probes with a raw model ID:

```bash
uv run python verify_params.py --model "$MODEL_VERIFIER_MODEL"
```

Probe both non-thinking and thinking modes:

```bash
uv run python verify_params.py \
  --model "$MODEL_VERIFIER_MODEL" \
  --all \
  --think-mode thinking-param \
  --reasoning-effort high \
  --sampling-policy report
```

Run the tool-call smoke test:

```bash
uv run python tool_calls_verify.py --model "$MODEL_VERIFIER_MODEL"
```

Run a streaming throughput ramp:

```bash
uv run python concurrency_ramp.py \
  --base "${MODEL_VERIFIER_BASE_URL%/v1}" \
  --model "$MODEL_VERIFIER_MODEL" \
  --concurrencies 1 2 4 8 16 32 64 128 \
  --out logs/concurrency-ramp.json \
  --markdown-out logs/concurrency-ramp.md
```

For endpoints that return `reasoning_content` and require it to be replayed in tool-call conversations:

```bash
uv run python tool_calls_verify.py \
  --model "$MODEL_VERIFIER_MODEL" \
  --thinking \
  --think-mode thinking-param \
  --reasoning-effort high \
  --require-reasoning-content
```

## Thinking Modes

| Mode | Request extension |
| --- | --- |
| `none` | No thinking toggle |
| `thinking-param` | `{"thinking": {"type": "enabled"}}` or `disabled` |
| `chat-template` | `{"chat_template_kwargs": {"thinking": true}}` or `false` |

Use `--extra-body` to add vendor routing or provider-specific fields:

```bash
uv run python verify_params.py \
  --model "$MODEL_VERIFIER_MODEL" \
  --extra-body '{"provider":{"only":["example-vendor"]}}'
```

## Benchmark Runs

Benchmark runs use the `inspect-ai` provider name `verifier`. Pass the model as `verifier/<raw-model-id>`.

```bash
uv run python eval.py aime2025 \
  --model "verifier/$MODEL_VERIFIER_MODEL" \
  --max-tokens 16384 \
  --stream \
  --epochs 1
```

Thinking-mode example:

```bash
uv run python eval.py aime2025 \
  --model "verifier/$MODEL_VERIFIER_MODEL" \
  --thinking \
  --think-mode thinking-param \
  --reasoning-effort high \
  --max-tokens 65536 \
  --stream \
  --epochs 1
```

Vision examples:

```bash
uv run python eval.py ocrbench \
  --model "verifier/$MODEL_VERIFIER_MODEL" \
  --max-tokens 8192 \
  --stream

uv run python eval.py mmmu \
  --model "verifier/$MODEL_VERIFIER_MODEL" \
  --max-tokens 16384 \
  --stream
```

## Recommended Starting Points

| Scenario | Command |
| --- | --- |
| Unknown endpoint | `verify_params.py --sampling-policy report` |
| Tool-capable endpoint | `tool_calls_verify.py` |
| Throughput/latency check | `concurrency_ramp.py --concurrencies 1 2 4 8 16 32 64` |
| Text-only benchmark | `eval.py aime2025 --epochs 1` |
| Vision-capable endpoint | `eval.py ocrbench` before `eval.py mmmu` |
| Long reasoning run | Add `--stream`, lower `--max-connections`, and increase server/proxy timeouts |

## Sampling Policy

`verify_params.py` can report or enforce behavior for `temperature`, `top_p`, `presence_penalty`, and `frequency_penalty` probes:

| Policy | Behavior |
| --- | --- |
| `report` | Print whether each parameter is accepted or rejected without failing |
| `accept` | Fail if a sampled parameter is rejected |
| `reject` | Fail if a sampled parameter is accepted |
| `skip` | Do not run sampling probes |

## Results

```bash
uv run inspect view
uv run inspect eval-retry logs/<log-file>.eval
```

Logs are written to `logs/`.

## Project Structure

```text
├── eval.py                 # Main inspect-ai benchmark CLI
├── verify_params.py        # Direct API compatibility probes
├── tool_calls_verify.py    # Tool-call smoke test
├── concurrency_ramp.py     # Streaming throughput/concurrency ramp
├── model_verifier_api.py   # OpenAI-compatible inspect-ai provider
├── aime2025.py             # AIME 2025 benchmark
├── mmmu_pro_vision.py      # MMMU Pro Vision benchmark
├── ocr_bench.py            # OCRBench benchmark
└── pyproject.toml
```

## License

MIT. See [LICENSE](LICENSE).
