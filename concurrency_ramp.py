#!/usr/bin/env python3
"""Run an OpenAI-compatible chat completions concurrency ramp.

Defaults come from MODEL_VERIFIER_BASE_URL and MODEL_VERIFIER_MODEL when set,
but the script is model/server agnostic:

  python3 concurrency_ramp.py \
    --base "${MODEL_VERIFIER_BASE_URL%/v1}" \
    --model "$MODEL_VERIFIER_MODEL" \
    --concurrencies 1 2 4 8 16 32 64 128 \
    --out logs/concurrency-ramp.json

For each concurrency level the script:
  - sends N streaming /v1/chat/completions requests
  - records TTFT, total latency, prompt tokens, output tokens, cached tokens
  - prints an ASCII summary table
  - writes raw JSON results for later comparison
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

BASE_DEFAULT = (
    os.environ.get("MODEL_VERIFIER_BASE_URL", "http://localhost:8000")
    .rstrip("/")
    .removesuffix("/v1")
)
MODEL_DEFAULT = os.environ.get("MODEL_VERIFIER_MODEL", "model-id")
API_KEY_DEFAULT = os.environ.get("MODEL_VERIFIER_API_KEY") or os.environ.get("OPENAI_API_KEY")

SHARED_PREFIX = (
    "You are a senior software engineer at a real estate data company. The codebase is a Next.js 16 "
    "App Router app with TypeScript, Tailwind, and Drizzle ORM on Postgres. The team uses Bun for "
    "scripts and pnpm for app dependencies. Below is the team's coding conventions document and "
    "selected files from the codebase. Use them as authoritative context for the user's question.\n\n"
    "## Coding conventions\n"
    "- Use functional React components and hooks. No class components.\n"
    "- Use Drizzle ORM types directly, do not duplicate as Zod schemas unless the table is mutated by user input.\n"
    "- All API routes live in app/api/<resource>/route.ts. Use route handlers, not pages/api.\n"
    "- Server actions are preferred over API routes for internal mutations.\n"
    "- Tailwind classes are sorted by the official prettier-plugin-tailwindcss order.\n"
    "- Test files are colocated as foo.test.ts next to foo.ts.\n"
    "- Migrations live in drizzle/. Never edit a migration after it has been applied to prod.\n\n"
    "## drizzle/schema.ts (selected)\n"
    "```\n"
    "export const contacts = pgTable('contacts', {\n"
    "  id: uuid('id').defaultRandom().primaryKey(),\n"
    "  name: text('name').notNull(),\n"
    "  email: text('email').unique(),\n"
    "  linkedinUrl: text('linkedin_url'),\n"
    "  priority: integer('priority').notNull().default(0),\n"
    "  status: text('status').notNull().default('new'),\n"
    "  notes: text('notes'),\n"
    "  draftEmail: text('draft_email'),\n"
    "  draftLinkedin: text('draft_linkedin'),\n"
    "  rationale: text('rationale'),\n"
    "  lastContactAt: timestamp('last_contact_at'),\n"
    "  createdAt: timestamp('created_at').notNull().defaultNow(),\n"
    "  updatedAt: timestamp('updated_at').notNull().defaultNow(),\n"
    "  archivedAt: timestamp('archived_at'),\n"
    "});\n"
    "export const touches = pgTable('touches', {\n"
    "  id: uuid('id').defaultRandom().primaryKey(),\n"
    "  contactId: uuid('contact_id').notNull().references(() => contacts.id),\n"
    "  kind: text('kind').notNull(),\n"
    "  occurredAt: timestamp('occurred_at').notNull().defaultNow(),\n"
    "  payload: jsonb('payload'),\n"
    "});\n"
    "```\n\n"
    "## app/api/crm/contacts/route.ts (selected)\n"
    "```\n"
    "export async function GET(req: Request) {\n"
    "  const url = new URL(req.url);\n"
    "  const q = url.searchParams.get('q');\n"
    "  const status = url.searchParams.get('status');\n"
    "  const minPriority = Number(url.searchParams.get('minPriority') ?? 0);\n"
    "  const overdue = url.searchParams.get('overdue') === 'true';\n"
    "  const sort = url.searchParams.get('sort') ?? 'priority';\n"
    "  const dir = url.searchParams.get('dir') === 'asc' ? asc : desc;\n"
    "  const includeArchived = url.searchParams.get('includeArchived') === 'true';\n"
    "  let where = and(\n"
    "    minPriority ? gte(contacts.priority, minPriority) : undefined,\n"
    "    status ? eq(contacts.status, status) : undefined,\n"
    "    overdue ? lt(contacts.lastContactAt, sql`now() - interval '10 days'`) : undefined,\n"
    "    includeArchived ? undefined : isNull(contacts.archivedAt),\n"
    "    q ? or(ilike(contacts.name, `%${q}%`), ilike(contacts.email, `%${q}%`), ilike(contacts.linkedinUrl, `%${q}%`)) : undefined,\n"
    "  );\n"
    "  const rows = await db.select().from(contacts).where(where).orderBy(dir(contacts[sort]));\n"
    "  return Response.json(rows);\n"
    "}\n"
    "```\n\n"
    "Now answer the user's question. Cite specific files or schema lines from above. "
    "Keep code samples runnable and concise.\n\n"
)

QUERIES = [
    "Add a soft-delete endpoint for contacts that sets archived_at to now() and write a test for it.",
    "Refactor the GET handler to use Drizzle's query builder API instead of select().from(). Show the full new file.",
    "How would I add a tags text[] column to contacts with a migration, then expose it through the API as a filter?",
    "Write a server action that bulk-updates contact priorities given a list of {id, priority} and rolls back on any validation error.",
    "Audit the current GET handler for SQL injection vulnerabilities through the sort query param. Fix any issues.",
    "Add full-text search across name, email, and notes using Postgres tsvector. Include the migration and query handler.",
    "Write a script under scripts/crm/dedupe-contacts.ts that finds contacts with identical lower(email) and merges touches into the oldest one.",
    "Convert the touches table to use a partitioned schema by month. Include migration and read-path changes.",
]


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile; returns 0.0 for empty lists."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = math.ceil((pct / 100.0) * len(ordered))
    return ordered[min(max(rank - 1, 0), len(ordered) - 1)]


def default_out_path(model: str) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    safe_model = "".join(ch if ch.isalnum() else "_" for ch in model).strip("_").lower()
    return Path("logs") / f"{stamp}_{safe_model}_concurrency_ramp.json"


def build_prompt(i: int, prompt_file_text: str | None) -> str:
    if prompt_file_text is not None:
        return prompt_file_text
    return SHARED_PREFIX + QUERIES[i % len(QUERIES)]


async def one_request(
    client: httpx.AsyncClient,
    *,
    base: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    timeout: float,
    api_key: str | None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    first_chunk_t: float | None = None
    completion_tokens = 0
    prompt_tokens = 0
    cached_tokens = 0
    chunks = 0
    output_chars = 0

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"

    try:
        async with client.stream(
            "POST",
            f"{base.rstrip('/')}/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=timeout,
        ) as r:
            if r.status_code >= 400:
                body = await r.aread()
                return {
                    "ok": False,
                    "status_code": r.status_code,
                    "error": body.decode("utf-8", errors="replace")[:1000],
                    "ttft_s": None,
                    "total_s": time.perf_counter() - t0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                    "chunks": 0,
                    "output_chars": 0,
                }

            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    continue
                if first_chunk_t is None:
                    first_chunk_t = time.perf_counter()
                chunks += 1

                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue

                usage = obj.get("usage")
                if usage:
                    completion_tokens = usage.get("completion_tokens", completion_tokens)
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    details = usage.get("prompt_tokens_details") or {}
                    cached_tokens = details.get("cached_tokens", cached_tokens)

                for choice in obj.get("choices", []):
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    if content:
                        output_chars += len(content)

        return {
            "ok": True,
            "status_code": 200,
            "error": None,
            "ttft_s": (first_chunk_t - t0) if first_chunk_t else None,
            "total_s": time.perf_counter() - t0,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cached_tokens": cached_tokens,
            "chunks": chunks,
            "output_chars": output_chars,
        }
    except Exception as exc:  # noqa: BLE001 - benchmark should record failures.
        return {
            "ok": False,
            "status_code": None,
            "error": repr(exc),
            "ttft_s": None,
            "total_s": time.perf_counter() - t0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "chunks": chunks,
            "output_chars": output_chars,
        }


async def warmup(
    client: httpx.AsyncClient,
    *,
    base: str,
    model: str,
    prompt_file_text: str | None,
    max_tokens: int,
    temperature: float,
    timeout: float,
    api_key: str | None,
    warmup_requests: int,
) -> None:
    if warmup_requests <= 0:
        return
    print(f"Warming up with {warmup_requests} request(s)...")
    for i in range(warmup_requests):
        result = await one_request(
            client,
            base=base,
            model=model,
            prompt=build_prompt(i, prompt_file_text),
            max_tokens=min(max_tokens, 16),
            temperature=temperature,
            timeout=timeout,
            api_key=api_key,
        )
        status = "ok" if result["ok"] else f"error={result['error']}"
        ttft = result["ttft_s"] * 1000 if result["ttft_s"] is not None else 0.0
        print(f"  warmup {i + 1}: {status} TTFT={ttft:.0f}ms out={result['completion_tokens']}tok")


async def run_level(
    client: httpx.AsyncClient,
    *,
    base: str,
    model: str,
    concurrency: int,
    n_requests: int,
    prompt_file_text: str | None,
    max_tokens: int,
    temperature: float,
    timeout: float,
    api_key: str | None,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)

    async def go(i: int) -> dict[str, Any]:
        async with sem:
            return await one_request(
                client,
                base=base,
                model=model,
                prompt=build_prompt(i, prompt_file_text),
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=timeout,
                api_key=api_key,
            )

    print(f"\n[concurrency={concurrency}] requests={n_requests} max_tokens={max_tokens}")
    t0 = time.perf_counter()
    results = await asyncio.gather(*[go(i) for i in range(n_requests)])
    wall_s = time.perf_counter() - t0

    ok_results = [r for r in results if r["ok"]]
    errors = [r for r in results if not r["ok"]]
    ttfts = [r["ttft_s"] for r in ok_results if r["ttft_s"] is not None]
    totals = [r["total_s"] for r in ok_results]

    prompt_tokens = sum(r["prompt_tokens"] for r in ok_results)
    output_tokens = sum(r["completion_tokens"] for r in ok_results)
    cached_tokens = sum(r["cached_tokens"] for r in ok_results)
    output_tps = output_tokens / wall_s if wall_s > 0 else 0.0
    prompt_tps = prompt_tokens / wall_s if wall_s > 0 else 0.0
    req_s = len(ok_results) / wall_s if wall_s > 0 else 0.0

    summary = {
        "concurrency": concurrency,
        "n": n_requests,
        "ok": len(ok_results),
        "errors": len(errors),
        "wall_s": wall_s,
        "req_s": req_s,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": cached_tokens,
        "cache_hit_pct": (cached_tokens / prompt_tokens * 100.0) if prompt_tokens else 0.0,
        "prompt_tps": prompt_tps,
        "output_tps": output_tps,
        "output_tps_per_stream": output_tps / concurrency if concurrency else 0.0,
        "ttft_p50_ms": percentile(ttfts, 50) * 1000.0,
        "ttft_p95_ms": percentile(ttfts, 95) * 1000.0,
        "ttft_p99_ms": percentile(ttfts, 99) * 1000.0,
        "latency_p50_ms": percentile(totals, 50) * 1000.0,
        "latency_p95_ms": percentile(totals, 95) * 1000.0,
        "latency_p99_ms": percentile(totals, 99) * 1000.0,
    }

    if totals:
        summary["latency_mean_ms"] = statistics.mean(totals) * 1000.0
    else:
        summary["latency_mean_ms"] = 0.0

    print(
        "  "
        f"ok={summary['ok']}/{n_requests} "
        f"wall={wall_s:.2f}s "
        f"out={output_tokens}tok "
        f"agg={output_tps:.1f}tok/s "
        f"per_stream={summary['output_tps_per_stream']:.1f}tok/s "
        f"TTFT p50={summary['ttft_p50_ms']:.0f}ms "
        f"p95={summary['ttft_p95_ms']:.0f}ms"
    )

    if errors:
        first_error = errors[0].get("error")
        print(f"  errors={len(errors)} first_error={first_error}")

    return {"summary": summary, "requests": results}


def format_table(levels: list[dict[str, Any]]) -> str:
    rows = []
    for level in levels:
        s = level["summary"]
        rows.append(
            [
                str(s["concurrency"]),
                str(s["n"]),
                str(s["ok"]),
                str(s["errors"]),
                f"{s['wall_s']:.2f}s",
                f"{s['req_s']:.2f}",
                f"{s['output_tps']:.1f}",
                f"{s['output_tps_per_stream']:.1f}",
                f"{s['ttft_p50_ms']:.0f}ms",
                f"{s['ttft_p95_ms']:.0f}ms",
                f"{s['latency_p95_ms']:.0f}ms",
            ]
        )

    headers = [
        "Conc",
        "Req",
        "OK",
        "Err",
        "Wall",
        "Req/s",
        "Agg tok/s",
        "Tok/s/stream",
        "TTFT p50",
        "TTFT p95",
        "Lat p95",
    ]
    widths = [len(h) for h in headers]
    for row in rows:
        widths = [max(w, len(cell)) for w, cell in zip(widths, row)]

    def fmt(row: list[str]) -> str:
        return " | ".join(cell.rjust(width) for cell, width in zip(row, widths))

    sep = "-|-".join("-" * width for width in widths)
    return "\n".join([fmt(headers), sep, *[fmt(row) for row in rows]])


async def main(args: argparse.Namespace) -> None:
    prompt_file_text = Path(args.prompt_file).read_text() if args.prompt_file else None
    out_path = Path(args.out) if args.out else default_out_path(args.model)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.requests_per_level is not None and args.requests_per_level < max(args.concurrencies):
        print("warning: --requests-per-level is lower than at least one concurrency; some streams will not be used")

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "base": args.base,
        "model": args.model,
        "concurrencies": args.concurrencies,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "timeout_s": args.timeout,
        "warmup_requests": args.warmup_requests,
        "requests_per_level": args.requests_per_level,
        "requests_multiplier": args.requests_multiplier,
        "min_requests": args.min_requests,
        "prompt_file": args.prompt_file,
        "auth": "bearer" if args.api_key else "none",
    }

    levels: list[dict[str, Any]] = []
    async with httpx.AsyncClient() as client:
        await warmup(
            client,
            base=args.base,
            model=args.model,
            prompt_file_text=prompt_file_text,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
            api_key=args.api_key,
            warmup_requests=args.warmup_requests,
        )

        for idx, concurrency in enumerate(args.concurrencies):
            n_requests = args.requests_per_level
            if n_requests is None:
                n_requests = max(args.min_requests, concurrency * args.requests_multiplier)

            level = await run_level(
                client,
                base=args.base,
                model=args.model,
                concurrency=concurrency,
                n_requests=n_requests,
                prompt_file_text=prompt_file_text,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
                api_key=args.api_key,
            )
            levels.append(level)

            partial = {"metadata": metadata, "levels": levels}
            out_path.write_text(json.dumps(partial, indent=2))

            if idx < len(args.concurrencies) - 1 and args.cooldown > 0:
                await asyncio.sleep(args.cooldown)

    table = format_table(levels)
    print("\n=== Summary ===")
    print(table)
    print(f"\nWrote {out_path}")

    md_path = Path(args.markdown_out) if args.markdown_out else None
    if md_path:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(
            "# Concurrency Ramp\n\n"
            f"- Endpoint: `{args.base}`\n"
            f"- Model: `{args.model}`\n"
            f"- Max tokens: `{args.max_tokens}`\n"
            f"- Temperature: `{args.temperature}`\n\n"
            "```text\n"
            f"{table}\n"
            "```\n"
        )
        print(f"Wrote {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a concurrency ramp against an OpenAI-compatible chat endpoint.")
    parser.add_argument("--base", default=BASE_DEFAULT, help="Base URL without /v1, e.g. http://host:port")
    parser.add_argument("--model", default=MODEL_DEFAULT)
    parser.add_argument("--api-key", default=API_KEY_DEFAULT, help="Bearer token; defaults to MODEL_VERIFIER_API_KEY or OPENAI_API_KEY")
    parser.add_argument("--concurrencies", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64, 128])
    parser.add_argument("--requests-per-level", type=int, default=None, help="Exact requests per concurrency level")
    parser.add_argument("--requests-multiplier", type=int, default=2, help="Requests per level = max(min_requests, concurrency * multiplier)")
    parser.add_argument("--min-requests", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--warmup-requests", type=int, default=2)
    parser.add_argument("--cooldown", type=float, default=2.0, help="Seconds to sleep between ramp levels")
    parser.add_argument("--prompt-file", default=None, help="Use this prompt for every request instead of the built-in workload")
    parser.add_argument("--out", default=None, help="JSON output path; defaults to logs/<timestamp>_<model>_concurrency_ramp.json")
    parser.add_argument("--markdown-out", default=None, help="Optional markdown summary output path")
    asyncio.run(main(parser.parse_args()))
