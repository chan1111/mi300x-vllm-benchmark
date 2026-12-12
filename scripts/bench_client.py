#!/usr/bin/env python3
"""Streaming benchmark client for a vLLM OpenAI-compatible server.

Stdlib only, so it runs inside any ROCm/vLLM container without pip installs.
Measures per-request TTFT, TPOT, end-to-end latency and token counts, and
writes one CSV row per request plus a JSON summary.

Prompt length is controlled approximately: the prompt is built from a
repeated sentence, and the *actual* prompt token count reported by the
server (usage.prompt_tokens) is recorded in the CSV. Always report the
recorded count, not the target.
"""

import argparse
import csv
import json
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_SENTENCE = (
    "The quick brown fox jumps over the lazy dog near the river bank "
    "while engineers measure inference latency and throughput carefully. "
)


def build_prompt(target_tokens: int, shared_prefix: bool, request_id: int) -> str:
    """Build a prompt of roughly target_tokens tokens.

    The sentence above is ~24 tokens for most tokenizers. With
    shared_prefix=True every request starts with the identical long prefix
    (for prefix-caching experiments); otherwise a unique marker is inserted
    near the start so prefixes do not match.
    """
    repeats = max(1, round(target_tokens / 24))
    body = BASE_SENTENCE * repeats
    if shared_prefix:
        return body + f"\nQuestion {request_id}: Summarize the passage above in detail."
    return f"Request {request_id} unique marker {request_id * 7919}. " + body + (
        "\nSummarize the passage above in detail."
    )


def run_request(base_url: str, model: str, prompt: str, max_tokens: int,
                request_id: int, timeout: float) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    first_token_at = None
    chunks = 0
    usage = {}
    error = ""
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    if delta.get("content"):
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        chunks += 1
    except Exception as exc:  # recorded, not hidden
        error = f"{type(exc).__name__}: {exc}"
    end = time.perf_counter()

    latency = end - start
    ttft = (first_token_at - start) if first_token_at else None
    output_tokens = usage.get("completion_tokens") or chunks or 0
    tpot = None
    if ttft is not None and output_tokens > 1:
        tpot = (latency - ttft) / (output_tokens - 1)
    return {
        "request_id": request_id,
        "error": error,
        "prompt_tokens": usage.get("prompt_tokens", ""),
        "output_tokens": output_tokens,
        "ttft_s": round(ttft, 4) if ttft is not None else "",
        "tpot_s": round(tpot, 5) if tpot is not None else "",
        "latency_s": round(latency, 4),
    }


def percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def summarize(rows, wall_s, meta):
    ok = [r for r in rows if not r["error"]]
    ttfts = [r["ttft_s"] for r in ok if r["ttft_s"] != ""]
    tpots = [r["tpot_s"] for r in ok if r["tpot_s"] != ""]
    latencies = [r["latency_s"] for r in ok]
    out_tokens = sum(r["output_tokens"] for r in ok)
    prompt_tokens = sum(r["prompt_tokens"] for r in ok if isinstance(r["prompt_tokens"], int))
    return {
        **meta,
        "requests": len(rows),
        "errors": len(rows) - len(ok),
        "wall_time_s": round(wall_s, 3),
        "prompt_tokens_total": prompt_tokens,
        "output_tokens_total": out_tokens,
        "output_tokens_per_s": round(out_tokens / wall_s, 2) if wall_s else None,
        "total_tokens_per_s": round((prompt_tokens + out_tokens) / wall_s, 2) if wall_s else None,
        "ttft_p50_s": percentile(ttfts, 50),
        "ttft_p95_s": percentile(ttfts, 95),
        "tpot_p50_s": percentile(tpots, 50),
        "tpot_p95_s": percentile(tpots, 95),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "mean_ttft_s": round(statistics.mean(ttfts), 4) if ttfts else None,
        "mean_tpot_s": round(statistics.mean(tpots), 5) if tpots else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", required=True, help="Model name as served by vLLM")
    parser.add_argument("--label", required=True, help="Experiment label, e.g. bf16-c16")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--num-requests", type=int, default=8)
    parser.add_argument("--input-tokens", type=int, default=512,
                        help="Approximate prompt length in tokens")
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--shared-prefix", action="store_true",
                        help="All requests share an identical long prefix")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--out-dir", default="results/phase-a-raw")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.warmup):
        run_request(args.base_url, args.model,
                    build_prompt(128, False, -1 - i), 32, -1 - i, args.timeout)
    print(f"[{args.label}] warmup done, running {args.num_requests} requests "
          f"at concurrency {args.concurrency}", flush=True)

    prompts = [build_prompt(args.input_tokens, args.shared_prefix, i)
               for i in range(args.num_requests)]
    wall_start = time.perf_counter()
    rows = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(run_request, args.base_url, args.model, prompt,
                               args.output_tokens, i, args.timeout)
                   for i, prompt in enumerate(prompts)]
        for fut in as_completed(futures):
            rows.append(fut.result())
    wall_s = time.perf_counter() - wall_start
    rows.sort(key=lambda r: r["request_id"])

    meta = {
        "label": args.label,
        "model": args.model,
        "concurrency": args.concurrency,
        "target_input_tokens": args.input_tokens,
        "target_output_tokens": args.output_tokens,
        "shared_prefix": args.shared_prefix,
    }
    summary = summarize(rows, wall_s, meta)

    csv_path = out_dir / f"{args.label}.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path = out_dir / f"{args.label}.summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))
    print(f"[{args.label}] wrote {csv_path} and {json_path}")
    if summary["errors"]:
        print(f"WARNING: {summary['errors']} request(s) errored; see CSV.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
