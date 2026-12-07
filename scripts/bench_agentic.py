"""Multi-turn agentic serving benchmark against an OpenAI-compatible server.

    pixi run python scripts/bench_agentic.py --label new --clients 1 --conversations 4
    pixi run python scripts/bench_agentic.py --label qwen4 --model qwen4 \
        --tokenizer Qwen/Qwen4-35B-A3B --trust-remote-code

Every conversation starts with the same system prompt, standing in for an
agent's instructions and tool definitions, then alternates user or tool-result
messages with assistant turns. Each turn sends the whole history, as agents
do, so prefix caching decides most of the time to first token. Assistant turns
have a fixed length (ignore_eos) and their text is fed back, so both servers
see the same context lengths. `--clients` conversations run at once.

Writes one JSON with every request's context length, TTFT, TPOT and gaps.
"""

import argparse
import asyncio
import itertools
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import aiohttp
from transformers import AutoTokenizer

WORDS: list[str] = []


def make_text(rng: random.Random, n: int) -> str:
    """About n tokens of plain words."""
    words: list[str] = []
    while len(words) < n:
        words.append(rng.choice(WORDS))
    return " ".join(words)


async def turn(
    session: aiohttp.ClientSession,
    url: str,
    args: argparse.Namespace,
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    body = {
        "model": args.model,
        "messages": messages,
        "max_tokens": args.output_tokens,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if args.temperature is not None:
        body["temperature"] = args.temperature
    start = time.perf_counter()
    times: list[float] = []
    text: list[str] = []
    usage: dict[str, Any] = {}
    async with session.post(url, json=body) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                piece = choice.get("delta", {}).get("content")
                if piece:
                    times.append(time.perf_counter())
                    text.append(piece)
    end = time.perf_counter()
    tokens = usage.get("completion_tokens", len(times))
    ttft = times[0] - start if times else float("nan")
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        ),
        "output_tokens": tokens,
        "ttft": ttft,
        "tpot": (end - times[0]) / max(tokens - 1, 1) if times else float("nan"),
        "latency": end - start,
        "gaps": [b - a for a, b in itertools.pairwise(times)],
        "text": "".join(text),
    }


async def conversation(
    session: aiohttp.ClientSession,
    url: str,
    args: argparse.Namespace,
    system: str,
    index: int,
) -> list[dict[str, Any]]:
    rng = random.Random(args.seed * 1000 + index)
    messages = [{"role": "system", "content": system}]
    out = []
    for t in range(args.turns):
        n = rng.randint(args.message_min, args.message_max)
        messages.append({"role": "user", "content": make_text(rng, n)})
        result = await turn(session, url, args, messages)
        result.update(conversation=index, turn=t)
        messages.append({"role": "assistant", "content": result.pop("text")})
        out.append(result)
    return out


async def run(args: argparse.Namespace) -> list[dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=args.trust_remote_code
    )
    pieces: dict[str, int] = tokenizer.get_vocab()  # pyrefly: ignore[missing-attribute]
    # SentencePiece uses ▁ for a leading space. Byte-level BPE uses Ġ and
    # byte-escapes non-ASCII text, so only its ASCII spellings are plain words.
    vocab = [
        w
        for w in pieces
        if w[1:].isalpha()
        and (w.startswith("▁") or (w.startswith("Ġ") and w[1:].isascii()))
    ]
    if not vocab:
        raise ValueError(
            f"No space-prefixed words found in tokenizer {args.tokenizer!r}"
        )
    WORDS.extend(sorted(w[1:].lower() for w in vocab)[:5000])
    system = make_text(random.Random(args.seed), args.system_tokens)
    url = args.base_url.rstrip("/") + "/v1/chat/completions"
    timeout = aiohttp.ClientTimeout(total=None)
    queue = list(range(args.conversations))
    results: list[dict[str, Any]] = []
    async with aiohttp.ClientSession(timeout=timeout) as session:

        async def client() -> None:
            while queue:
                index = queue.pop(0)
                results.extend(await conversation(session, url, args, system, index))

        await asyncio.gather(*(client() for _ in range(args.clients)))
    return results


def summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    def stats(key: str, skip_first: bool = False) -> dict[str, float]:
        values = [r[key] for r in results if not (skip_first and r["turn"] == 0)]
        values.sort()
        return {
            "mean": statistics.fmean(values),
            "p50": values[len(values) // 2],
            "p90": values[int(len(values) * 0.9)],
        }

    gaps = sorted(g for r in results for g in r["gaps"])
    return {
        "requests": len(results),
        "ttft": stats("ttft"),
        "ttft_later_turns": stats("ttft", skip_first=True),
        "tpot": stats("tpot"),
        "itl_p99": gaps[int(len(gaps) * 0.99)] if gaps else None,
        "mean_prompt_tokens": statistics.fmean(
            r["prompt_tokens"] or 0 for r in results
        ),
        "output_tokens": sum(r["output_tokens"] for r in results),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--label", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="gemma4")
    p.add_argument(
        "--tokenizer", default="google/gemma-4-26B-A4B-it-qat-q4_0-unquantized"
    )
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--clients", type=int, default=1)
    p.add_argument("--conversations", type=int, default=4)
    p.add_argument("--turns", type=int, default=8)
    p.add_argument("--system-tokens", type=int, default=4096)
    p.add_argument("--message-min", type=int, default=128)
    p.add_argument("--message-max", type=int, default=1024)
    p.add_argument("--output-tokens", type=int, default=128)
    p.add_argument(
        "--temperature", type=float, default=0.0, help="omit for server defaults"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("artifacts/agentic"))
    args = p.parse_args()
    start = time.perf_counter()
    results = asyncio.run(run(args))
    wall = time.perf_counter() - start
    report: dict[str, Any] = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "wall_s": wall,
    }
    report["summary"] = summary(results)
    report["requests"] = results
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.label}-c{args.clients}-s{args.seed}.json"
    path.write_text(json.dumps(report, indent=1), newline="\n")
    print(json.dumps(report["summary"], indent=1))
    print(f"wall {wall:.1f} s -> {path}")


if __name__ == "__main__":
    main()
