# Performance

Gemma 4 26B-A4B on an N300d, served by tt-models through this package, vLLM d865a269 and the Rust frontend, against the old tt-models plugin with the Python frontend. The full setup, per-run data and the agentic noise analysis are in tt-models' [2026-12-05 backend record](https://github.com/Stanley5249/tt-models/blob/feat/vllm-tenstorrent/docs/experiments/2026-12-05-vllm-tenstorrent-backend.md).

## Result

The new backend matches the old one. Mean of three runs per point, greedy unless marked:

| Point | TTFT old | TTFT new | TPOT old | TPOT new | p99 gap old | p99 gap new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 user, 128 in | 149 ms | 148 ms | 9.6 ms | 9.6 ms | 29.3 ms | 17.2 ms |
| 1 user, 2048 in | 757 ms | 752 ms | 10.2 ms | 10.2 ms | 31.3 ms | 21.0 ms |
| 4 users, 128 in | 361 ms | 359 ms | 14.1 ms | 14.2 ms | 44.5 ms | 29.1 ms |
| 8 users, 128 in | 518 ms | 520 ms | 18.9 ms | 18.9 ms | 60.5 ms | 39.3 ms |
| 16 users, 128 in | 1284 ms | 1291 ms | 28.7 ms | 28.7 ms | 92.8 ms | 60.4 ms |
| 16 users, 1024 in, sampled | 3687 ms | 3731 ms | 49.4 ms | 48.1 ms | 421 ms | 381 ms |

`scripts/bench_agentic.py` runs multi-turn conversations of about 8K prompt tokens on a shared system prompt, the workload this backend is tuned for. With one client the new backend's TTFT is 0.634 s against 0.646 s, and TPOT is 10.9 ms on both. With four clients, three runs on each backend gave a mean TTFT of 1.10 s against 1.14 s, with a spread of up to 55% between runs on either backend, so that point shows no difference.

## The TTFT regression and its fix

The first version used vLLM's scheduler unchanged and had 3 to 8% worse TTFT at most points and 26% worse at 16 users with 1024-token prompts. A profile with `GEMMA4_TIMING=1` showed why: vLLM's adaptive long-prefill threshold raised the per-step prefill to the whole 1040-token budget and cut chunks anywhere, so most steps needed two Gemma 4 prefill passes, and chunks that started off the 128-token KV grid recomputed back to it. The old plugin's own scheduler ended chunks on 128-token boundaries. `scheduler.py` now aligns chunk ends to the grid, and the budget is 1024 tokens, so a step is one pass ([design](design.md#decisions)).

## Known differences

- The KV pool is 3084 blocks against 3101, 0.5% fewer tokens. vLLM now plans the shared buffers, which is the likely cause; it was not investigated.
- The p99 gap between tokens is about a third lower at every greedy point. The cause was not investigated.
- With four or more clients and long prompts, about 1% of gaps are a decode waiting 300 to 700 ms behind a 1024-token prefill step, on both backends. A smaller step budget should shorten these waits at the cost of TTFT; this was not measured.

## Reproduce

In a tt-models checkout that serves through this package, start `just serve-gemma4`, then:

    pixi run python scripts/serve/bench_tis.py <label> c1-128-128-n8 c4-128-128-n32 c8-128-128-n64 c16-128-128-n64 c1-2048-128-n4 c16-1024-256-n32-sampled
    pixi run python <vllm-tenstorrent>/scripts/bench_agentic.py --label <label> --clients 1 --conversations 4
    pixi run python <vllm-tenstorrent>/scripts/bench_agentic.py --label <label> --clients 4 --conversations 8

Keep the host idle: host-side test runs during a benchmark raised TPOT by 15% and made TTFT unusable in one attempt.
