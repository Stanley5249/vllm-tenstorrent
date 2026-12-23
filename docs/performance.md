# Performance

Gemma 4 26B-A4B on an N300d, served by tt-models through this package, vLLM d865a269 and the Rust frontend, against the old tt-models plugin with the Python frontend. The full setup, per-run data and the agentic noise analysis are in tt-models' [2026-12-05 backend record](https://github.com/Stanley5249/tt-models/blob/main/docs/experiments/2026-12-05-vllm-tenstorrent-backend.md).

## Result

The new backend matches the old one within run-to-run noise. Mean of three runs per point, greedy unless marked. TTFT varied by up to 4% between runs at 4 and 16 users, so smaller TTFT differences are not resolved:

| Point | TTFT old | TTFT new | TPOT old | TPOT new | p99 gap old | p99 gap new |
| --- | --: | --: | --: | --: | --: | --: |
| 1 user, 128 in | 149 ms | 148 ms | 9.6 ms | 9.6 ms | 29.3 ms | 17.2 ms |
| 1 user, 2048 in | 757 ms | 752 ms | 10.2 ms | 10.2 ms | 31.3 ms | 21.0 ms |
| 4 users, 128 in | 361 ms | 359 ms | 14.1 ms | 14.2 ms | 44.5 ms | 29.1 ms |
| 8 users, 128 in | 518 ms | 520 ms | 18.9 ms | 18.9 ms | 60.5 ms | 39.3 ms |
| 16 users, 128 in | 1284 ms | 1291 ms | 28.7 ms | 28.7 ms | 92.8 ms | 60.4 ms |
| 16 users, 1024 in, sampled | 3687 ms | 3702 ms | 49.4 ms | 47.2 ms | 421 ms | 380 ms |

An agentic benchmark ran multi-turn conversations of about 8K prompt tokens on a shared system prompt, the workload this backend is tuned for. With one client the new backend's TTFT is 0.634 s against 0.646 s, and TPOT is 10.9 ms on both. With four clients, three runs on each backend gave a mean TTFT of 1.10 s against 1.14 s, but runs on one server ranged by 44% (new) and 57% (old), so these runs do not resolve a difference at four clients.

The sampled row is from tt-models 830d604. The first run of that point had a broken decode warmup in the Gemma 4 adapter, which made multi-row device sampling draw wrong tokens; the tt-models record has the details.

## The TTFT regression and its fix

The first version used vLLM's scheduler unchanged and had 3 to 8% worse TTFT at most points and 26% worse at 16 users with 1024-token prompts. A profile with `GEMMA4_TIMING=1` is consistent with this cause: vLLM's adaptive long-prefill threshold raised the per-step prefill to the whole 1040-token budget and cut chunks anywhere, so the profiled steps took two Gemma 4 prefill passes, and chunks that started off the 128-token KV grid recomputed back to it. The old plugin's own scheduler ended chunks on 128-token boundaries. The fix changed two things at once: `scheduler.py` aligns chunk ends to the grid, and the budget dropped to 1024 tokens ([design](design.md#decisions)). The budget counts unpadded tokens, so a step of many short prompts can still pad past one pass.

## First tokens and prefills

On 2026-12-24 we compared `AsyncGridScheduler` with and without the [rule that returns finished tokens before a prefill](design.md#decisions). Both settings ran in turn in one Gemma 4 server on an N300d with the Python frontend, and the client measured the times.

| Load                                    | Metric                   | Without |    With |
| --------------------------------------- | ------------------------ | ------: | ------: |
| 4 chats and 6 arriving prompts, 8 pairs | mean TTFT                |  274 ms |  231 ms |
|                                         | p95 TTFT                 |  892 ms |  600 ms |
|                                         | output tokens per second |   235.0 |   232.8 |
| 4 Pi agents with 4 turns, 6 pairs       | mean TTFT                |  395 ms |  330 ms |
|                                         | mean time of a request   | 2375 ms | 2383 ms |
|                                         | output tokens per second |   148.1 |   147.2 |

Mean TTFT fell in all 8 pairs of the first load, by 35 to 48 ms. With the agents it fell by 65 ms on average, with a standard deviation of 19 ms between pairs.

The rule does not shorten the pauses in a running reply. A token arrives earlier, but the next one still waits for the prefill step. A recording shows the same: the time that tokens wait to be read fell from 5.3 s to 0.5 s, and the time in steps with a prefill chunk grew by about as much.

Six of 30 greedy replies differ between the two settings, against one or two of 30 between repeats of one setting. The rule changes which rows share a step, which can change the last bits of Gemma 4's logits. We did not trace a differing token to its step. The host tests, where the result does not depend on the batch, give the same tokens.

## Known differences

- The KV pool is 3084 blocks against 3101, 0.5% fewer tokens. vLLM now plans the shared buffers, which is the likely cause; it was not investigated.
- The p99 gap between tokens is about a third lower at every greedy point. The cause was not investigated, and at 1 user with 128-token prompts it varied by 41% between the new backend's runs.
- In the four-client agentic runs, about 1% of the gaps between streamed tokens last 300 to 700 ms on both backends. The client cannot attribute a gap to a server step, but the length is consistent with a decode waiting behind a 1024-token prefill step. A smaller step budget should shorten them at the cost of TTFT; this was not measured.

## Reproduce

The old plugin and both benchmark scripts are gone, so the comparison can only be rerun from the commits that measured it. Check out tt-models [c681ca5](https://github.com/Stanley5249/tt-models/commit/c681ca5a94a5840f3a1d524520a1b8694e58a64c), which still has `scripts/serve/bench_tis.py`, and this repository at [477fabc](https://github.com/Stanley5249/vllm-tenstorrent/commit/477fabcf88a44089c5c3837969249de96d10e567), which still has `scripts/bench_agentic.py`. Start `just serve-gemma4`, then:

    pixi run python scripts/serve/bench_tis.py <label> c1-128-128-n8 c4-128-128-n32 c8-128-128-n64 c16-128-128-n64 c1-2048-128-n4 c16-1024-256-n32-sampled
    pixi run python <vllm-tenstorrent>/scripts/bench_agentic.py --label <label> --clients 1 --conversations 4
    pixi run python <vllm-tenstorrent>/scripts/bench_agentic.py --label <label> --clients 4 --conversations 8

Keep the host idle: host-side test runs during a benchmark raised TPOT by 15% and made TTFT unusable in one attempt. For current measurements, use tt-models' `scripts/suite.py`, whose Pi replays cover the agentic workload.
