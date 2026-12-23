# Design

vllm-tenstorrent is a vLLM platform plugin. vLLM keeps the frontend, the scheduler, the KV cache manager with prefix caching, structured output and the request lifecycle; this package adds a worker, a model runner and a small model interface. A model package such as tt-models implements the interface and owns its device programs.

```
 Rust frontend (vllm-rs)  --- OpenAI API, tokenizer, tool and reasoning parsers
          |
 EngineCore (Python)      --- scheduler, KV cache manager, prefix cache, grammar
          |  SchedulerOutput / GrammarOutput
 TTWorker   worker.py     --- opens the mesh, loads the model, sizes the KV cache
 Runner     runner.py     --- request state, page tables, host sampler, async output
          |  Batch / StepOutput
 Model      (tt-models)   --- prefill passes, decode traces, device sampler, KV buffers
```

## Decisions

**A standalone runner, not a subclass of the GPU runner.** Upstream's only runner is Model Runner V2 (`vllm/v1/worker/gpu`). It is built around CUDA graphs, Triton kernels and torch device tensors, and the maintainers turned down hooks for out-of-tree subclasses (vllm-project/vllm#51212). `runner.py` follows its split instead: persistent per-request state, a step input built from it, and sampling deferred to `sample_tokens`. It is about 300 lines because the model, not the runner, owns attention metadata and device buffers.

**One unified step.** The upstream scheduler already mixes decodes with prefill chunks in every step. The runner passes the whole step to the model as a ragged `Batch` (rows with `[start, end)` and per-group page tables), and the model picks the physical execution. Gemma 4 runs multi-token rows as prefill passes and one-token rows as a decode trace.

**Prefill chunks on the KV block grid.** A model whose prefill writes whole blocks needs chunks that start on the grid, the lcm of the KV cache groups' block sizes (128 tokens for Gemma 4). Upstream cuts chunks wherever the budget ends, and its adaptive long-prefill threshold can raise a 1024-token cap to the full budget, so Gemma 4 had to recompute back to the grid and often ran two prefill passes per step: TTFT was 8 to 26% worse than the old backend. `scheduler.py` subclasses upstream's scheduler only to enable the chunk-end hook upstream already calls for Mamba models (`_mamba_block_aligned_split`) and align it to the grid, about 40 lines. With `--max-num-batched-tokens 1024` a step holds at most 1024 prefill tokens. That is one Gemma 4 pass unless many short prompts arrive together, because each prompt pads to 64 rows. The budget, `--max-num-scheduled-tokens` and `--long-prefill-token-threshold` must each be at least one grid, which the worker checks before warmup. It relies on a private hook, so a vLLM bump must keep `tests/test_engine.py::test_prefill_chunks_start_on_the_block_grid` passing.

**vLLM owns the KV cache layout.** A model declares one `KVCacheLayerConfig` per layer (`FullAttentionManager` or `SlidingWindowManager`) and a byte budget. vLLM's hybrid manager forms the groups, plans the shared tensors and hands back a `KVCacheConfig`; the model allocates device buffers from it. Prefix caching, preemption and resumption then need no model code. The worker reports the `LBHNC` layout because Gemma's layers mix head shapes.

**Pending tokens instead of host round trips.** With async scheduling the engine submits step N+1 before it reads step N's tokens. A device-sampled token stays on the device. The request holds the output that will read it, and the next step's `Batch.pending[i]` passes a reader of that token. The model either takes the token from its own device state, as Gemma 4 does by replaying the decode trace whose inputs the previous step wrote, or calls the reader, which waits for the earlier step. `sample_tokens` returns an `AsyncModelRunnerOutput` that reads the tokens on first use and records each token's position, so tokens land in the right place even when two outputs are unread. This state lives only in the runner; a model needs no per-request bookkeeping for it.

**Finished tokens before the next prefill.** With async scheduling the engine submits step N+1 before it returns step N's tokens, which assumes that a submission is fast. A decode replays a trace, but the host sends the ops of a prefill one by one, up to 0.4 s with Gemma 4. `AsyncGridScheduler.should_schedule` makes the engine return unread tokens before it submits a prefill. Decodes still overlap. The device waits a little before each such prefill, which costs up to 1% of the throughput ([measurement](performance.md#first-tokens-and-prefills)). A traced prefill would remove the reason for this rule.

**A torch host sampler.** The CPU runner's sampler needs `vllm._cpu_ops`, which an empty build does not have. `sampler.py` implements the rest of `SamplingParams` in plain torch: penalties, logit bias, allowed tokens, min-p, min-tokens, logprobs and grammar bitmasks. A request that needs any of them, or top-k above the model's `max_device_top_k`, is sampled on the host for its whole life; other rows in the same step still sample on the device.

A CPU build of vLLM (d865a2) would provide that sampler, and its probabilities matched `sampler.py` on all nine sampling cases we compared. We kept `sampler.py` for three reasons. The CPU build takes 9.4 minutes instead of 2.5 and installs 229 MB instead of 152 MB, plus the intel-openmp, numba and torchcodec dependencies. With `VLLM_TARGET_DEVICE=cpu` at runtime, vLLM picks `CpuPlatform` over this plugin, so the comparison left the variable unset and loaded the CPU kernels by hand. And upstream's sampler expects the CPU runner's input batch and request state, which have no device-sampling path. `sampler.py` follows upstream where they differed: the grammar masks the logits before the raw logprobs, and a token's rank counts ties on the logits.

**Speculative decoding with a model's own drafter.** With `--speculative-config`, the model drafts tokens (Qwen4's MTP layer) and the runner passes them back as the next step's `scheduled_spec_decode_tokens`. A request within the model's `max_device_top_k` (greedy, or temperature, top-k up to that limit and top-p, without other sampling options) is verified by the model: it returns the accepted tokens and the next drafts. Every other request returns the target's logits of its verified positions, and `sample_tokens` verifies them on the host with the grammar masks vLLM computed for each position. The drafts are the drafter's argmax, a deterministic proposal, so draft d at position i is accepted with probability p_i(d), and a rejection draws from p_i without d; the tokens are distributed as sampling from the target alone. The runner then calls `finish_speculative`, so the model commits the accepted tokens and drafts from the sampled one. Logprobs, penalties and grammars work as without drafts. With async scheduling, vLLM schedules the next step before it reads this one: it counts the drafts as accepted and sends placeholders for the next ones. The runner keeps each request's real tokens and drafts, so it starts the decode row after the tokens the request has and verifies the model's drafts, and it skips a request that a stop token or its length has already finished, whose output vLLM discards.

**The model owns the device; the worker owns the mesh.** `Model.mesh_spec` says which mesh, fabric, trace region and L1 size the model needs. The worker opens the mesh before `load` and closes it after `close`, so the fabric is reset even when the model fails.

**No Rust in this package.** The Rust frontend is upstream's and needs no changes. The runner's per-step work is small Python next to millisecond device steps; move it to Rust only if a profile says so.

## vLLM without CUDA

`pixi install` installs a [prebuilt wheel](https://github.com/Stanley5249/vllm-tenstorrent/releases/tag/vllm-build-d865a269) of the pinned vLLM revision. The wheel is 40 MB, contains the Rust frontend `vllm-rs` and has no kernels and no torch requirement, so each workspace picks its CPU torch.

To move the pin, build the new revision with `VLLM_TARGET_DEVICE=empty VLLM_REQUIRE_RUST_FRONTEND=1 uv build --wheel --python 3.12`, which needs `cargo` and takes about 2.5 minutes. The second variable makes the build fail instead of dropping the Rust frontend. Attach the wheel to a new release and update the URL in `pyproject.toml`.

## Profiling

Only the runner knows which requests a step ran, so it puts that on the same clock as the device's work. The worker enables [tracing](../src/vllm_tenstorrent/tracing.py) when it opens a mesh and `TT_METAL_FLIGHT_RECORDER` names a directory. Tracing needs a TTNN build with the [flight recorder](https://github.com/Stanley5249/tt-metal/blob/v0.83.0-conda.4/fork/flight-recorder.md). Without recorder support the calls return at once, and a host-only model never imports ttnn.

For the event names, field order and units that a recording needs, see the [serving event schema](https://github.com/Stanley5249/tt-pilot/blob/main/docs/usage.md#host-events). The runner reports which slots ran in each step, how many tokens each row processed and when it waited for device tokens.

Steps count from 0 and include only those that schedule tokens, as do the `Iteration(N)` lines of `--enable-logging-iteration-details`. `scheduler.schedule` records the step + 1, so 0 means that no step followed: the schedule was empty or failed, or the recording predates the number. Join it to the other events of the same process by step, not by order or time, because async scheduling overlaps steps. A speculative step whose requests had all stopped has `runner.execute` but no `model.execute`. Step numbers start over for each engine. A process ID and step number identify one execution only when the process runs one engine for the recording. A request is released when the runner frees its slot, one step after it finished. The request id contains the client's `X-Request-Id`, so a load generator can find its own requests.

vLLM's `/metrics` and OTLP export cover request latencies. Recording op times on the device added less than 1% to the time of three replayed loads of four coding agents on Gemma 4.

vLLM kills EngineCore when its shutdown timeout runs out, and the default for `--shutdown-timeout 0` is no wait. The platform sets `VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS` to 120 unless it is set, so the worker can close the mesh and the recorder can read the last ops. vLLM uses that window only with `--shutdown-timeout 0`, which aborts requests on SIGTERM. A drain timeout such as `--shutdown-timeout 60` replaces the window: vLLM kills EngineCore 60 s after SIGTERM, however long the drain took. The platform warns about a nonzero value.

A step that hangs on the device holds the GIL inside a ttnn call, so vLLM's `--watchdog-config` thread cannot run. The worker registers faulthandler instead: a fatal signal such as SIGBUS prints every thread's stack to the server log, and `kill -USR1 <EngineCore pid>` prints them without stopping the server. Check the log for the worker's "Send SIGUSR1" line first, because a worker without the handler exits on SIGUSR1. vLLM's `vllm:iteration_tokens_total_count` metric counts engine steps, prefill chunks included, so a client can tell a slow step from a stalled engine before it asks for the stacks.

## Limitations

- One device worker: no tensor, pipeline or data parallel across vLLM workers. A model may still use a multi-chip mesh.
- No LoRA, pooling models, multimodal inputs, prompt embeddings, `prompt_logprobs` or `bad_words`. A multimodal checkpoint such as Gemma 4 needs `--language-model-only`.
- The Python frontend refuses an unsupported request through `TTPlatform.validate_request`. The Rust frontend does not call it, so the scheduler refuses the request instead with a validation error, which the Rust frontend returns as an invalid request. That path borrows upstream's handling of grammars that fail to compile.
- `tool_choice="required"` and named tools are not enforced for Gemma 4, because vLLM sets no structural tag for its tool format (vllm-project/vllm#53363). `auto` works.
- `min_tokens`, penalties, logprobs and grammars move a request to the host sampler.
- A seed fixes the draws of each sampler, as a function of the seed and the position: the host's draws survive preemption. The device and host samplers draw differently, so a seeded request on the device sampler may change its tokens when a step falls back to host logits (Gemma 4 does when another row in its decode step needs the host) or when it resumes after preemption, because the resumed prefill samples on the host. Greedy requests are not affected. Making the host copy the device's draw would remove this; it is not done.
- `logprobs=-1`, `logprob_token_ids` and logprob modes other than `raw_logprobs` are rejected. `async_scheduling_depth` must be 2.
- At exit, vLLM's `cleanup_dist_env_and_memory` calls `torch.accelerator.empty_cache()` without an accelerator and logs a traceback. It is harmless.
