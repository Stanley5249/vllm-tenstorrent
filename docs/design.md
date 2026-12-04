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

**One unified step.** The upstream scheduler already mixes decodes with one prefill chunk in every step. The runner passes the whole step to the model as a ragged `Batch` (rows with `[start, end)` and per-group page tables), and the model picks the physical execution. Gemma 4 runs multi-token rows as prefill passes and one-token rows as a decode trace. No custom scheduler is needed; the old plugin's decode-interleave scheduler is replaced by `--long-prefill-token-threshold`.

**vLLM owns the KV cache layout.** A model declares one `KVCacheLayerConfig` per layer (`FullAttentionManager` or `SlidingWindowManager`) and a byte budget. vLLM's hybrid manager forms the groups, plans the shared tensors and hands back a `KVCacheConfig`; the model allocates device buffers from it. Prefix caching, preemption and resumption then need no model code. The worker reports the `LBHNC` layout because Gemma's layers mix head shapes.

**Pending tokens instead of host round trips.** With async scheduling the engine submits step N+1 before it reads step N's tokens. A device-sampled token stays on the device. The request holds the output that will read it, and the next step's `Batch.pending[i]` passes a reader of that token. The model either takes the token from its own device state, as Gemma 4 does by replaying the decode trace whose inputs the previous step wrote, or calls the reader, which waits for the earlier step. `sample_tokens` returns an `AsyncModelRunnerOutput` that reads the tokens on first use and records each token's position, so tokens land in the right place even when two outputs are unread. This state lives only in the runner; a model needs no per-request bookkeeping for it.

**A torch host sampler.** The CPU runner's sampler needs `vllm._cpu_ops`, which an empty build does not have. `sampler.py` implements the rest of `SamplingParams` in plain torch: penalties, logit bias, allowed tokens, min-p, min-tokens, logprobs and grammar bitmasks. A request that needs any of them, or top-k above the model's `max_device_top_k`, is sampled on the host for its whole life; other rows in the same step still sample on the device.

**The model owns the device; the worker owns the mesh.** `Model.mesh_spec` says which mesh, fabric, trace region and L1 size the model needs. The worker opens the mesh before `load` and closes it after `close`, so the fabric is reset even when the model fails.

**No Rust in this package.** The Rust frontend is upstream's and needs no changes. The runner's per-step work is small Python next to millisecond device steps; move it to Rust only if a profile says so.

## Building vLLM without CUDA

`VLLM_TARGET_DEVICE=empty` builds vLLM from source with no kernels against CPU torch, in about 2.5 minutes. With `VLLM_REQUIRE_RUST_FRONTEND=1` the build fails instead of silently dropping the Rust frontend, so it needs `cargo`. `pixi install` does this from the pinned git revision.

A prebuilt wheel works too: `uv build --wheel` of the same revision gives a 40 MB `vllm-*.empty-cp312-cp312-linux_x86_64.whl` that contains `vllm-rs` and has no torch requirement. Publishing one per pinned revision would save every install the Rust build; it is not published yet.

## Limitations

- One device worker: no tensor, pipeline or data parallel across vLLM workers. A model may still use a multi-chip mesh.
- No speculative decoding, LoRA, pooling models, `prompt_logprobs` or `bad_words`.
- `tool_choice="required"` and named tools are not enforced for Gemma 4, because vLLM sets no structural tag for its tool format (vllm-project/vllm#53363). `auto` works.
- `min_tokens`, penalties, logprobs and grammars move a request to the host sampler.
- A seed fixes the draws of each sampler, as a function of the seed and the position: the host's draws survive preemption. The device and host samplers draw differently, so a seeded request on the device sampler may change its tokens when a step falls back to host logits (Gemma 4 does when another row in its decode step needs the host) or when it resumes after preemption, because the resumed prefill samples on the host. Greedy requests are not affected. Making the host copy the device's draw would remove this; it is not done.
- `logprobs=-1`, `logprob_token_ids` and logprob modes other than `raw_logprobs` are rejected. `async_scheduling_depth` must be 2.
- At exit, vLLM's `cleanup_dist_env_and_memory` calls `torch.accelerator.empty_cache()` without an accelerator and logs a traceback. It is harmless.
