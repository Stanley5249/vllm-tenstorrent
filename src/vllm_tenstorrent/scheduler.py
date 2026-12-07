"""vLLM's scheduler, with prefill chunks that end on the KV block grid.

A model whose prefill writes whole blocks wants every chunk to start on the
grid, the lcm of the KV cache groups' block sizes; otherwise it must recompute
back to the grid. Upstream already clips chunk ends for Mamba models through
`_mamba_block_aligned_split`, called from both scheduling paths, so this
subclass turns that hook on and aligns to the grid instead. The prompt's last
chunk is exempt. A chunk that cannot reach the next grid point waits for a
step with more budget left, so the budget must hold at least one grid.

The step budget (`--max-num-batched-tokens`, or `--max-num-scheduled-tokens`
when set) then bounds the prefill tokens of a step on its own, with no
separate long-prefill threshold.

The subclass also rejects requests the runner cannot serve. The Python
frontend does that through `TTPlatform.validate_request`, but the Rust frontend
sends requests straight to the engine.
"""

from math import lcm
from typing import TYPE_CHECKING, override

from vllm.config import SchedulerConfig
from vllm.outputs import RequestError
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import RequestStatus

from vllm_tenstorrent import sampler

if TYPE_CHECKING:
    from vllm.v1.request import Request


def check_config(kv_cache: KVCacheConfig, config: SchedulerConfig) -> int:
    """Return the chunk grid, the lcm of the KV cache groups' block sizes.

    Refuses Mamba layers and budgets under which a chunk can never reach the
    grid. The worker calls this before warmup, inside the engine's cleanup
    guard, and the scheduler again when it starts.
    """
    if kv_cache.has_mamba_layers:
        raise ValueError("Mamba layers are not supported")
    groups = kv_cache.kv_cache_groups
    grid = lcm(*(g.block_size for g in groups)) if groups else 1
    caps = {"--max-num-batched-tokens": config.max_num_batched_tokens}
    if config.max_num_scheduled_tokens is not None:
        caps["--max-num-scheduled-tokens"] = config.max_num_scheduled_tokens
    if config.long_prefill_token_threshold > 0:
        caps["--long-prefill-token-threshold"] = config.long_prefill_token_threshold
    for flag, cap in caps.items():
        if cap < grid:
            raise ValueError(f"{flag} {cap} is below the {grid}-token KV block grid")
    return grid


class _GridSplit(Scheduler):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]
        self.grid = check_config(self.kv_cache_config, self.scheduler_config)
        self.need_mamba_block_aligned_split = self.grid > 1

    @override
    def _mamba_block_aligned_split(
        self,
        request: "Request",
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        start = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        end = start + num_new_tokens
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        if end >= prefill_end:
            return num_new_tokens
        return max(end // self.grid * self.grid - start, 0)

    @override
    def add_request(self, request: "Request") -> None:
        params = request.sampling_params
        reason = None
        if request.request_id not in self.requests:
            if params is None:
                reason = "only sampling requests are supported"
            else:
                reason = sampler.unsupported(params)
                if reason is None and self.vllm_config.speculative_config is not None:
                    row = sampler.row_params(params, request.num_prompt_tokens, 1, 0)
                    if not row.greedy or sampler.needs_host(row, 1):
                        reason = (
                            "MTP supports only greedy sampling without "
                            "logit modifiers or logprobs"
                        )
        if reason is None:
            super().add_request(request)
            return
        # Fail it the way upstream fails a grammar that does not compile: it
        # waits, never scheduled, and the next step's output reports the error.
        request.structured_output_request = None
        request.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
        super().add_request(request)
        self.grammar_compile_error_reqs[request.request_id] = RequestError(
            code="validation_error", message=reason
        )


class GridScheduler(_GridSplit):
    """The synchronous scheduler, for `--no-async-scheduling`."""


class AsyncGridScheduler(_GridSplit, AsyncScheduler):
    """The default: async scheduling with grid-aligned prefill chunks."""
