"""vLLM's scheduler, with prefill chunks that end on the KV block grid.

A model whose prefill writes whole blocks wants every chunk to start on the
grid, the lcm of the KV cache groups' block sizes; otherwise it must recompute
back to the grid. Upstream already clips chunk ends for Mamba models through
`_mamba_block_aligned_split`, called from both scheduling paths, so this
subclass turns that hook on and aligns to the grid instead. The prompt's last
chunk is exempt. A chunk that cannot reach the next grid point waits for a
step with more budget left, so the budget must hold at least one grid.

The step budget (`--max-num-batched-tokens`) then bounds the prefill tokens
of a step on its own, with no separate long-prefill threshold.
"""

from math import lcm
from typing import TYPE_CHECKING, override

from vllm.config import SchedulerConfig
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig

if TYPE_CHECKING:
    from vllm.v1.request import Request


def chunk_grid(config: KVCacheConfig) -> int:
    """The lcm of the KV cache groups' block sizes."""
    groups = config.kv_cache_groups
    return lcm(*(g.block_size for g in groups)) if groups else 1


def check_budget(config: SchedulerConfig, grid: int) -> None:
    """Refuse budgets under which a chunk can never reach the grid.

    The worker calls this before warmup, inside the engine's cleanup guard.
    """
    caps = {"--max-num-batched-tokens": config.max_num_batched_tokens}
    if config.long_prefill_token_threshold > 0:
        caps["--long-prefill-token-threshold"] = config.long_prefill_token_threshold
    for flag, cap in caps.items():
        if cap < grid:
            raise ValueError(f"{flag} {cap} is below the {grid}-token KV block grid")


class _GridSplit(Scheduler):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]
        if self.has_mamba_layers:
            raise ValueError("Mamba layers are not supported")
        self.grid = chunk_grid(self.kv_cache_config)
        check_budget(self.scheduler_config, self.grid)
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


class GridScheduler(_GridSplit):
    """The synchronous scheduler, for `--no-async-scheduling`."""


class AsyncGridScheduler(_GridSplit, AsyncScheduler):
    """The default: async scheduling with grid-aligned prefill chunks."""
