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

A model may hold state that no KV block holds, such as that of a recurrent layer.
Then it can only continue some prefixes, and the subclass shortens a prefix cache
hit to one of these (`PrefixBound`).

With async scheduling, EngineCore submits the next step before it returns the
tokens of the last one. That keeps the device busy when a submission is fast. A
prefill is not: the host sends its ops one by one, which takes up to 0.4 s with
Gemma 4 on an N300d. `AsyncGridScheduler` therefore lets EngineCore return
finished tokens before it submits a prefill.

The subclass also rejects requests the runner cannot serve. The Python
frontend does that through `TTPlatform.validate_request`, but the Rust frontend
sends requests straight to the engine.
"""

from collections.abc import Callable
from math import lcm
from typing import TYPE_CHECKING, Any, override

from vllm.config import SchedulerConfig
from vllm.outputs import RequestError
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import RequestStatus

from vllm_tenstorrent import sampler, tracing
from vllm_tenstorrent.model import PrefixBound

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request


Lookup = Callable[..., tuple[KVCacheBlocks, int, int]]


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


# The model of this process, if it limits prefix cache hits. The worker sets it.
_bounds: list[PrefixBound] = []


def bind(model: object) -> None:
    """Let the model limit prefix cache hits, if it wants to."""
    _bounds[:] = [model] if isinstance(model, PrefixBound) else []


def bounded(lookup: Lookup) -> Lookup:
    """`KVCacheManager.get_computed_blocks` with hits that the model can continue."""

    def look(
        request: "Request", max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int]:
        while True:
            hit = lookup(request, max_cache_hit_length)
            length = hit[1]
            if not _bounds or length == 0:
                return hit
            allowed = _bounds[0].reusable_prefix(request.all_token_ids, length)
            if allowed >= length:
                return hit
            max_cache_hit_length = allowed

    return look


class _GridSplit(Scheduler):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]
        self.grid = check_config(self.kv_cache_config, self.scheduler_config)
        self.need_mamba_block_aligned_split = self.grid > 1
        manager = self.kv_cache_manager
        lookup = bounded(manager.get_computed_blocks)
        manager.get_computed_blocks = lookup  # pyrefly: ignore[method-assign]
        # The steps that scheduled tokens so far, as `Runner.step_index` counts.
        self.token_steps = 0
        # The waiting requests that found no room so far.
        self.refused = 0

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
    def schedule(self, *args: Any, **kwargs: Any) -> "SchedulerOutput":
        step = 0  # stays 0 when no step follows
        with tracing.span("scheduler.schedule", lambda: self._load(step)):
            out = super().schedule(*args, **kwargs)
            # EngineCore hands each output to the runner before it schedules
            # again, and the runner numbers the same outputs.
            if out.total_num_scheduled_tokens > 0:
                self.token_steps += 1
                step = self.token_steps
        self.refused = len(self.waiting)
        return out

    def _prefills_next(self) -> bool:
        """Whether the next step probably computes a part of a prompt.

        A request that found no room, such as for lack of KV blocks, does not
        count until another one finishes. Otherwise decoding would lose its
        overlap with the host while a request waits.
        """
        if len(self.waiting) > self.refused:
            return len(self.running) < self.max_num_running_reqs
        return any(
            r.num_computed_tokens < max(r.num_prompt_tokens, r.num_tokens - 1)
            for r in self.running
        )

    def _load(self, step: int) -> tuple[tuple[int, ...], str]:
        """Running and waiting requests, KV cache use in ppm, and the step + 1."""
        usage = self.kv_cache_manager.usage
        return (len(self.running), len(self.waiting), int(usage * 1e6), step), ""

    @override
    def update_from_output(self, *args: Any, **kwargs: Any) -> Any:
        running = len(self.running)
        with tracing.span("scheduler.update"):
            outputs = super().update_from_output(*args, **kwargs)
        if len(self.running) < running:
            self.refused = 0  # a finished request made room
        return outputs

    @override
    def add_request(self, request: "Request") -> None:
        tracing.instant(
            "request.arrived", (request.num_prompt_tokens,), request.request_id
        )
        params = request.sampling_params
        reason = None
        if request.request_id not in self.requests:
            if params is None:
                reason = "only sampling requests are supported"
            else:
                reason = sampler.unsupported(params)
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

    @override
    def should_schedule(self) -> bool:
        if not super().should_schedule():
            return False
        unread = any(r.num_output_placeholders > 0 for r in self.running)
        return not (unread and self._prefills_next())
