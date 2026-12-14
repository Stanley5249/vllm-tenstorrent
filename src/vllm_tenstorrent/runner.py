"""The model runner: vLLM's scheduler output in, one model step, tokens out.

It follows Model Runner V2's split: persistent per-request state that a request
keeps from admission to finish or preemption (a preempted request comes back as
new), a step input gathered from that state, and sampling deferred to
`sample_tokens`, which returns an output that resolves device tokens lazily so
the engine can schedule and submit the next step first.

With async scheduling and drafts, vLLM schedules a step before it has read the
last one: it counts every draft as accepted and sends placeholder drafts. The
runner knows the real ones, so a decode row starts after the tokens the request
has and verifies the drafts the model made, and a request that a stop token or
its length has already finished does not run.

Device-sampled tokens reach the host one step late. Until then the request's
last token is pending: the request holds the output that will read it, and
the next step passes a reader of that token to the model, which may instead
take the token from its own device state.
"""

import random
from collections.abc import Callable  # noqa: TC003 - a dataclass field type
from dataclasses import dataclass, field
from functools import partial
from typing import cast, override

import numpy as np
import numpy.typing as npt
import torch
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    DraftTokenIds,
    KVConnectorOutput,
    LogprobsLists,
    ModelRunnerOutput,
)

from vllm_tenstorrent import sampler, tracing
from vllm_tenstorrent.model import (
    Batch,
    DeviceSampling,
    Model,
    SpecStepOutput,
    SpeculativeModel,
    StepOutput,
)
from vllm_tenstorrent.sampler import device_top_k

logger = init_logger(f"vllm.{__name__}")


@dataclass
class Request:
    """A request's state for its lifetime in the runner."""

    slot: int
    tokens: torch.Tensor  # int32 [max_model_len + 1]; the first num_tokens are set
    num_tokens: int
    num_computed: int
    block_ids: list[list[int]]  # per KV-cache group
    sampling: sampler.RowParams
    host_sampled: bool  # every token comes from the host sampler
    # The output and row of a device-sampled token the host has not read; the
    # token is at position num_tokens - 1.
    pending: "tuple[AsyncOutput, int] | None" = None
    # The drafts the model made after its last token, and whether a stop token or
    # the length limit has finished it (see `_stops`).
    drafts: list[int] = field(default_factory=list)
    stopped: bool = False


@dataclass
class _Step:
    """A submitted step, from execute_model to sample_tokens."""

    req_ids: list[str]
    reqs: list[Request]
    batch: Batch
    output: StepOutput
    index: int  # the runner's step count, as in its Tracy zones


class AsyncOutput(AsyncModelRunnerOutput):
    """A step's output whose device-sampled tokens are read on first use."""

    def __init__(
        self,
        step: _Step,
        tokens: list[list[int]],
        device_rows: list[int],
        logprobs: LogprobsLists | None,
    ) -> None:
        # Only what resolving needs, not the step: its batch holds readers of
        # earlier outputs, which would chain every step of a long decode.
        self.req_ids = step.req_ids
        self.step_index = step.index
        self.tokens = tokens
        # (row, request, position of its token)
        self._writes: list[tuple[int, Request, int]] = [
            (i, step.reqs[i], step.reqs[i].num_tokens) for i in device_rows
        ]
        self._read = step.output.device_tokens if device_rows else None
        self.logprobs = logprobs
        self._output: ModelRunnerOutput | None = None

    def resolve(self) -> ModelRunnerOutput:
        if self._output is None:
            if self._read is not None:
                with tracing.zone("runner.read_tokens", self._label):
                    values = self._read()
                for i, req, pos in self._writes:
                    token = int(values[i])
                    self.tokens[i] = [token]
                    # A finished or replaced request is no longer in the
                    # runner; writing to it is harmless.
                    req.tokens[pos] = token
                    if req.pending is not None and req.pending[0] is self:
                        req.pending = None
            self._read = None
            self._writes.clear()
            self._output = ModelRunnerOutput(
                req_ids=self.req_ids,
                sampled_token_ids=self.tokens,
                logprobs=self.logprobs,
            )
        return self._output

    def _label(self) -> str:
        return f"step {self.step_index}"

    def token(self, row: int) -> int:
        return self.resolve().sampled_token_ids[row][0]

    def get_output(self) -> ModelRunnerOutput:
        return self.resolve()

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return None


class SpecAsyncOutput(AsyncOutput):
    """An already-resolved speculative step with the normal output interface."""

    def __init__(self, output: ModelRunnerOutput) -> None:
        self.resolved_output = output

    @override
    def resolve(self) -> ModelRunnerOutput:
        return self.resolved_output


class Runner:
    def __init__(self, vllm_config: VllmConfig, model: Model) -> None:
        self.model = model
        self.vocab = vllm_config.model_config.get_vocab_size()
        self.max_model_len = vllm_config.model_config.max_model_len
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.requests: dict[str, Request] = {}
        self.free_slots = list(range(self.max_num_reqs - 1, -1, -1))
        self.step: _Step | None = None
        spec = getattr(vllm_config, "speculative_config", None)
        self.max_drafts = spec.num_speculative_tokens if spec else 0
        self.device_top_k = device_top_k(model, self.max_drafts)
        self.spec_step: tuple[_Step, list[list[int]], SpecStepOutput] | None = None
        self.drafts: DraftTokenIds | None = None
        self.stopped_ids: list[str] = []  # of the submitted speculative step
        # The current step, counting from 0 the steps that schedule tokens, as
        # vLLM numbers its Iteration(N) logs.
        self.step_index = -1

    # -- request state -----------------------------------------------------

    def update(self, out: SchedulerOutput) -> None:
        preempted = out.preempted_req_ids or set()
        for req_id in sorted(out.finished_req_ids | preempted):
            if self._remove(req_id):
                reason = "preempted" if req_id in preempted else "released"
                tracing.message(f"request {req_id} {reason}")
        for new in out.scheduled_new_reqs:
            # A streaming-input continuation comes back under the same id.
            self._remove(new.req_id)
            params = new.sampling_params
            if params is None:
                raise RuntimeError("pooling models are not supported")
            seed = params.seed if params.seed is not None else random.getrandbits(31)
            row = sampler.row_params(params, new.prompt_len, self.vocab, seed)
            # One more than the context: the last sampled token is never an input.
            tokens = torch.zeros(self.max_model_len + 1, dtype=torch.int32)
            n = len(new.prefill_token_ids)
            tokens[:n] = torch.tensor(new.prefill_token_ids, dtype=torch.int32)
            self.requests[new.req_id] = Request(
                slot=self.free_slots.pop(),
                tokens=tokens,
                num_tokens=n,
                num_computed=new.num_computed_tokens,
                block_ids=[list(ids) for ids in new.block_ids],
                sampling=row,
                host_sampled=sampler.needs_host(row, self.device_top_k),
            )
            tracing.message(
                f"request {new.req_id} scheduled: prompt {new.prompt_len}; "
                f"computed {new.num_computed_tokens}"
            )
        cached = out.scheduled_cached_reqs
        for req_id, computed, new_blocks in zip(
            cached.req_ids,
            cached.num_computed_tokens,
            cached.new_block_ids,
            strict=True,
        ):
            req = self.requests[req_id]
            req.num_computed = computed
            if new_blocks is not None:
                for ids, more in zip(req.block_ids, new_blocks, strict=True):
                    ids.extend(more)

    def _remove(self, req_id: str) -> bool:
        req = self.requests.pop(req_id, None)
        if req is not None:
            self.free_slots.append(req.slot)
        return req is not None

    # -- execution ---------------------------------------------------------

    def _label(self) -> str:
        return f"step {self.step_index}"

    def execute(self, out: SchedulerOutput) -> ModelRunnerOutput | None:
        if out.total_num_scheduled_tokens == 0:
            self.update(out)
            return EMPTY_MODEL_RUNNER_OUTPUT
        self.step_index += 1
        tracing.frame()
        with tracing.zone("runner.execute", self._label):
            return self._execute(out)

    def _execute(self, out: SchedulerOutput) -> ModelRunnerOutput | None:
        self.update(out)
        # Rows by slot: a request keeps its place among the rows that stay.
        req_ids = sorted(out.num_scheduled_tokens, key=lambda r: self.requests[r].slot)
        reqs = [self.requests[r] for r in req_ids]
        if self.max_drafts:
            return self._execute_speculative(out, req_ids)
        batch = self._batch(reqs, [out.num_scheduled_tokens[r] for r in req_ids])
        with tracing.zone("model.execute", lambda: describe(self.step_index, batch)):
            output = self.model.execute(batch)
        self.step = _Step(req_ids, reqs, batch, output, self.step_index)
        return None

    def _execute_speculative(self, out: SchedulerOutput, all_ids: list[str]) -> None:
        # Async scheduling sends a step of a request that the last one finished.
        self.stopped_ids = [r for r in all_ids if self.requests[r].stopped]
        req_ids = [r for r in all_ids if not self.requests[r].stopped]
        reqs = [self.requests[r] for r in req_ids]
        if not reqs:
            self.spec_step = None
            return
        rows = [
            self._row_drafts(out, r, req) for r, req in zip(req_ids, reqs, strict=True)
        ]
        drafts = [draft for draft, _ in rows]
        scheduled = [count for _, count in rows]
        for req, draft in zip(reqs, drafts, strict=True):
            end = req.num_tokens + len(draft)
            if end > len(req.tokens):
                raise RuntimeError("draft tokens exceed the model context")
            req.tokens[req.num_tokens : end] = torch.tensor(draft, dtype=torch.int32)
        batch = self._batch(reqs, scheduled, drafts)
        with tracing.zone(
            "model.execute", lambda: describe(self.step_index, batch, drafts)
        ):
            result = self._speculative().execute_speculative(batch, drafts)
        rows = len(reqs)
        if len(result.sampled_tokens) != rows or len(result.draft_tokens) != rows:
            raise RuntimeError(
                "the model returned the wrong number of speculative rows"
            )
        logit_rows = set(result.logit_rows)
        if not set(np.flatnonzero(batch.host_logits).tolist()) <= logit_rows:
            raise RuntimeError("the model returned no logits for a host-sampled row")
        for i, logits in zip(result.logit_rows, result.logits, strict=True):
            if not batch.sample[i] or logits.shape != (len(drafts[i]) + 1, self.vocab):
                raise RuntimeError("the model's logits do not match its logit rows")
        self.spec_step = (
            _Step(req_ids, reqs, batch, StepOutput([], None), self.step_index),
            drafts,
            result,
        )

    def _speculative(self) -> SpeculativeModel:
        """The model, which the worker checked for the speculative hooks."""
        return cast("SpeculativeModel", self.model)

    @staticmethod
    def _row_drafts(
        out: SchedulerOutput, req_id: str, req: Request
    ) -> tuple[list[int], int]:
        """A row's drafts and scheduled tokens."""
        draft = out.scheduled_spec_decode_tokens.get(req_id, [])
        if req.num_computed >= req.num_tokens - 1 > 0 and (not draft or draft[0] < 0):
            # A decode row: async scheduling counted the last step's drafts as
            # accepted and sent placeholders for this one's.
            draft = req.drafts[: len(draft)]
            req.num_computed = req.num_tokens - 1
            return draft, 1 + len(draft)
        return draft, out.num_scheduled_tokens[req_id]

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        drafts, self.drafts = self.drafts, None
        return drafts

    def _batch(
        self,
        reqs: list[Request],
        scheduled: list[int],
        drafts: list[list[int]] | None = None,
    ) -> Batch:
        starts = np.array([r.num_computed for r in reqs], dtype=np.int32)
        ends = starts + np.array(scheduled, dtype=np.int32)
        known = np.array([r.num_tokens for r in reqs], dtype=np.int32)
        if drafts is not None:
            known += np.array([len(d) for d in drafts], dtype=np.int32)
        if np.any(ends > known):
            raise RuntimeError("a step reaches past the request's known tokens")
        pending: list[Callable[[], int] | None] = []
        for r, start in zip(reqs, starts.tolist(), strict=True):
            unread = r.pending if start == r.num_tokens - 1 else None
            pending.append(
                None if unread is None else partial(unread[0].token, unread[1])
            )
        sample = ends == known
        groups = len(reqs[0].block_ids)
        width = max(1, *(len(ids) for r in reqs for ids in r.block_ids))
        tables = torch.zeros(groups, len(reqs), width, dtype=torch.int32)
        for i, r in enumerate(reqs):
            for g, ids in enumerate(r.block_ids):
                tables[g, i, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
        device = None
        if self.model.max_device_top_k:
            device = DeviceSampling(
                temperature=np.array(
                    [r.sampling.params.temperature for r in reqs], dtype=np.float32
                ),
                top_k=np.array([r.sampling.top_k for r in reqs], dtype=np.int32),
                top_p=np.array(
                    [r.sampling.params.top_p for r in reqs], dtype=np.float32
                ),
                seed=np.array([r.sampling.seed for r in reqs], dtype=np.int64),
            )
        return Batch(
            slots=np.array([r.slot for r in reqs], dtype=np.int32),
            starts=starts,
            ends=ends,
            tokens=[r.tokens[:e] for r, e in zip(reqs, ends.tolist(), strict=True)],
            pending=pending,
            page_tables=tables,
            sample=sample,
            host_logits=np.array([r.host_sampled for r in reqs]) & sample,
            device_sampling=device,
        )

    def sample(self, grammar: GrammarOutput | None) -> AsyncOutput:
        with tracing.zone("runner.sample", self._label):
            return self._sample(grammar)

    def _sample(self, grammar: GrammarOutput | None) -> AsyncOutput:
        if self.max_drafts:
            return self._sample_speculative(grammar)
        step, self.step = self.step, None
        if step is None:
            raise RuntimeError("sample_tokens without a submitted step")
        batch, out = step.batch, step.output
        logit_rows = set(out.logit_rows)
        if not all(batch.sample[i] for i in logit_rows):
            raise RuntimeError("the model returned logits for a row that samples none")
        if not set(np.flatnonzero(batch.host_logits).tolist()) <= logit_rows:
            raise RuntimeError("the model returned no logits for a host-sampled row")
        tokens: list[list[int]] = [[] for _ in step.req_ids]
        logprobs = None
        if out.logit_rows:
            if out.logits is None or out.logits.shape != (
                len(out.logit_rows),
                self.vocab,
            ):
                raise RuntimeError("the model's logits do not match its logit rows")
            logprobs = self._sample_host(step, out.logits, grammar, tokens)
        device_rows = [
            i for i in range(batch.num_rows) if batch.sample[i] and i not in logit_rows
        ]
        if device_rows and out.device_tokens is None:
            raise RuntimeError("the model sampled no row on the device")
        output = AsyncOutput(step, tokens, device_rows, logprobs)
        for i in device_rows:
            req = step.reqs[i]
            req.pending = (output, i)
            req.num_tokens += 1
        return output

    def _sample_speculative(self, grammar: GrammarOutput | None) -> AsyncOutput:
        pending, self.spec_step = self.spec_step, None
        stopped = self.stopped_ids
        self.stopped_ids = []
        if pending is None:
            if not stopped:
                raise RuntimeError("sample_tokens without a submitted step")
            empty: list[list[int]] = [[] for _ in stopped]
            return SpecAsyncOutput(
                ModelRunnerOutput(req_ids=stopped, sampled_token_ids=empty)
            )
        step, drafts, result = pending
        tokens, next_drafts = list(result.sampled_tokens), list(result.draft_tokens)
        logprobs: dict[int, LogprobsLists] = {}
        if result.logit_rows:
            logprobs = self._verify_on_host(step, drafts, result, grammar, tokens)
            done = self._speculative().finish_speculative(
                result.logit_rows, [tokens[i] for i in result.logit_rows]
            )
            for i, nxt in zip(result.logit_rows, done, strict=True):
                next_drafts[i] = nxt
        self._commit_speculative(step, drafts, tokens, next_drafts)
        req_ids = step.req_ids + stopped
        self.drafts = DraftTokenIds(
            req_ids=req_ids, draft_token_ids=next_drafts + [[] for _ in stopped]
        )
        output = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=tokens + [[] for _ in stopped],
            logprobs=_spec_logprobs(tokens + [[] for _ in stopped], logprobs),
        )
        return SpecAsyncOutput(output)

    def _verify_on_host(
        self,
        step: _Step,
        drafts: list[list[int]],
        result: SpecStepOutput,
        grammar: GrammarOutput | None,
        tokens: list[list[int]],
    ) -> dict[int, LogprobsLists]:
        """Sample the logit rows into `tokens`; returns the logprobs rows ask for."""
        stride = self.max_drafts + 1  # vLLM's grammar rows per request
        masks: dict[str, npt.NDArray[np.int32]] = {}
        if grammar is not None:
            for j, req_id in enumerate(grammar.structured_output_request_ids):
                masks[req_id] = grammar.grammar_bitmask[j * stride : (j + 1) * stride]
        logprobs: dict[int, LogprobsLists] = {}
        for i, logits in zip(result.logit_rows, result.logits, strict=True):
            req = step.reqs[i]
            mask = masks.get(step.req_ids[i])
            tokens[i], row_logprobs = sampler.verify(
                logits,
                drafts[i],
                req.sampling,
                req.tokens[: req.num_tokens],
                [None] * stride if mask is None else list(mask),
            )
            if row_logprobs is not None:
                logprobs[i] = row_logprobs
        return logprobs

    def _commit_speculative(
        self,
        step: _Step,
        drafts: list[list[int]],
        tokens: list[list[int]],
        next_drafts: list[list[int]],
    ) -> None:
        """Check every row's result and append its tokens to the request."""
        for i, (req, draft) in enumerate(zip(step.reqs, drafts, strict=True)):
            got, nxt = tokens[i], next_drafts[i]
            if not step.batch.sample[i]:
                if got or nxt:
                    raise RuntimeError("an unsampled row returned speculative tokens")
                continue
            if (
                not got
                or len(got) > len(draft) + 1
                or got[:-1] != draft[: len(got) - 1]
            ):
                raise RuntimeError("invalid speculative verification result")
            if len(nxt) > self.max_drafts:
                raise RuntimeError("the model exceeded the configured draft length")
            end = req.num_tokens + len(got)
            if end > len(req.tokens):
                raise RuntimeError("sampled tokens exceed the model context")
            req.tokens[req.num_tokens : end] = torch.tensor(got, dtype=torch.int32)
            req.stopped = self._stops(req, got)
            req.num_tokens = end
            req.drafts = list(nxt)

    def _stops(self, req: Request, got: list[int]) -> bool:
        """Whether vLLM finishes the request at one of `got`.

        `got` are the tokens after its `num_tokens`. This is `check_stop` without
        its rarer conditions, so it never stops a request that vLLM continues.
        """
        params = req.sampling.params
        stop = params.stop_token_ids_set
        count = req.num_tokens
        for token in got:
            count += 1
            if token == params.eos_token_id or token in stop:
                return True
            if (
                count >= self.max_model_len
                or count - req.sampling.prompt_len >= (params.max_tokens or 0) > 0
            ):
                return True
        return False

    def _sample_host(
        self,
        step: _Step,
        logits: torch.Tensor,
        grammar: GrammarOutput | None,
        tokens: list[list[int]],
    ) -> LogprobsLists | None:
        rows = step.output.logit_rows
        reqs = [step.reqs[i] for i in rows]
        # A device-sampled request can fall back to host logits; its penalties
        # are off, but its history must still be complete.
        for r in reqs:
            if r.pending is not None:
                r.pending[0].resolve()
        masks: dict[str, npt.NDArray[np.int32]] = {}
        if grammar is not None:
            for j, req_id in enumerate(grammar.structured_output_request_ids):
                masks[req_id] = grammar.grammar_bitmask[j]
        picked, row_logprobs = sampler.sample(
            logits,
            [r.sampling for r in reqs],
            [r.tokens[: r.num_tokens] for r in reqs],
            [masks.get(step.req_ids[i]) for i in rows],
        )
        for i, req, token in zip(rows, reqs, picked.tolist(), strict=True):
            tokens[i] = [token]
            req.tokens[req.num_tokens] = token
            req.num_tokens += 1
        if row_logprobs is None:
            return None
        # One row per request in batch order; rows without logits stay zero.
        n = len(step.req_ids)
        width = row_logprobs.logprobs.shape[1]
        ids = np.zeros((n, width), dtype=np.int32)
        values = np.zeros((n, width), dtype=np.float32)
        ranks = np.zeros(n, dtype=np.int32)
        ids[rows] = row_logprobs.logprob_token_ids
        values[rows] = row_logprobs.logprobs
        ranks[rows] = row_logprobs.sampled_token_ranks
        return LogprobsLists(ids, values, ranks)


def _spec_logprobs(
    tokens: list[list[int]], rows: dict[int, LogprobsLists]
) -> LogprobsLists | None:
    """One logprobs row per generated token, in request order.

    Requests that asked for none get zeros.
    """
    if not rows:
        return None
    width = max(r.logprobs.shape[1] for r in rows.values())
    n = sum(len(t) for t in tokens)
    ids = np.zeros((n, width), dtype=np.int32)
    values = np.zeros((n, width), dtype=np.float32)
    ranks = np.zeros(n, dtype=np.int32)
    cu: list[int] = []
    at = 0
    for i, got in enumerate(tokens):
        cu.append(at)
        if i in rows:
            r = rows[i]
            k = r.logprobs.shape[1]
            ids[at : at + len(got), :k] = r.logprob_token_ids
            values[at : at + len(got), :k] = r.logprobs
            ranks[at : at + len(got)] = r.sampled_token_ranks
        at += len(got)
    return LogprobsLists(ids, values, ranks, cu)


def describe(index: int, batch: Batch, drafts: list[list[int]] | None = None) -> str:
    """What a step runs, as its model zone's name.

    A decode row samples after one token and its drafts; every other row is a
    prefill chunk. Parts join with semicolons, because tracy-csvexport does not
    quote commas.
    """
    lengths = batch.ends - batch.starts
    if drafts is None:
        drafts = [[] for _ in range(batch.num_rows)]
    draft_counts = np.array([len(d) for d in drafts], dtype=np.int32)
    decode = batch.sample & (lengths == 1 + draft_counts)
    parts = [
        f"step {index}: {int(decode.sum())} decode",
        f"{int((~decode).sum())} prefill ({int(lengths[~decode].sum())} tokens)",
    ]
    if draft_counts.any():
        parts.append(f"{int(draft_counts.sum())} drafts")
    if batch.host_logits.any():
        parts.append(f"{int(batch.host_logits.sum())} host-sampled")
    return "; ".join(parts)
