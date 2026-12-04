"""The model runner: vLLM's scheduler output in, one model step, tokens out.

It follows Model Runner V2's split: persistent per-request state that a request
keeps from admission to finish or preemption (a preempted request comes back as
new), a step input gathered from that state, and sampling deferred to
`sample_tokens`, which returns an output that resolves device tokens lazily so
the engine can schedule and submit the next step first.

Device-sampled tokens reach the host one step late. Until then the request's
last token is pending: the next step marks that row `pending` and the model
resolves it from its own device state.
"""

import random
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    AsyncModelRunnerOutput,
    KVConnectorOutput,
    LogprobsLists,
    ModelRunnerOutput,
)

from vllm_tenstorrent import sampler
from vllm_tenstorrent.model import Batch, DeviceSampling, Model, StepOutput

logger = init_logger(__name__)


@dataclass
class Request:
    """A request's state for its lifetime in the runner."""

    req_id: str
    slot: int
    tokens: torch.Tensor  # int32 [max_model_len]; the first num_tokens are known
    num_tokens: int
    num_computed: int
    block_ids: list[list[int]]  # per KV-cache group
    sampling: sampler.RowParams
    host_sampled: bool  # every token comes from the host sampler
    # Position of a device-sampled token the host has not read, or -1.
    pending: int = -1


@dataclass
class _Step:
    """A submitted step, from execute_model to sample_tokens."""

    req_ids: list[str]
    batch: Batch
    output: StepOutput


class AsyncOutput(AsyncModelRunnerOutput):
    """A step's output whose device-sampled tokens are read on first use."""

    def __init__(
        self,
        runner: "Runner",
        step: _Step,
        tokens: list[list[int]],
        device_rows: list[tuple[int, Request, int]],
        logprobs: LogprobsLists | None,
    ) -> None:
        self.runner = runner
        self.req_ids = step.req_ids
        self.tokens = tokens
        self.device_rows = device_rows  # (row, request, position of its token)
        self.device_tokens = step.output.device_tokens
        self.logprobs = logprobs
        self._output: ModelRunnerOutput | None = None

    def resolve(self) -> ModelRunnerOutput:
        if self._output is None:
            if self.device_rows and self.device_tokens is not None:
                values = self.device_tokens()
                for row, req, pos in self.device_rows:
                    token = int(values[row])
                    self.tokens[row] = [token]
                    self.runner.commit(req, pos, token)
            self._output = ModelRunnerOutput(
                req_ids=self.req_ids,
                sampled_token_ids=self.tokens,
                logprobs=self.logprobs,
            )
            if self in self.runner.unresolved:
                self.runner.unresolved.remove(self)
        return self._output

    def get_output(self) -> ModelRunnerOutput:
        return self.resolve()

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return None


class Runner:
    def __init__(self, vllm_config: VllmConfig, model: Model) -> None:
        self.model = model
        self.vocab = vllm_config.model_config.get_vocab_size()
        self.max_model_len = vllm_config.model_config.max_model_len
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.requests: dict[str, Request] = {}
        self.free_slots = list(range(self.max_num_reqs - 1, -1, -1))
        self.step: _Step | None = None
        # Outputs whose device tokens are unread, oldest first.
        self.unresolved: list[AsyncOutput] = []

    # -- request state -----------------------------------------------------

    def update(self, out: SchedulerOutput) -> None:
        for req_id in sorted(out.finished_req_ids | (out.preempted_req_ids or set())):
            self._remove(req_id)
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
                req_id=new.req_id,
                slot=self.free_slots.pop(),
                tokens=tokens,
                num_tokens=n,
                num_computed=new.num_computed_tokens,
                block_ids=[list(ids) for ids in new.block_ids],
                sampling=row,
                host_sampled=sampler.needs_host(row, self.model.max_device_top_k),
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

    def _remove(self, req_id: str) -> None:
        req = self.requests.pop(req_id, None)
        if req is not None:
            self.free_slots.append(req.slot)

    def commit(self, req: Request, pos: int, token: int) -> None:
        """Record a device-sampled token once the host has read it."""
        if self.requests.get(req.req_id) is not req:
            return  # finished, preempted, or replaced by a continuation
        req.tokens[pos] = token
        if req.pending == pos:
            req.pending = -1

    # -- execution ---------------------------------------------------------

    def execute(self, out: SchedulerOutput) -> ModelRunnerOutput | None:
        self.update(out)
        if out.total_num_scheduled_tokens == 0:
            return EMPTY_MODEL_RUNNER_OUTPUT
        # Rows by slot: a request keeps its place among the rows that stay.
        req_ids = sorted(out.num_scheduled_tokens, key=lambda r: self.requests[r].slot)
        batch = self._batch(req_ids, out.num_scheduled_tokens)
        self.step = _Step(req_ids, batch, self.model.execute(batch))
        return None

    def _batch(self, req_ids: list[str], scheduled: dict[str, int]) -> Batch:
        reqs = [self.requests[r] for r in req_ids]
        rows = len(reqs)
        starts = np.array([r.num_computed for r in reqs], dtype=np.int32)
        ends = starts + np.array([scheduled[r] for r in req_ids], dtype=np.int32)
        known = np.array([r.num_tokens for r in reqs], dtype=np.int32)
        if np.any(ends > known):
            raise RuntimeError("a step reaches past the request's known tokens")
        sample = ends == known
        pending = np.array([r.pending == s for r, s in zip(reqs, starts, strict=True)])
        # The first token always comes from the host sampler, so whether a
        # prefix hit turns a prompt's last token into a decode row does not
        # change which sampler draws it.
        first = np.array([r.num_tokens == r.sampling.prompt_len for r in reqs])
        host = (np.array([r.host_sampled for r in reqs]) | first) & sample
        groups = len(reqs[0].block_ids)
        tables = []
        for g in range(groups):
            width = max(len(r.block_ids[g]) for r in reqs)
            table = torch.zeros(rows, max(width, 1), dtype=torch.int32)
            for i, r in enumerate(reqs):
                ids = r.block_ids[g]
                table[i, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
            tables.append(table)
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
            host_logits=host,
            device_sampling=device,
        )

    def sample(self, grammar: GrammarOutput | None) -> AsyncOutput:
        step, self.step = self.step, None
        if step is None:
            raise RuntimeError("sample_tokens without a submitted step")
        batch, out = step.batch, step.output
        tokens: list[list[int]] = [[] for _ in step.req_ids]
        logprobs = None
        if out.logit_rows:
            # Penalties and grammars read the previous tokens; read them first.
            for earlier in list(self.unresolved):
                earlier.resolve()
            if out.logits is None or out.logits.shape != (
                len(out.logit_rows),
                self.vocab,
            ):
                raise RuntimeError("the model's logits do not match its logit rows")
            logprobs = self._sample_host(step, out.logits, grammar, tokens)
        logit_rows = set(out.logit_rows)
        if not all(batch.sample[i] for i in logit_rows):
            raise RuntimeError("the model returned logits for a row that samples none")
        if not set(np.flatnonzero(batch.host_logits).tolist()) <= logit_rows:
            raise RuntimeError("the model returned no logits for a host-sampled row")
        device_rows = [
            i for i in range(batch.num_rows) if batch.sample[i] and i not in logit_rows
        ]
        device = []
        for i in device_rows:
            req = self.requests[step.req_ids[i]]
            device.append((i, req, req.num_tokens))
            req.pending = req.num_tokens
            req.num_tokens += 1
        if device_rows and out.device_tokens is None:
            raise RuntimeError("the model sampled no row on the device")
        output = AsyncOutput(self, step, tokens, device, logprobs)
        if device_rows:
            self.unresolved.append(output)
        return output

    def _sample_host(
        self,
        step: _Step,
        logits: torch.Tensor,
        grammar: GrammarOutput | None,
        tokens: list[list[int]],
    ) -> LogprobsLists | None:
        rows = step.output.logit_rows
        reqs = [self.requests[step.req_ids[i]] for i in rows]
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
