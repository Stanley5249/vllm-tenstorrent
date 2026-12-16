"""Runner state for scheduler outputs that `LLM` cannot easily produce."""

import gc
import weakref
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from vllm.config import VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

from vllm_tenstorrent import scheduler, tracing
from vllm_tenstorrent.model import Batch, SpecStepOutput
from vllm_tenstorrent.runner import Runner
from vllm_tenstorrent.testing import FakeModel

BLOCK = 16
VOCAB = 1000


def config(drafts: int = 0) -> VllmConfig:
    model = SimpleNamespace(get_vocab_size=lambda: VOCAB, max_model_len=64)
    return cast(
        "VllmConfig",
        SimpleNamespace(
            model_config=model,
            scheduler_config=SimpleNamespace(max_num_seqs=1),
            speculative_config=SimpleNamespace(num_speculative_tokens=drafts)
            if drafts
            else None,
            cache_config=SimpleNamespace(block_size=BLOCK),
            additional_config={},
        ),
    )


def prefill(
    params: SamplingParams | None = None,
    *,
    prompt: list[int] | None = None,
    block: int = 1,
) -> SchedulerOutput:
    if prompt is None:
        prompt = list(range(10, 18))
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs.append(
        NewRequestData(
            req_id="a",
            prompt_token_ids=prompt,
            mm_features=[],
            sampling_params=params or SamplingParams(temperature=0, max_tokens=8),
            pooling_params=None,
            block_ids=([block],),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=prompt,
        )
    )
    out.num_scheduled_tokens["a"] = out.total_num_scheduled_tokens = len(prompt)
    return out


def finish() -> SchedulerOutput:
    out = SchedulerOutput.make_empty()
    out.finished_req_ids.add("a")
    return out


def fresh_runner() -> Runner:
    cfg = config()
    model = FakeModel(cfg)
    model.kv = np.full((4, BLOCK), -1, dtype=np.int64)
    return Runner(cfg, model)


def sample_async(runner: Runner) -> AsyncModelRunnerOutput:
    output = runner.sample(None)
    assert isinstance(output, AsyncModelRunnerOutput)
    return output


def test_a_continuation_reuses_the_slot_and_ignores_late_tokens() -> None:
    runner = fresh_runner()

    first = list(range(10, 18))
    assert runner.execute(prefill(prompt=first)) is None
    stale = sample_async(runner)  # a device token, not read yet

    # vLLM re-admits a streaming continuation under the same id.
    longer = [*first, 99, 30, 31]
    assert runner.execute(prefill(prompt=longer, block=2)) is None
    sample_async(runner)
    assert runner.free_slots == []
    stale.get_output()
    assert runner.requests["a"].tokens[: len(longer)].tolist() == longer

    runner.update(finish())
    assert runner.free_slots == [0]


def decode(computed: int, drafts: tuple[int, ...] = ()) -> SchedulerOutput:
    out = SchedulerOutput.make_empty()
    out.scheduled_cached_reqs = CachedRequestData(
        req_ids=["a"],
        new_token_ids=[[]],
        new_block_ids=[None],
        num_computed_tokens=[computed],
        num_output_tokens=[computed - 7],
    )
    out.num_scheduled_tokens["a"] = out.total_num_scheduled_tokens = 1 + len(drafts)
    if drafts:
        out.scheduled_spec_decode_tokens["a"] = list(drafts)
    return out


def test_resolved_outputs_are_not_kept_alive_by_later_steps() -> None:
    runner = fresh_runner()
    runner.execute(prefill())
    previous = sample_async(runner)
    first = weakref.ref(previous)
    for computed in range(8, 14):
        runner.execute(decode(computed))
        current = sample_async(runner)
        previous.get_output()  # the engine reads step N after submitting N+1
        previous = current
    gc.collect()
    assert first() is None


def sample_speculative(runner: Runner) -> list[list[int]]:
    output = runner.sample(None)
    assert isinstance(output, ModelRunnerOutput)
    return output.sampled_token_ids


def test_speculative_acceptance_and_rejection_keep_request_history() -> None:
    cfg = config(drafts=1)

    class SpecModel(FakeModel):
        def execute_speculative(
            self, batch: Batch, drafts: list[list[int]]
        ) -> SpecStepOutput:
            known = batch.tokens[0].tolist()
            if not drafts[0]:
                assert known == list(range(10, 18))
                return SpecStepOutput([[18]], [[19]])
            if drafts[0] == [19]:
                assert known[-2:] == [18, 19]
                return SpecStepOutput([[19, 20]], [[21]])
            assert known[-3:] == [19, 20, 21]
            return SpecStepOutput([[22]], [[23]])

    runner = Runner(cfg, SpecModel(cfg))
    runner.execute(prefill())
    assert sample_speculative(runner) == [[18]]
    drafts = runner.take_draft_token_ids()
    assert drafts is not None
    assert drafts.draft_token_ids == [[19]]
    assert runner.take_draft_token_ids() is None

    for computed, draft, expected in [(8, 19, [19, 20]), (10, 21, [22])]:
        runner.execute(decode(computed, (draft,)))
        assert sample_speculative(runner) == [expected]
    assert runner.requests["a"].tokens[:12].tolist() == [*range(10, 21), 22]
    drafts = runner.take_draft_token_ids()
    assert drafts is not None
    assert drafts.draft_token_ids == [[23]]


def test_sampled_rows_are_verified_on_the_host() -> None:
    cfg = config(drafts=1)
    finished: list[tuple[list[int], list[list[int]]]] = []

    class SpecModel(FakeModel):
        def execute_speculative(
            self, batch: Batch, drafts: list[list[int]]
        ) -> SpecStepOutput:
            assert batch.host_logits[0]
            logits = torch.full((len(drafts[0]) + 1, VOCAB), -100.0)
            for i, token in enumerate([*drafts[0], 30]):
                logits[i, token] = 100.0  # the target is sure of each draft
            return SpecStepOutput([[]], [[]], [0], [logits])

        def finish_speculative(
            self, rows: list[int], tokens: list[list[int]]
        ) -> list[list[int]]:
            finished.append((rows, tokens))
            return [[31]]

    runner = Runner(cfg, SpecModel(cfg))
    runner.execute(prefill(SamplingParams(temperature=1.0, seed=3, max_tokens=8)))
    assert sample_speculative(runner) == [[30]]
    runner.execute(decode(8, (31,)))
    assert sample_speculative(runner) == [[31, 30]]
    assert finished == [([0], [[30]]), ([0], [[31, 30]])]
    drafts = runner.take_draft_token_ids()
    assert drafts is not None
    assert drafts.draft_token_ids == [[31]]


def test_a_speculative_model_samples_rows_within_its_top_k() -> None:
    cfg = config(drafts=1)
    seen: list[tuple[bool, int]] = []

    class SpecModel(FakeModel):
        def execute_speculative(
            self, batch: Batch, drafts: list[list[int]]
        ) -> SpecStepOutput:
            assert batch.device_sampling is not None
            assert drafts == [[]]
            seen.append(
                (bool(batch.host_logits[0]), int(batch.device_sampling.top_k[0]))
            )
            return SpecStepOutput([[30]], [[31]])

    runner = Runner(cfg, SpecModel(cfg))
    runner.execute(prefill(SamplingParams(temperature=1.0, top_k=20, max_tokens=8)))
    assert sample_speculative(runner) == [[30]]
    assert seen == [(False, 20)]


def test_the_host_verifies_only_the_drafts_that_have_logits() -> None:
    cfg = config(drafts=2)

    class SpecModel(FakeModel):
        def execute_speculative(
            self, batch: Batch, drafts: list[list[int]]
        ) -> SpecStepOutput:
            del batch
            logits = torch.zeros(1, self.vocab)
            logits[0, 19 if drafts[0] else 18] = 9
            return SpecStepOutput([[]], [[]], [0], [logits])

        def finish_speculative(
            self, rows: list[int], tokens: list[list[int]]
        ) -> list[list[int]]:
            del rows, tokens
            return [[19, 20]]

    runner = Runner(cfg, SpecModel(cfg))
    runner.execute(prefill(SamplingParams(temperature=0, logprobs=1, max_tokens=8)))
    sample_speculative(runner)
    runner.execute(decode(8, (19, 20)))
    assert sample_speculative(runner) == [[19]]


def test_prefix_hits_end_where_the_model_can_continue() -> None:
    class Model:
        def reusable_prefix(self, tokens: list[int], limit: int) -> int:
            assert tokens == [1, 2, 3]
            return min(limit, 128)

    def lookup(request: object, bound: int | None = None) -> tuple[str, int, int]:
        del request
        # the cache has no hit of 128 tokens, only a shorter one
        length = 320 if bound is None else 64
        asked.append(bound)
        return "blocks", length, 0

    asked: list[int | None] = []
    request = SimpleNamespace(all_token_ids=[1, 2, 3])
    look = scheduler.bounded(lookup)  # pyrefly: ignore[bad-argument-type]
    assert look(request)[1] == 320
    scheduler.bind(Model())
    try:
        assert look(request)[1] == 64
    finally:
        scheduler.bind(None)
    assert asked == [None, None, 128]


def test_async_steps_verify_the_models_own_drafts() -> None:
    cfg = config(drafts=2)
    seen: list[tuple[int, list[int]]] = []

    class SpecModel(FakeModel):
        def execute_speculative(
            self, batch: Batch, drafts: list[list[int]]
        ) -> SpecStepOutput:
            seen.append((int(batch.starts[0]), drafts[0]))
            if not drafts[0]:
                return SpecStepOutput([[18]], [[19, 20]])
            if drafts[0] == [19, 20]:
                return SpecStepOutput([[19, 7]], [[8, 9]])  # rejects 20
            return SpecStepOutput([[8, 9, 2]], [[3, 4]])  # 2 is the stop token

    runner = Runner(cfg, SpecModel(cfg))
    runner.execute(
        prefill(SamplingParams(temperature=0, max_tokens=50, stop_token_ids=[2]))
    )
    assert sample_speculative(runner) == [[18]]
    # vLLM counts every draft as accepted and sends placeholders.
    for computed in (8, 11, 14):
        runner.execute(decode(computed, (-1, -1)))
        tokens = sample_speculative(runner)
    assert seen == [(0, []), (8, [19, 20]), (10, [8, 9])]
    assert tokens == [[]]  # the request had stopped at token 2
    assert runner.requests["a"].tokens[:14].tolist() == [*range(10, 20), 7, 8, 9, 2]


class Recorder:
    """Keeps the events `tracing` sends to ttnn's recorder bindings."""

    def __init__(self) -> None:
        self.events: list[tuple[str, list[int], str]] = []
        self.clock = 0

    def now_ns(self) -> int:
        self.clock += 1
        return self.clock

    def span(
        self, name: str, start_ns: int, end_ns: int, args: list[int], text: str
    ) -> None:
        assert start_ns < end_ns
        self.events.append((name, args, text))

    def instant(self, name: str, args: list[int], text: str) -> None:
        self.events.append((name, args, text))


def run(runner: Runner) -> list[list[int]]:
    """One 8-token prefill and two decode steps; the tokens each step sampled."""
    runner.execute(prefill())
    outputs = [sample_async(runner)]
    for computed in (8, 9):
        runner.execute(decode(computed))
        outputs.append(sample_async(runner))
    runner.update(finish())
    return [o.get_output().sampled_token_ids[0] for o in outputs]


def test_events_describe_each_step_and_leave_tokens_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plain = run(fresh_runner())
    recorder = Recorder()
    monkeypatch.setattr(tracing, "_recorder", recorder)
    traced = run(fresh_runner())

    assert traced == plain
    events = recorder.events
    assert events[:4] == [
        ("request.scheduled", [0, 8, 0, 8], "a"),
        ("model.execute", [0, 0, 1, 8], "0:0-8"),
        ("runner.execute", [0, 0, 0, 0], ""),
        ("runner.sample", [0, 0, 0, 0], ""),
    ]
    assert ("model.execute", [2, 1, 0, 0], "0:9-10d") in events
    # FakeModel returns device tokens one step late; the next step reads them.
    assert ("runner.read_tokens", [0, 0, 0, 0], "") in events
    assert ("request.released", [0, 0, 0, 0], "a") in events


def test_disabled_tracing_calls_nothing() -> None:
    assert tracing._recorder is None
    with tracing.span("anything", lambda: pytest.fail("described while disabled")):
        tracing.instant("ignored")
