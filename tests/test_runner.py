"""Runner state for scheduler outputs that `LLM` cannot easily produce."""

import dataclasses
import gc
import weakref
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
from vllm.config import VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)

from vllm_tenstorrent import tracing
from vllm_tenstorrent.runner import Runner
from vllm_tenstorrent.testing import FakeModel

BLOCK = 16
VOCAB = 1000


def config(max_num_seqs: int) -> VllmConfig:
    model = SimpleNamespace(get_vocab_size=lambda: VOCAB, max_model_len=64)
    return cast(
        "VllmConfig",
        SimpleNamespace(
            model_config=model,
            scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
            cache_config=SimpleNamespace(block_size=BLOCK),
            additional_config={},
        ),
    )


def new(req_id: str, prompt: list[int], block: int) -> NewRequestData:
    return NewRequestData(
        req_id=req_id,
        prompt_token_ids=prompt,
        mm_features=[],
        sampling_params=SamplingParams(temperature=0, max_tokens=8),
        pooling_params=None,
        block_ids=([block],),
        num_computed_tokens=0,
        lora_request=None,
        prefill_token_ids=prompt,
    )


def step(
    reqs: list[NewRequestData], finished: set[str] | None = None
) -> SchedulerOutput:
    scheduled = {r.req_id: len(r.prefill_token_ids) for r in reqs}
    return SchedulerOutput(
        scheduled_new_reqs=reqs,
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens=scheduled,
        total_num_scheduled_tokens=sum(scheduled.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=finished or set(),
        free_encoder_mm_hashes=[],
    )


def test_a_continuation_reuses_the_slot_and_ignores_late_tokens() -> None:
    cfg = config(max_num_seqs=1)
    model = FakeModel(cfg)
    model.kv = np.full((4, BLOCK), -1, dtype=np.int64)
    runner = Runner(cfg, model)

    first = list(range(10, 18))
    assert runner.execute(step([new("a", first, 1)])) is None
    stale = runner.sample(None)  # a device token, not read yet

    # vLLM re-admits a streaming continuation under the same id.
    longer = [*first, 99, 30, 31]
    assert runner.execute(step([new("a", longer, 2)])) is None
    runner.sample(None)
    assert runner.free_slots == []
    stale.get_output()
    assert runner.requests["a"].tokens[: len(longer)].tolist() == longer

    runner.update(step([], finished={"a"}))
    assert runner.free_slots == [0]


def decode(req_id: str, computed: int) -> SchedulerOutput:
    cached = CachedRequestData(
        req_ids=[req_id],
        new_token_ids=[[]],
        new_block_ids=[None],
        num_computed_tokens=[computed],
        num_output_tokens=[computed - 7],
    )
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={req_id: 1},
        total_num_scheduled_tokens=1,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def test_resolved_outputs_are_not_kept_alive_by_later_steps() -> None:
    cfg = config(max_num_seqs=1)
    model = FakeModel(cfg)
    model.kv = np.full((4, BLOCK), -1, dtype=np.int64)
    runner = Runner(cfg, model)
    runner.execute(step([new("a", list(range(10, 18)), 1)]))
    previous = runner.sample(None)
    first = weakref.ref(previous)
    for computed in range(8, 14):
        runner.execute(decode("a", computed))
        current = runner.sample(None)
        previous.get_output()  # the engine reads step N after submitting N+1
        previous = current
    gc.collect()
    assert first() is None


def test_speculative_acceptance_and_rejection_keep_request_history() -> None:
    from vllm_tenstorrent.model import Batch, SpecStepOutput

    cfg = config(max_num_seqs=1)
    cfg.speculative_config = SimpleNamespace(num_speculative_tokens=1)  # type: ignore[assignment]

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
    runner.execute(step([new("a", list(range(10, 18)), 1)]))
    assert runner.sample(None).get_output().sampled_token_ids == [[18]]
    drafts = runner.take_draft_token_ids()
    assert drafts is not None
    assert drafts.draft_token_ids == [[19]]
    assert runner.take_draft_token_ids() is None

    for computed, draft, expected in [(8, 19, [19, 20]), (10, 21, [22])]:
        out = decode("a", computed)
        out.num_scheduled_tokens["a"] = 2
        out.total_num_scheduled_tokens = 2
        out.scheduled_spec_decode_tokens["a"] = [draft]
        runner.execute(out)
        assert runner.sample(None).get_output().sampled_token_ids == [expected]
    assert runner.requests["a"].tokens[:12].tolist() == [*range(10, 21), 22]
    drafts = runner.take_draft_token_ids()
    assert drafts is not None
    assert drafts.draft_token_ids == [[23]]


def test_sampled_rows_are_verified_on_the_host() -> None:
    import dataclasses

    import torch

    from vllm_tenstorrent.model import Batch, SpecStepOutput

    cfg = config(max_num_seqs=1)
    cfg.speculative_config = SimpleNamespace(num_speculative_tokens=1)  # type: ignore[assignment]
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
    sampled = dataclasses.replace(
        new("a", list(range(10, 18)), 1),
        sampling_params=SamplingParams(temperature=1.0, seed=3, max_tokens=8),
    )
    runner.execute(step([sampled]))
    assert runner.sample(None).get_output().sampled_token_ids == [[30]]
    out = decode("a", 8)
    out.num_scheduled_tokens["a"] = 2
    out.total_num_scheduled_tokens = 2
    out.scheduled_spec_decode_tokens["a"] = [31]
    runner.execute(out)
    assert runner.sample(None).get_output().sampled_token_ids == [[31, 30]]
    assert finished == [([0], [[30]]), ([0], [[31, 30]])]
    drafts = runner.take_draft_token_ids()
    assert drafts is not None
    assert drafts.draft_token_ids == [[31]]


def test_a_speculative_model_samples_rows_within_its_top_k() -> None:
    import dataclasses

    from vllm_tenstorrent.model import Batch, SpecStepOutput

    cfg = config(max_num_seqs=1)
    cfg.speculative_config = SimpleNamespace(num_speculative_tokens=1)  # type: ignore[assignment]
    seen: list[tuple[bool, int]] = []

    class SpecModel(FakeModel):
        max_device_top_k = 64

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
    sampled = dataclasses.replace(
        new("a", list(range(10, 18)), 1),
        sampling_params=SamplingParams(temperature=1.0, top_k=20, max_tokens=8),
    )
    runner.execute(step([sampled]))
    assert runner.sample(None).get_output().sampled_token_ids == [[30]]
    assert seen == [(False, 20)]


def test_async_steps_verify_the_models_own_drafts() -> None:
    from vllm_tenstorrent.model import Batch, SpecStepOutput

    cfg = config(max_num_seqs=1)
    cfg.speculative_config = SimpleNamespace(num_speculative_tokens=2)  # type: ignore[assignment]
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
    prompt = dataclasses.replace(
        new("a", list(range(10, 18)), 1),
        sampling_params=SamplingParams(
            temperature=0, max_tokens=50, stop_token_ids=[2]
        ),
    )
    runner.execute(step([prompt]))
    assert runner.sample(None).get_output().sampled_token_ids == [[18]]
    # vLLM counts every draft as accepted and sends placeholders.
    for computed in (8, 11, 14):
        out = decode("a", computed)
        out.num_scheduled_tokens["a"] = 3
        out.total_num_scheduled_tokens = 3
        out.scheduled_spec_decode_tokens["a"] = [-1, -1]
        runner.execute(out)
        tokens = runner.sample(None).get_output().sampled_token_ids
    assert seen == [(0, []), (8, [19, 20]), (10, [8, 9])]
    assert tokens == [[]]  # the request had stopped at token 2
    assert runner.requests["a"].tokens[:14].tolist() == [*range(10, 20), 7, 8, 9, 2]


class Recorder:
    """Records the calls `tracing` makes to ttnn's profiler bindings."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str]] = []
        self.open: list[str] = []

    def start_tracy_zone(self, source: str, kind: str, line: int) -> None:
        del source, line
        self.open.append(kind)

    def stop_tracy_zone(self, name: str = "") -> None:
        self.events.append((self.open.pop(), name))

    def tracy_message(self, text: str) -> None:
        self.events.append(("message", text))

    def tracy_frame(self) -> None:
        self.events.append(("frame", ""))


def run(runner: Runner) -> list[list[int]]:
    """One 8-token prefill and two decode steps; the tokens each step sampled."""
    runner.execute(step([new("a", list(range(10, 18)), 1)]))
    outputs = [runner.sample(None)]
    for computed in (8, 9):
        runner.execute(decode("a", computed))
        outputs.append(runner.sample(None))
    runner.update(step([], finished={"a"}))
    return [o.get_output().sampled_token_ids[0] for o in outputs]


def fresh_runner() -> Runner:
    cfg = config(max_num_seqs=1)
    model = FakeModel(cfg)
    model.kv = np.full((4, BLOCK), -1, dtype=np.int64)
    return Runner(cfg, model)


def test_zones_name_each_step_and_leave_tokens_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plain = run(fresh_runner())
    recorder = Recorder()
    monkeypatch.setattr(tracing, "_profiler", recorder)
    traced = run(fresh_runner())

    assert traced == plain
    assert recorder.open == []
    events = recorder.events
    assert events[:5] == [
        ("frame", ""),
        ("message", "request a scheduled: prompt 8; computed 0"),
        ("model.execute", "step 0: 0 decode; 1 prefill (8 tokens)"),
        ("runner.execute", "step 0"),
        ("runner.sample", "step 0"),
    ]
    assert ("model.execute", "step 2: 1 decode; 0 prefill (0 tokens)") in events
    # FakeModel returns device tokens one step late; the next step reads them.
    assert ("runner.read_tokens", "step 0") in events
    assert ("message", "request a released") in events
    assert events.count(("frame", "")) == 3


def test_disabled_tracing_calls_nothing() -> None:
    assert tracing._profiler is None
    with tracing.zone("anything", lambda: pytest.fail("name built while disabled")):
        tracing.frame()
        tracing.message("ignored")
