"""The runner under vLLM's real engine and scheduler, with the host-only FakeModel.

FakeModel's logits are a function of the tokens it reads back through the page
tables, so every expected output below is computed from `reference_logits`
alone: batching, chunking, prefix hits, preemption and async scheduling must not
change a token.
"""

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_tenstorrent import tracing
from vllm_tenstorrent.model import Batch, SpecStepOutput, StepOutput
from vllm_tenstorrent.platform import TTPlatform
from vllm_tenstorrent.runner import Runner
from vllm_tenstorrent.scheduler import AsyncGridScheduler, GridScheduler
from vllm_tenstorrent.testing import FakeModel, device_sample, reference_logits

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

HUB = Path.home() / ".cache/huggingface/hub"
# Any cached checkpoint with a tokenizer works; FakeModel reads no weights.
CHECKPOINT = next(
    iter(HUB.glob("models--google--gemma-4-26B-A4B-it*/snapshots/*")),
    None,
)
pytestmark = pytest.mark.skipif(CHECKPOINT is None, reason="no Gemma 4 tokenizer")
VOCAB = 262144


def make_llm(**kwargs: object) -> LLM:
    extra = {"model": "vllm_tenstorrent.testing:FakeModel"}
    extra.update(kwargs.pop("fake", {}))  # type: ignore[arg-type]
    args: dict[str, object] = {
        "max_model_len": 1024,
        "block_size": 16,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 64,
        "enable_prefix_caching": True,
        "language_model_only": True,
        "additional_config": {"tenstorrent": extra},
    }
    args.update(kwargs)
    return LLM(str(CHECKPOINT), **args)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def llm() -> LLM:
    return make_llm()


def greedy_reference(prompt: list[int], n: int) -> list[int]:
    seq = list(prompt)
    for _ in range(n):
        seq.append(int(reference_logits(seq, VOCAB).argmax()))
    return seq[len(prompt) :]


def prompts(count: int, length: int, shared: int = 0) -> list[list[int]]:
    g = torch.Generator().manual_seed(count * 1000 + length)
    head = torch.randint(10, 1000, (shared,), generator=g).tolist()
    return [
        head + torch.randint(10, 1000, (length - shared,), generator=g).tolist()
        for _ in range(count)
    ]


def generate(
    llm: LLM, batch: list[list[int]], params: SamplingParams
) -> list[list[int]]:
    outs = llm.generate(
        [{"prompt_token_ids": p} for p in batch], params, use_tqdm=False
    )
    return [list(o.outputs[0].token_ids) for o in outs]


GREEDY = SamplingParams(max_tokens=12, temperature=0, ignore_eos=True)


def test_greedy_matches_reference_with_chunks_and_concurrency(llm: LLM) -> None:
    # 150-token prompts in 64-token steps: chunked prefill next to decodes.
    batch = prompts(6, 150)
    assert generate(llm, batch, GREEDY) == [greedy_reference(p, 12) for p in batch]


def test_prefill_chunks_start_on_the_block_grid(
    llm: LLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    starts: list[int] = []
    execute = FakeModel.execute

    def spy(self: FakeModel, batch: Batch) -> StepOutput:
        multi = batch.ends - batch.starts > 1
        starts.extend(batch.starts[multi].tolist())
        return execute(self, batch)

    monkeypatch.setattr(FakeModel, "execute", spy)
    # Four 150-token prompts in 64-token steps next to decodes: the budget
    # left for a chunk is rarely a multiple of the 16-token block.
    generate(llm, prompts(4, 150), GREEDY)
    assert len(starts) > 4
    assert all(s % 16 == 0 for s in starts)


def test_tokens_are_read_before_a_prefill(
    llm: LLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    unread: dict[bool, list[int]] = {True: [], False: []}  # by step with a prefill
    execute = FakeModel.execute

    def spy(self: FakeModel, batch: Batch) -> StepOutput:
        prefills = bool((batch.ends - batch.starts > 1).any())
        unread[prefills].append(sum(p is not None for p in batch.pending))
        return execute(self, batch)

    monkeypatch.setattr(FakeModel, "execute", spy)
    # Six requests for four rows, so prefills start beside running decodes.
    batch = prompts(6, 150)
    params = [
        SamplingParams(max_tokens=n, temperature=0, ignore_eos=True)
        for n in (6, 9, 12, 15, 12, 12)
    ]
    llm.generate([{"prompt_token_ids": p} for p in batch], params, use_tqdm=False)
    assert not any(unread[True])
    assert any(unread[False])  # decodes still overlap the host


@pytest.mark.parametrize(
    ("flag", "kwargs"),
    [
        ("long-prefill-token-threshold", {"long_prefill_token_threshold": 8}),
        ("max-num-scheduled-tokens", {"max_num_scheduled_tokens": 8}),
    ],
)
def test_a_budget_below_the_grid_is_refused(
    flag: str, kwargs: dict[str, object]
) -> None:
    with pytest.raises(ValueError, match=flag):
        make_llm(**kwargs)


def test_multimodal_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="language-model-only"):
        make_llm(language_model_only=False)


@pytest.mark.parametrize(
    "params",
    [
        SamplingParams(max_tokens=4, prompt_logprobs=1),
        SamplingParams(max_tokens=4, logprob_token_ids=[1, 2]),
    ],
    ids=["prompt_logprobs", "logprob_token_ids"],
)
def test_the_scheduler_refuses_what_the_frontend_did_not_check(
    llm: LLM, params: SamplingParams, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The Rust frontend skips TTPlatform.validate_request.
    monkeypatch.setattr(TTPlatform, "validate_request", classmethod(lambda *_: None))
    [out] = llm.generate(
        [{"prompt_token_ids": prompts(1, 20)[0]}], params, use_tqdm=False
    )
    assert out.outputs[0].finish_reason == "error"
    assert list(out.outputs[0].token_ids) == []
    # The engine keeps serving.
    batch = prompts(2, 20)
    assert generate(llm, batch, GREEDY) == [greedy_reference(p, 12) for p in batch]


def test_prefix_hits_read_the_shared_blocks(llm: LLM) -> None:
    batch = prompts(4, 120, shared=96)
    first = generate(llm, batch[:1], GREEDY)
    rest = generate(llm, batch, GREEDY)
    assert first[0] == rest[0]
    assert rest == [greedy_reference(p, 12) for p in batch]


def test_seeded_device_sampling_is_batch_invariant(llm: LLM) -> None:
    batch = prompts(4, 40)
    params = SamplingParams(
        max_tokens=10, temperature=0.8, top_k=20, seed=7, ignore_eos=True
    )
    alone = [generate(llm, [p], params)[0] for p in batch]
    assert generate(llm, batch, params) == alone
    # Every token, the first one too, is FakeModel's device draw.
    for p, out in zip(batch, alone, strict=True):
        seq = list(p)
        for token in out:
            logits = reference_logits(seq, VOCAB)
            assert token == device_sample(logits, 0.8, 20, 7, len(seq))
            seq.append(token)


def test_logprobs_come_from_the_host_sampler(llm: LLM) -> None:
    (p,) = prompts(1, 30)
    params = SamplingParams(max_tokens=5, temperature=0, logprobs=3, ignore_eos=True)
    out = llm.generate([{"prompt_token_ids": p}], params, use_tqdm=False)[0].outputs[0]
    assert list(out.token_ids) == greedy_reference(p, 5)
    assert out.logprobs is not None
    seq = list(p)
    for token, entry in zip(out.token_ids, out.logprobs, strict=True):
        expected = reference_logits(seq, VOCAB).log_softmax(-1)
        assert entry is not None
        assert entry[token].logprob == pytest.approx(float(expected[token]), abs=1e-4)
        assert entry[token].rank == 1
        seq.append(token)


def test_logprob_widths_differ_within_a_step(llm: LLM) -> None:
    batch = prompts(3, 30)
    outs = llm.generate(
        [{"prompt_token_ids": p} for p in batch],
        [
            SamplingParams(max_tokens=4, temperature=0, logprobs=1, ignore_eos=True),
            GREEDY,
            SamplingParams(max_tokens=4, temperature=0, logprobs=3, ignore_eos=True),
        ],
        use_tqdm=False,
    )
    widths = [len(entry or {}) for entry in outs[0].outputs[0].logprobs or []]
    assert widths
    assert all(w in {1, 2} for w in widths)
    assert outs[1].outputs[0].logprobs is None
    for entry in outs[2].outputs[0].logprobs or []:
        assert len(entry or {}) in {3, 4}


def test_top_k_above_the_vocabulary_is_off(llm: LLM) -> None:
    (p,) = prompts(1, 20)
    params = SamplingParams(
        max_tokens=4, temperature=0.8, top_k=VOCAB + 1, seed=3, ignore_eos=True
    )
    assert len(generate(llm, [p], params)[0]) == 4


def test_host_and_device_rows_share_steps(llm: LLM) -> None:
    batch = prompts(3, 50)
    penalized = SamplingParams(
        max_tokens=12, temperature=0, repetition_penalty=1.3, ignore_eos=True
    )
    outs = llm.generate(
        [{"prompt_token_ids": p} for p in batch],
        [GREEDY, penalized, GREEDY],
        use_tqdm=False,
    )
    tokens = [list(o.outputs[0].token_ids) for o in outs]
    assert tokens[0] == greedy_reference(batch[0], 12)
    assert tokens[2] == greedy_reference(batch[2], 12)
    seq = list(batch[1])
    for token in tokens[1]:
        logits = reference_logits(seq, VOCAB)
        seen = torch.tensor(sorted(set(seq)))
        logits[seen] = torch.where(
            logits[seen] > 0, logits[seen] / 1.3, logits[seen] * 1.3
        )
        assert token == int(logits.argmax())
        seq.append(token)


def test_structured_output_is_enforced(llm: LLM) -> None:
    params = SamplingParams(
        max_tokens=20,
        temperature=0,
        structured_outputs=StructuredOutputsParams(choice=["yes", "no"]),
        # The grammar ends on Gemma's <end_of_turn>, which LLM does not stop on.
        stop_token_ids=[106],
        logprobs=1,
    )
    out = llm.generate(["Answer:"], params, use_tqdm=False)[0].outputs[0]
    assert out.text in {"yes", "no"}
    # As upstream, logprobs follow the grammar, so greedy tokens rank first.
    assert out.logprobs is not None
    for token, entry in zip(out.token_ids, out.logprobs, strict=True):
        assert entry is not None
        assert entry[token].rank == 1


@pytest.mark.parametrize("kind", ["greedy", "seeded_host"])
def test_preemption_resumes_with_the_same_tokens(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    preempted: set[str] = set()
    update = Runner.update

    def spy(self: Runner, out: SchedulerOutput) -> None:
        preempted.update(out.preempted_req_ids or ())
        update(self, out)

    monkeypatch.setattr(Runner, "update", spy)
    # 8 blocks of 16 tokens (one is the null block) for four requests that need
    # 5 blocks each: they cannot all run at once.
    small = make_llm(fake={"fake_kv_bytes": 8 * 2 * 16 * 64 * 2 * 2}, max_model_len=96)
    batch = prompts(4, 40)
    if kind == "greedy":
        params = SamplingParams(max_tokens=40, temperature=0, ignore_eos=True)
        expected = [greedy_reference(p, 40) for p in batch]
    else:
        # A penalty keeps the request on the host sampler, whose draws depend
        # only on the seed and the position.
        params = SamplingParams(
            max_tokens=40,
            temperature=0.8,
            seed=5,
            repetition_penalty=1.1,
            ignore_eos=True,
        )
        expected = [generate(small, [p], params)[0] for p in batch]
    preempted.clear()
    assert generate(small, batch, params) == expected
    assert preempted


class SpecModel(FakeModel):
    """Greedy FakeModel whose second draft of each step is wrong."""

    max_drafts: ClassVar[int] = 2

    def execute_speculative(
        self, batch: Batch, drafts: list[list[int]]
    ) -> SpecStepOutput:
        sampled: list[list[int]] = []
        proposed: list[list[int]] = []
        for tokens, draft, last in zip(batch.tokens, drafts, batch.sample, strict=True):
            made: list[int] = []
            if last:
                seq = tokens[: len(tokens) - len(draft)].tolist()
                for guess in [*draft, None]:
                    made.append(int(reference_logits(seq, self.vocab).argmax()))
                    seq.append(made[-1])
                    if guess != made[-1]:
                        break
                right = int(reference_logits(seq, self.vocab).argmax())
                wrong = int(reference_logits([*seq, right], self.vocab).argmin())
                proposed.append([right, wrong])
            else:
                proposed.append([])
            sampled.append(made)
        return SpecStepOutput(sampled, proposed)

    def finish_speculative(
        self, rows: list[int], tokens: list[list[int]]
    ) -> list[list[int]]:
        raise NotImplementedError


@dataclass
class Steps:
    """The steps that the events name, for each output the scheduler made."""

    events: list[tuple[str, list[int]]] = field(default_factory=list)
    outputs: list[SchedulerOutput] = field(default_factory=list)
    scheduled: list[int] = field(default_factory=list)  # the fourth number
    ran: dict[int, list[tuple[str, int]]] = field(default_factory=dict)  # by id

    def now_ns(self) -> int:
        return 0

    def span(self, name: str, _start: int, _end: int, args: list[int], _: str) -> None:
        self.events.append((name, args))

    def instant(self, name: str, args: list[int], _: str) -> None:
        self.events.append((name, args))

    def check(self) -> None:
        """Every schedule names the step its own output ran as, or none."""
        assert len(self.ran) == len(self.outputs) > 0
        for out, number in zip(self.outputs, self.scheduled, strict=True):
            ran = self.ran[id(out)]
            if out.total_num_scheduled_tokens == 0:
                assert (number, ran) == (0, [])
                continue
            assert number > 0
            assert ran[-1] == ("runner.execute", number - 1)
            assert ran[:-1] in ([], [("model.execute", number - 1)])
        numbers = [n for n in self.scheduled if n]
        assert len(set(numbers)) == len(numbers)

    def skipped(self) -> int:
        """The steps that ran no model."""
        return sum(len(ran) == 1 for ran in self.ran.values())


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> Steps:
    """Pair each schedule with its run by the output object, not by order."""
    seen = Steps()
    monkeypatch.setattr(tracing, "_recorder", seen)
    execute = Runner.execute

    def run(self: Runner, out: SchedulerOutput) -> object:
        first = len(seen.events)
        result = execute(self, out)
        assert id(out) not in seen.ran
        seen.ran[id(out)] = [
            (name, args[0])
            for name, args in seen.events[first:]
            if name in {"model.execute", "runner.execute"}
        ]
        return result

    def spy(schedule: Callable[..., SchedulerOutput]) -> Callable[..., SchedulerOutput]:
        def wrapped(self: Any, *args: Any) -> SchedulerOutput:
            out = schedule(self, *args)
            name, numbers = seen.events[-1]
            assert name == "scheduler.schedule"
            seen.outputs.append(out)  # keeps its id from being reused
            seen.scheduled.append(numbers[3])
            return out

        return wrapped

    monkeypatch.setattr(Runner, "execute", run)
    for cls in (GridScheduler, AsyncGridScheduler):
        monkeypatch.setattr(cls, "schedule", spy(cls.schedule))
    return seen


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_schedules_name_their_steps_past_empty_ones(
    steps: Steps, monkeypatch: pytest.MonkeyPatch, async_scheduling: bool
) -> None:
    monkeypatch.setattr(TTPlatform, "validate_request", classmethod(lambda *_: None))
    llm = make_llm(async_scheduling=async_scheduling)
    refused = SamplingParams(max_tokens=4, prompt_logprobs=1)
    for _ in range(2):
        # The scheduler never runs a refused request, so its schedule is empty.
        generate(llm, prompts(1, 20), refused)
        batch = prompts(6, 150)
        assert generate(llm, batch, GREEDY) == [greedy_reference(p, 12) for p in batch]
    steps.check()
    first, last = steps.scheduled.index(0), len(steps.scheduled)
    assert any(steps.scheduled[first:last])  # steps follow an empty schedule
    assert steps.skipped() == 0


def test_schedules_name_their_steps_across_preemption(steps: Steps) -> None:
    llm = make_llm(fake={"fake_kv_bytes": 8 * 2 * 16 * 64 * 2 * 2}, max_model_len=96)
    params = SamplingParams(max_tokens=40, temperature=0, ignore_eos=True)
    generate(llm, prompts(4, 40), params)
    assert any(out.preempted_req_ids for out in steps.outputs)
    steps.check()
    assert steps.skipped() == 0


@pytest.mark.parametrize("async_scheduling", [True, False])
def test_schedules_name_their_steps_with_drafts(
    steps: Steps, async_scheduling: bool
) -> None:
    llm = make_llm(
        fake={"model": f"{__name__}:SpecModel"},
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
        async_scheduling=async_scheduling,
    )
    batch = prompts(3, 100)
    assert generate(llm, batch, GREEDY) == [greedy_reference(p, 12) for p in batch]
    expected = greedy_reference(batch[0], 12)
    stop = SamplingParams(
        max_tokens=50, temperature=0, ignore_eos=True, stop_token_ids=[expected[6]]
    )
    assert generate(llm, batch[:1], stop) == [expected[:7]]
    assert generate(llm, batch[1:], GREEDY) == [
        greedy_reference(p, 12) for p in batch[1:]
    ]
    assert any(out.scheduled_spec_decode_tokens for out in steps.outputs)
    steps.check()
    # Async scheduling had sent one more step of the request that stopped.
    assert (steps.skipped() > 0) == async_scheduling


def test_engine_core_gets_time_to_close_the_mesh(llm: LLM) -> None:
    from vllm.v1.engine.utils import get_engine_process_shutdown_timeout

    from vllm_tenstorrent.platform import SHUTDOWN_WINDOW_S

    del llm  # the platform has configured an engine
    assert get_engine_process_shutdown_timeout(0, None) == SHUTDOWN_WINDOW_S


def test_engine_core_sigterm(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    from vllm.v1.engine.core_client import SyncMPClient

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    engine = make_llm()
    client = engine.llm_engine.engine_core
    assert isinstance(client, SyncMPClient)
    capfd.readouterr()
    client.shutdown()
    captured = capfd.readouterr()
    assert "signal=SIGTERM" in captured.out + captured.err
    assert "Traceback" not in captured.err
