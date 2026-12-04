"""Runner state for scheduler outputs that `LLM` cannot easily produce."""

from types import SimpleNamespace
from typing import cast

import numpy as np
from vllm.config import VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)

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
