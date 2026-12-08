import numpy as np
import torch
from vllm.sampling_params import SamplingParams

from vllm_tenstorrent import sampler

VOCAB = 262_144  # Gemma's, where log_softmax rounds near ties together


def test_ranks_count_exact_ties_but_not_near_ties() -> None:
    logits = torch.full((2, VOCAB), -10.0)
    logits[0, 3] = logits[0, 7] = 0  # an exact tie
    logits[1, 3], logits[1, 7] = 0, -1e-8  # a near tie
    row = sampler.row_params(SamplingParams(temperature=0, logprobs=1), 1, VOCAB, 0)
    tokens, logprobs = sampler.sample(
        logits, [row, row], [torch.tensor([5])] * 2, [None, None]
    )
    assert tokens.tolist() == [3, 3]
    assert logprobs is not None
    assert logprobs.sampled_token_ranks.tolist() == [2, 1]
    assert np.array_equal(logprobs.logprob_token_ids[:, 0], [3, 3])


def test_grammar_masks_only_its_rows() -> None:
    logits = torch.zeros((2, 64))
    logits[:, 5] = 1  # the best token, which the grammar forbids in row 0
    mask = np.zeros(2, dtype=np.int32)
    mask[0] = 1 << 9  # row 0 may only emit token 9
    row = sampler.row_params(SamplingParams(temperature=0), 1, 64, 0)
    tokens, _ = sampler.sample(
        logits, [row, row], [torch.tensor([1])] * 2, [mask, None]
    )
    assert tokens.tolist() == [9, 5]


def test_verified_tokens_follow_the_target_distribution() -> None:
    torch.manual_seed(0)
    vocab = 8
    target = torch.randn(2, vocab)
    want = target[0].softmax(-1)
    draft = int(want.argmax())
    counts = torch.zeros(vocab)
    n = 4000
    for seed in range(n):
        row = sampler.row_params(SamplingParams(temperature=1.0), 1, vocab, seed)
        got, _ = sampler.verify(target.clone(), [draft], row, torch.tensor([1]), [])
        counts[got[0]] += 1
        assert got[0] == draft or len(got) == 1  # a rejection ends the step
    assert (counts / n - want).abs().max() < 0.03


def test_greedy_verification_accepts_the_argmax_prefix() -> None:
    logits = torch.zeros(3, 16)
    logits[0, 4] = logits[1, 6] = logits[2, 2] = 1
    row = sampler.row_params(SamplingParams(temperature=0, logprobs=0), 1, 16, 0)
    got, logprobs = sampler.verify(logits, [4, 7], row, torch.tensor([1]), [])
    assert got == [4, 6]
    assert logprobs is not None
    assert logprobs.logprob_token_ids[:, 0].tolist() == [4, 6]


def test_verification_masks_each_position_by_its_grammar() -> None:
    logits = torch.zeros(2, 64)
    logits[:, 5] = 1
    allow9 = np.array([1 << 9, 0], dtype=np.int32)
    row = sampler.row_params(SamplingParams(temperature=0), 1, 64, 0)
    got, _ = sampler.verify(logits, [5], row, torch.tensor([1]), [allow9, None])
    assert got == [9]  # the draft breaks the grammar, so it is rejected
