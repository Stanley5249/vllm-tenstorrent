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
