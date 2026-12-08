"""Host sampling of the rows a model returns logits for.

Upstream's samplers are Triton (GPU) or C++ ops of the CPU build, neither of
which an `empty` vLLM build has, so this module implements the sampling
parameters in torch on the host. Rows arrive one per request, and a step holds
at most `max_num_seqs` of them, so the per-row loops are cheap next to the
vocabulary-wide tensor ops.
"""

import hashlib
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import torch
import xgrammar as xgr
from vllm.sampling_params import SamplingParams
from vllm.v1.outputs import LogprobsLists
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

_EPS = 1e-5


def unsupported(params: SamplingParams) -> str | None:
    """Why this sampler cannot serve the request, or None if it can."""
    if (
        params.prompt_logprobs is not None
        or params.prompt_logprob_token_ids is not None
    ):
        return "prompt_logprobs is not supported"
    if params.bad_words or params.bad_words_token_ids:
        return "bad_words is not supported"
    if params.logprob_token_ids is not None:
        return "logprob_token_ids is not supported"
    if params.logprobs is not None and params.logprobs < 0:
        return "logprobs of the whole vocabulary are not supported"
    return None


@dataclass
class RowParams:
    """A request's sampling parameters, normalized once when it is added."""

    params: SamplingParams
    prompt_len: int
    seed: int  # the request's seed, or a random one
    top_k: int  # -1 when top-k is off, also for top_k >= vocab
    stop_ids: list[int] = field(default_factory=list)

    @property
    def greedy(self) -> bool:
        return self.params.temperature < _EPS

    @property
    def num_logprobs(self) -> int:
        n = self.params.logprobs
        return -1 if n is None else n


def row_params(
    params: SamplingParams, prompt_len: int, vocab: int, seed: int
) -> RowParams:
    top_k = params.top_k if 0 < params.top_k < vocab else -1
    stop_ids = sorted(params.all_stop_token_ids) if params.min_tokens else []
    return RowParams(params, prompt_len, seed, top_k, stop_ids)


def generator(seed: int, position: int) -> torch.Generator:
    """The random state of one draw, from the seed and the token's position.

    A preempted request then draws the same tokens again when it resumes.
    """
    data = np.array([seed, position], dtype=np.int64).tobytes()
    digest = hashlib.blake2b(data, digest_size=8).digest()
    return torch.Generator().manual_seed(int.from_bytes(digest, "little") >> 1)


def device_top_k(model: object, drafts: int) -> int:
    """The largest top-k a model samples itself.

    That is its `max_device_top_k`, and with drafts at least 1: a speculative
    model always verifies greedy rows itself.
    """
    top_k = getattr(model, "max_device_top_k", 0)
    return max(top_k, 1) if drafts else top_k


def needs_host(row: RowParams, max_device_top_k: int) -> bool:
    """Whether every token of the request must be sampled on the host."""
    p = row.params
    top_k_ok = 0 < row.top_k <= max_device_top_k or row.greedy
    return (
        max_device_top_k == 0
        or not top_k_ok
        or p.logprobs is not None
        or p.min_p > _EPS
        or p.presence_penalty != 0
        or p.frequency_penalty != 0
        or p.repetition_penalty != 1
        or bool(p.logit_bias)
        or bool(p.allowed_token_ids)
        or bool(row.stop_ids)
        or p.structured_outputs is not None
    )


def sample(
    logits: torch.Tensor,
    rows: list[RowParams],
    histories: list[torch.Tensor],
    bitmasks: list[npt.NDArray[np.int32] | None],
) -> tuple[torch.Tensor, LogprobsLists | None]:
    """Sample one token per row.

    logits: float32 [n, vocab], modified in place. histories: each row's
    tokens so far, prompt first. bitmasks: each row's packed grammar bitmask
    (int32 words, bit i allows token i) or None.

    Returns the tokens int32 [n] and, when any row asks for logprobs, raw
    logprobs of the sampled token followed by the top ones, for every row.
    As upstream, the grammar masks the logits before the raw logprobs.
    """
    vocab = logits.shape[1]
    masked = [(i, mask) for i, mask in enumerate(bitmasks) if mask is not None]
    if masked:
        # Rows without a grammar keep an all-ones mask, and indices skips them.
        packed = torch.full((len(rows), len(masked[0][1])), -1, dtype=torch.int32)
        for i, mask in masked:
            packed[i] = torch.from_numpy(mask)
        indices = [i for i, _ in masked]
        xgr.apply_token_bitmask_inplace(
            logits, packed, vocab_size=vocab, indices=indices
        )
    raw = logits.clone() if any(r.num_logprobs >= 0 for r in rows) else None
    for i, (row, history) in enumerate(zip(rows, histories, strict=True)):
        _process(logits[i], row, history, vocab)
    tokens = torch.empty(len(rows), dtype=torch.int64)
    for i, (row, history) in enumerate(zip(rows, histories, strict=True)):
        x = logits[i]
        if row.greedy:
            tokens[i] = x.argmax()
            continue
        probs = _probs(x, row)
        tokens[i] = _draw(probs, generator(row.seed, len(history)))
    logprobs = None if raw is None else _logprobs(raw, tokens, rows)
    return tokens.to(torch.int32), logprobs


def verify(
    logits: torch.Tensor,
    draft: list[int],
    row: RowParams,
    history: torch.Tensor,
    bitmasks: list[npt.NDArray[np.int32] | None],
) -> tuple[list[int], LogprobsLists | None]:
    """Speculative verification of one request: accepted drafts, then one sampled token.

    logits: float32 [len(draft) + 1, vocab], the target's logits after the history and
    after each draft, modified in place. bitmasks: each position's grammar mask or None.
    The drafts are a deterministic proposal, so draft d at position i is accepted with
    probability p_i(d), and a rejection draws from p_i without d: the tokens are
    distributed as sampling from the target alone. A greedy request accepts the drafts
    that are the argmax.

    Returns the tokens and, if the request asks for them, each token's raw logprobs.
    """
    vocab = logits.shape[1]
    out: list[int] = []
    raws = []
    for i, x in enumerate(logits):
        mask = bitmasks[i] if i < len(bitmasks) else None
        if mask is not None:
            xgr.apply_token_bitmask_inplace(
                x[None], torch.from_numpy(mask)[None], vocab_size=vocab
            )
        if row.num_logprobs >= 0:
            raws.append(x.clone())
        seen = torch.cat([history, torch.tensor(out, dtype=history.dtype)])
        _process(x, row, seen, vocab)
        proposed = draft[i] if i < len(draft) else None
        if row.greedy:
            token = int(x.argmax())
        else:
            probs = _probs(x, row)
            g = generator(row.seed, len(seen))
            u = float(torch.rand(1, generator=g))
            if proposed is not None and u < float(probs[proposed]):
                token = proposed
            else:
                if proposed is not None:
                    probs[proposed] = 0
                token = _draw(probs, g)
        out.append(token)
        if token != proposed:
            break
    logprobs = None
    if raws:
        logprobs = _logprobs(torch.stack(raws), torch.tensor(out), [row] * len(out))
    return out, logprobs


def _probs(x: torch.Tensor, row: RowParams) -> torch.Tensor:
    """The sampling distribution: temperature, min-p, top-k and top-p."""
    x = x / row.params.temperature
    if row.params.min_p > _EPS:
        probs = x.softmax(-1)
        x.masked_fill_(probs < row.params.min_p * probs.max(), -torch.inf)
    k = torch.tensor([row.top_k]) if row.top_k > 0 else None
    p = torch.tensor([row.params.top_p]) if row.params.top_p < 1 else None
    return apply_top_k_top_p_pytorch(x[None], k, p)[0].softmax(-1)


def _draw(probs: torch.Tensor, g: torch.Generator) -> int:
    """A token drawn from probabilities, normalized or not.

    An exponential race: argmax(p / q) with q ~ Exp(1) draws from p.
    """
    q = torch.empty_like(probs).exponential_(generator=g)
    return int((probs / q).argmax())


def _process(
    x: torch.Tensor, row: RowParams, history: torch.Tensor, vocab: int
) -> None:
    p = row.params
    output = history[row.prompt_len :].long()
    if p.allowed_token_ids:
        allowed = torch.full_like(x, -torch.inf)
        ids = torch.tensor(p.allowed_token_ids)
        allowed[ids] = x[ids]
        x.copy_(allowed)
    if p.logit_bias:
        for token, bias in p.logit_bias.items():
            x[token] += bias
    if row.stop_ids and output.numel() < p.min_tokens:
        x[torch.tensor(row.stop_ids)] = -torch.inf
    if p.repetition_penalty != 1:
        seen = torch.zeros(vocab, dtype=torch.bool)
        seen[history.long()] = True
        r = p.repetition_penalty
        x[seen] = torch.where(x[seen] > 0, x[seen] / r, x[seen] * r)
    if p.frequency_penalty != 0 or p.presence_penalty != 0:
        counts = torch.bincount(output, minlength=vocab)[:vocab].to(x.dtype)
        x -= p.frequency_penalty * counts + p.presence_penalty * (counts > 0)


def _logprobs(
    raw: torch.Tensor, tokens: torch.Tensor, rows: list[RowParams]
) -> LogprobsLists:
    k = max(r.num_logprobs for r in rows)
    # Rank and order on the logits, as upstream does: log_softmax rounding
    # would turn near ties into ties.
    ranks = (raw >= raw.gather(1, tokens[:, None])).sum(-1)  # ties count
    ids = tokens[:, None]
    if k > 0:
        ids = torch.cat([ids, raw.topk(k, dim=-1).indices], 1)
    values = raw.log_softmax(-1).gather(1, ids)
    return LogprobsLists(
        ids.to(torch.int32).numpy(), values.numpy(), ranks.to(torch.int32).numpy()
    )
