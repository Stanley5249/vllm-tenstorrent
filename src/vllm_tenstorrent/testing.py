"""A host-only model that checks the runner's contract, for tests.

Its KV cache stores token ids in vLLM's blocks, written and read through the
page tables of each step, and its logits depend only on the tokens it reads
back. So any wrong page table, prefix-cache block, chunk boundary or pending
token changes the output, and `reference_logits` gives the expected logits of
any token sequence. Rows that may sample on the device are sampled here with a
seed and position hash, as a device sampler would, and their tokens are
returned one call late through `device_tokens`. A pending token is taken from
the model's own copy, as a device would. Every other step also checks it
against the runner's reader, so both an early read inside a step and the
engine's later read are covered.
"""

import hashlib
from typing import ClassVar, Self

import numpy as np
import numpy.typing as npt
import torch
from pydantic import BaseModel, ConfigDict
from vllm.config import VllmConfig
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheLayerConfig

from vllm_tenstorrent.model import Batch, MeshSpec, StepOutput, model_settings

LAYERS = ("model.layers.0.self_attn", "model.layers.1.self_attn")
HEAD_SIZE = 64
MAX_TOP_K = 64


def _seed(*values: int) -> int:
    digest = hashlib.blake2b(np.array(values, dtype=np.int64).tobytes(), digest_size=8)
    return int.from_bytes(digest.digest(), "little") >> 1


def reference_logits(prefix: list[int] | torch.Tensor, vocab: int) -> torch.Tensor:
    """The logits after `prefix`: a function of its last 4 tokens and length."""
    tail = [int(t) for t in prefix[-4:]]
    g = torch.Generator().manual_seed(_seed(len(prefix), *tail))
    return torch.randn(vocab, generator=g) * 4


def device_sample(
    logits: torch.Tensor, temperature: float, top_k: int, seed: int, pos: int
) -> int:
    """Greedy, or top-k sampling seeded by the seed and position."""
    if temperature <= 0:
        return int(logits.argmax())
    top = torch.topk(logits / temperature, top_k)
    g = torch.Generator().manual_seed(_seed(seed, pos))
    return int(top.indices[torch.multinomial(top.values.softmax(-1), 1, generator=g)])


class FakeConfig(BaseModel):
    """FakeModel's keys of the tenstorrent section."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fake_kv_bytes: int = 64 * 2**20


class FakeModel:
    max_device_top_k = MAX_TOP_K
    config_type: ClassVar[type[BaseModel]] = FakeConfig

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.block_size = vllm_config.cache_config.block_size
        self.kv_bytes = model_settings(vllm_config, FakeConfig).fake_kv_bytes
        self.vocab = vllm_config.model_config.get_vocab_size()
        self.kv: npt.NDArray[np.int64] | None = None
        self.last: dict[int, int] = {}  # slot -> last device-sampled token
        self.steps = 0

    @classmethod
    def mesh_spec(cls, vllm_config: VllmConfig) -> MeshSpec | None:
        del vllm_config
        return None

    @classmethod
    def load(cls, vllm_config: VllmConfig, mesh: object) -> Self:
        del mesh
        return cls(vllm_config)

    def kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        spec = AttentionSpec(
            block_size=self.block_size,
            num_kv_heads=1,
            head_size=HEAD_SIZE,
            dtype=torch.bfloat16,
        )
        return {name: FullAttentionManager.layer_config(spec) for name in LAYERS}

    def kv_cache_memory(self) -> int:
        return self.kv_bytes

    def init_kv_cache(self, config: KVCacheConfig) -> None:
        if self.kv is not None:
            raise RuntimeError("the KV cache is set once")
        self.kv = np.full((config.num_blocks, self.block_size), -1, dtype=np.int64)

    def warmup(self) -> None:
        return

    def execute(self, batch: Batch) -> StepOutput:
        kv = self.kv
        if kv is None:
            raise RuntimeError("execute before init_kv_cache")
        bs = self.block_size
        table_of = batch.page_tables[0]
        logit_rows: list[int] = []
        logits: list[torch.Tensor] = []
        tokens = torch.full((batch.num_rows,), -1, dtype=torch.int32)
        for i in range(batch.num_rows):
            slot, end = int(batch.slots[i]), int(batch.ends[i])
            table = table_of[i]
            self._store(kv, batch, i, table)
            if not batch.sample[i]:
                continue
            blocks = table[: -(-end // bs)].numpy()
            prefix = kv[blocks].reshape(-1)[:end]
            if (prefix < 0).any():
                raise AssertionError(f"slot {slot} reads an unwritten position")
            row = reference_logits(torch.from_numpy(prefix), self.vocab)
            if batch.host_logits[i] or batch.device_sampling is None:
                logit_rows.append(i)
                logits.append(row)
                continue
            s = batch.device_sampling
            token = device_sample(
                row, float(s.temperature[i]), int(s.top_k[i]), int(s.seed[i]), end
            )
            tokens[i] = token
            self.last[slot] = token
        self.steps += 1
        device_tokens = None
        if len(logit_rows) < int(batch.sample.sum()):
            device_tokens = tokens.clone
        return StepOutput(
            logit_rows=logit_rows,
            logits=torch.stack(logits) if logits else None,
            device_tokens=device_tokens,
        )

    def _store(
        self, kv: npt.NDArray[np.int64], batch: Batch, i: int, table: torch.Tensor
    ) -> None:
        """Write row i's tokens to the KV cache through its page table."""
        slot, start, end = int(batch.slots[i]), int(batch.starts[i]), int(batch.ends[i])
        bs = self.block_size
        for p in range(start, end):
            token = int(batch.tokens[i][p])
            read = batch.pending[i]
            if p == start and read is not None:
                token = self.last[slot]
                if self.steps % 2 and read() != token:
                    raise AssertionError(f"slot {slot} reads a stale token")
            block = int(table[p // bs])
            if block == 0:
                raise AssertionError(
                    f"slot {slot} writes position {p} to the null block"
                )
            kv[block, p % bs] = token

    def close(self) -> None:
        self.kv = None
