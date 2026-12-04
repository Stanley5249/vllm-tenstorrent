"""The contract between the model runner and a model implementation.

The runner owns vLLM integration: request state, page tables, host sampling and
step outputs. A model owns its device programs and KV buffers, and decides how
to execute a step: which rows run as prefill passes, decode traces or anything
else. Models register a class per Hugging Face architecture under the
`vllm_tenstorrent.models` entry-point group.
"""

from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any, Protocol, Self

import numpy as np
import numpy.typing as npt
import torch
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig

ENTRY_POINT_GROUP = "vllm_tenstorrent.models"


@dataclass(frozen=True)
class MeshSpec:
    """The mesh a model needs; the worker opens it once and closes it at shutdown."""

    shape: tuple[int, int]
    fabric: str | None = None  # a ttnn.FabricConfig member name
    trace_region_size: int = 0
    worker_l1_size: int | None = None  # None keeps ttnn's default
    num_command_queues: int = 1


@dataclass(frozen=True)
class DeviceSampling:
    """Per-row sampling parameters for rows the model may sample on the device.

    Rows with `temperature` 0 are greedy. Seeds are always set: the runner
    draws one for requests without a seed.
    """

    temperature: npt.NDArray[np.float32]  # float32 [rows]
    top_k: npt.NDArray[np.int32]  # int32 [rows], 0 or -1 for none
    top_p: npt.NDArray[np.float32]  # float32 [rows]
    seed: npt.NDArray[np.int64]  # int64 [rows]


@dataclass(frozen=True)
class Batch:
    """One scheduler step as a ragged batch of request segments, in row order.

    Row i computes positions [starts[i], ends[i]) of the request in slot
    `slots[i]`, whose earlier positions are already in the KV cache.
    `tokens[i]` holds the request's tokens from position 0 to `ends[i]`.

    `pending[i]` marks a row whose input token, at `starts[i]`, is the token the
    model sampled on the device for the same slot in its previous step and the
    host has not read yet; `tokens[i][starts[i]]` is then meaningless. A model
    must resolve it, for example by replaying a decode step whose inputs it
    left on the device. Every other token is valid on the host.

    Rows with `sample[i]` produce a token: their last position is the end of
    the request's known tokens. `host_logits[i]` asks for the logits of such a
    row instead of a device-sampled token; a model may return logits for other
    sampled rows too. `device_sampling` is None when the model declared no
    device sampler.

    The arrays and tensors are the runner's and valid only during `execute`.
    A slot is free again once its request finishes or is preempted, and a new
    request may take it in the next step; a model keeps no per-slot state
    beyond what it needs to resolve pending tokens.
    """

    slots: npt.NDArray[np.int32]  # int32 [rows]
    starts: npt.NDArray[np.int32]  # int32 [rows]
    ends: npt.NDArray[np.int32]  # int32 [rows]
    tokens: list[torch.Tensor]  # int32 [ends[i]] per row, host
    pending: npt.NDArray[np.bool_]  # bool [rows]
    page_tables: list[torch.Tensor]  # per KV-cache group, int32 [rows, width]
    sample: npt.NDArray[np.bool_]  # bool [rows]
    host_logits: npt.NDArray[np.bool_]  # bool [rows]
    device_sampling: DeviceSampling | None

    @property
    def num_rows(self) -> int:
        return len(self.slots)


@dataclass
class StepOutput:
    """What a step produced for its sampled rows.

    `logit_rows` lists the rows whose logits the host samples, in batch order,
    and `logits` holds them as float32 [len(logit_rows), vocab]. Every other
    sampled row was sampled on the device: `device_tokens()` waits for the
    step and returns int32 [rows], whose entries for logit rows and unsampled
    rows are undefined. It is None when the step sampled no row on the device.

    The runner calls `device_tokens` once, possibly after one more `execute`,
    so its result must not come from a buffer that the next step overwrites.
    """

    logit_rows: list[int]
    logits: torch.Tensor | None
    device_tokens: Callable[[], torch.Tensor] | None = None


class Model(Protocol):
    """A model the runner drives, one instance per worker."""

    # Largest top-k the device sampler supports; 0 when it has none, and every
    # sampled row then asks for host logits.
    max_device_top_k: int

    @classmethod
    def mesh_spec(cls, vllm_config: VllmConfig) -> MeshSpec | None:
        """The mesh to open, or None for a model without a device (tests)."""
        ...

    @classmethod
    def load(cls, vllm_config: VllmConfig, mesh: Any) -> Self:
        """Load the weights onto the mesh."""
        ...

    def kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        """Every layer's KV cache spec and manager, as vLLM groups them."""
        ...

    def kv_cache_memory(self) -> int:
        """Bytes left for the KV cache, in the page sizes of the declared specs."""
        ...

    def init_kv_cache(self, config: KVCacheConfig) -> None:
        """Allocate the KV cache vLLM planned; called once."""
        ...

    def warmup(self) -> None:
        """Build programs and capture traces before the first request."""
        ...

    def execute(self, batch: Batch) -> StepOutput:
        """Run one step. May return before device-sampled tokens are ready."""
        ...

    def close(self) -> None:
        """Release traces and buffers before the mesh closes."""
        ...


def tenstorrent_config(vllm_config: VllmConfig) -> dict[str, Any]:
    """The `tenstorrent` section of vLLM's `additional_config`, or empty."""
    extra = vllm_config.additional_config
    if not isinstance(extra, dict):
        return {}
    section = extra.get("tenstorrent", {})
    return dict(section) if isinstance(section, dict) else {}


def resolve_model_class(vllm_config: VllmConfig) -> type[Model]:
    """The model class for the configured architecture.

    `additional_config["tenstorrent"]["model"]`, as "module:Class", overrides
    the entry points, for tests and experiments.
    """
    override = tenstorrent_config(vllm_config).get("model")
    if override:
        return _load(override)
    archs = vllm_config.model_config.architectures
    found = {ep.name: ep for ep in entry_points(group=ENTRY_POINT_GROUP)}
    for arch in archs:
        if arch in found:
            return found[arch].load()
    raise ValueError(
        f"no Tenstorrent model for {archs}; registered: {sorted(found)}. "
        f"Install a package that registers one under {ENTRY_POINT_GROUP!r}."
    )


def _load(qualname: str) -> type[Model]:
    import importlib

    module, _, name = qualname.partition(":")
    return getattr(importlib.import_module(module), name)
