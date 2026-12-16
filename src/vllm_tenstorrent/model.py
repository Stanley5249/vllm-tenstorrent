"""The contract between the model runner and a model implementation.

The runner owns vLLM integration: request state, page tables, host sampling and
step outputs. A model owns its device programs and KV buffers, and decides how
to execute a step: which rows run as prefill passes, decode traces or anything
else. Models register a class per Hugging Face architecture under the
`vllm_tenstorrent.models` entry-point group.

Settings live in vLLM's `additional_config["tenstorrent"]`, one flat section.
`TenstorrentConfig` owns the backend's keys, and a model class may name a
Pydantic model of its own keys in `config_type`. The worker validates both at
startup, so an unknown key fails before the mesh opens.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any, ClassVar, Protocol, Self, runtime_checkable

import numpy as np
import numpy.typing as npt
import torch
from pydantic import BaseModel, ConfigDict
from vllm.config import VllmConfig
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig

ENTRY_POINT_GROUP = "vllm_tenstorrent.models"


class TenstorrentConfig(BaseModel):
    """The backend's keys of `additional_config["tenstorrent"]`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # A model class as "module:Class", overriding the entry points, for tests
    # and experiments.
    model: str | None = None


@dataclass(frozen=True)
class MeshSpec:
    """The mesh a model needs; the worker opens it once and closes it at shutdown."""

    shape: tuple[int, int]
    fabric: str | None = None  # a ttnn.FabricConfig member name
    trace_region_size: int = 0
    worker_l1_size: int | None = None  # None keeps ttnn's default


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

    `pending[i]` is set for a row whose input token, at `starts[i]`, was
    sampled on the device by an earlier step and not read by the host yet;
    `tokens[i][starts[i]]` is then meaningless. The model may take that token
    from its own device state, for example by replaying a decode step whose
    inputs that step left on the device, or call `pending[i]()`, which waits
    for the earlier step and returns the token. Every other token is valid.

    Rows with `sample[i]` produce a token: their last position is the end of
    the request's known tokens. `host_logits[i]` asks for the logits of such a
    row instead of a device-sampled token; a model may return logits for other
    sampled rows too. `device_sampling` is None when the model declared no
    device sampler.

    The arrays and tensors are the runner's and valid only during `execute`.
    A slot is free again once its request finishes or is preempted, and a new
    request may take it in the next step.
    """

    slots: npt.NDArray[np.int32]  # int32 [rows]
    starts: npt.NDArray[np.int32]  # int32 [rows]
    ends: npt.NDArray[np.int32]  # int32 [rows]
    tokens: list[torch.Tensor]  # int32 [ends[i]] per row, host
    pending: list[Callable[[], int] | None]  # [rows]
    page_tables: torch.Tensor  # int32 [groups, rows, width], 0-padded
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


@dataclass
class SpecStepOutput:
    """What a speculative step produced, per row in batch order.

    A row the model verified itself has its accepted drafts and target token in
    `sampled_tokens` and its next drafts in `draft_tokens`; it commits only the
    accepted prefix before drafting. A row in `logit_rows`, which includes every
    `host_logits` row, instead has empty lists and the target's logits of its
    verified positions in `logits`: float32 [n, vocab] per logit row, in
    `logit_rows` order. The first n - 1 drafts were verified, which may be fewer than
    the batch holds. The runner samples them and passes the tokens to
    `finish_speculative`. Unsampled rows have empty lists.
    """

    sampled_tokens: list[list[int]]
    draft_tokens: list[list[int]]
    logit_rows: list[int] = field(default_factory=list)
    logits: list[torch.Tensor] = field(default_factory=list)


class Model(Protocol):
    """A model the runner drives, one instance per worker."""

    # Largest top-k the device sampler supports; 0 when it has none, and every
    # sampled row then asks for host logits.
    max_device_top_k: int
    # The Pydantic model of this model's keys in the tenstorrent section; it
    # should forbid extra keys. Read them with `model_settings`.
    config_type: ClassVar[type[BaseModel]]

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


@runtime_checkable
class PrefixBound(Protocol):
    """A model with state that the KV blocks do not hold."""

    def reusable_prefix(self, tokens: Sequence[int], limit: int) -> int:
        """The longest prefix of at most `limit` tokens that the model can continue.

        `limit` is a prefix cache hit of a request with these tokens. The scheduler
        looks for a hit of the returned length instead, until both agree.
        """
        ...


class SpeculativeModel(Model, Protocol):
    """A model that drafts and verifies tokens, for `--speculative-config`.

    Its steps go through these two methods instead of `execute`.
    """

    max_drafts: ClassVar[int]  # the most drafts a step verifies per row

    def execute_speculative(
        self, batch: Batch, drafts: list[list[int]]
    ) -> SpecStepOutput:
        """Run a step whose row i verifies `drafts[i]`, the tokens after `starts[i]`."""
        ...

    def finish_speculative(
        self, rows: list[int], tokens: list[list[int]]
    ) -> list[list[int]]:
        """Commit the tokens the runner sampled for the last step's logit rows.

        `tokens[i]` holds the accepted drafts and one more token. Returns each
        row's next drafts.
        """
        ...


def check_speculative(model_cls: type[Model], drafts: int) -> None:
    """Refuse a model class that cannot verify `drafts` tokens per step."""
    hooks = ("execute_speculative", "finish_speculative")
    if not all(callable(getattr(model_cls, name, None)) for name in hooks):
        raise ValueError("the model does not support speculative decoding")
    if drafts > getattr(model_cls, "max_drafts", 0):
        raise ValueError("the model does not support the requested MTP depth")


def _split_section(vllm_config: VllmConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """The tenstorrent section's backend keys and model keys."""
    extra = vllm_config.additional_config
    section = extra.get("tenstorrent", {}) if isinstance(extra, dict) else {}
    if not isinstance(section, dict):
        raise TypeError('additional_config["tenstorrent"] must be a mapping')
    backend = TenstorrentConfig.model_fields
    own = {k: v for k, v in section.items() if k in backend}
    rest = {k: v for k, v in section.items() if k not in backend}
    return own, rest


def backend_settings(vllm_config: VllmConfig) -> TenstorrentConfig:
    """The backend's keys of the tenstorrent section, validated."""
    own, _ = _split_section(vllm_config)
    return TenstorrentConfig.model_validate(own)


def model_settings[T: BaseModel](vllm_config: VllmConfig, config_type: type[T]) -> T:
    """The model's keys of the tenstorrent section, validated by its schema."""
    _, rest = _split_section(vllm_config)
    return config_type.model_validate(rest)


def resolve_model_class(vllm_config: VllmConfig) -> type[Model]:
    """The model class for the configured architecture, with its keys validated.

    The `model` key overrides the entry points.
    """
    model_cls = _find_model_class(vllm_config)
    model_settings(vllm_config, model_cls.config_type)
    return model_cls


def _find_model_class(vllm_config: VllmConfig) -> type[Model]:
    override = backend_settings(vllm_config).model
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
