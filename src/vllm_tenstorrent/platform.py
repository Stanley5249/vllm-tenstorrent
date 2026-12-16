"""The vLLM platform: configuration checks and the worker class."""

import os
from typing import TYPE_CHECKING, override

import torch
from vllm.logger import init_logger
from vllm.platforms.interface import Platform, PlatformEnum

if TYPE_CHECKING:
    from vllm.config import ModelConfig, VllmConfig
    from vllm.inputs import EngineInput
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
else:
    ModelConfig = VllmConfig = EngineInput = PoolingParams = SamplingParams = object

logger = init_logger(f"vllm.{__name__}")

# Seconds EngineCore gets to close its mesh after vLLM asks it to stop.
SHUTDOWN_WINDOW_S = 120


class TTPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name: str = "tenstorrent"
    # Host tensors live on the CPU; models own their device buffers.
    device_type: str = "cpu"
    dispatch_key: str = "CPU"
    simple_compile_backend: str = "eager"

    @classmethod
    @override
    def import_kernels(cls) -> None:
        """Import nothing: an empty build has no vLLM kernels."""

    @classmethod
    @override
    def get_device_name(cls, device_id: int = 0) -> str:
        del device_id
        return cls.device_name

    @classmethod
    @override
    def manual_seed_all(cls, seed: int) -> None:
        """Seed nothing: host RNG is torch's CPU generator, seeded by the caller."""
        del seed

    @classmethod
    @override
    def is_pin_memory_available(cls) -> bool:
        return False

    @classmethod
    @override
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    @override
    def inference_mode(cls) -> torch.no_grad:  # pyrefly: ignore[bad-override]
        return torch.no_grad()

    @classmethod
    @override
    def update_block_size_for_backend(cls, vllm_config: VllmConfig) -> None:
        """Keep the block size: models declare their own KV cache specs."""

    @classmethod
    @override
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        from vllm.config import CompilationMode, CUDAGraphMode

        parallel = vllm_config.parallel_config
        if parallel.world_size != 1 or parallel.data_parallel_size != 1:
            raise ValueError(
                "one worker drives the whole mesh; tensor, pipeline and data "
                "parallelism are the model's own business"
            )
        if parallel.worker_cls == "auto":
            parallel.worker_cls = "vllm_tenstorrent.worker.TTWorker"
        parallel.distributed_executor_backend = "uni"
        # On shutdown, vLLM kills EngineCore after this window. The worker
        # must close the mesh first, which also reads the device profiler, or
        # the next process may find the card unusable.
        os.environ.setdefault(
            "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", str(SHUTDOWN_WINDOW_S)
        )
        _check_shutdown(vllm_config)

        scheduler = vllm_config.scheduler_config
        if scheduler.scheduler_cls is None:
            name = "GridScheduler"
            if scheduler.async_scheduling is not False:
                name = "AsyncGridScheduler"
            scheduler.scheduler_cls = f"vllm_tenstorrent.scheduler.{name}"

        compilation = vllm_config.compilation_config
        compilation.mode = CompilationMode.NONE
        compilation.cudagraph_mode = CUDAGraphMode.NONE
        compilation.cudagraph_capture_sizes = []

        _check_speculative(vllm_config)
        if vllm_config.lora_config is not None:
            raise ValueError("LoRA is not supported")
        if vllm_config.model_config is not None:
            _check_model(vllm_config.model_config)
        # Batch.pending marks one unread token per request: at most one step
        # may be in flight behind the one being scheduled.
        if vllm_config.scheduler_config.async_scheduling_depth != 2:  # noqa: PLR2004
            raise ValueError("async_scheduling_depth must be 2")

    @classmethod
    @override
    def validate_request(
        cls,
        processed_inputs: EngineInput,
        params: SamplingParams | PoolingParams,
    ) -> None:
        from vllm.sampling_params import SamplingParams

        from vllm_tenstorrent import sampler

        # The Python frontend calls this; the Rust frontend does not, so the
        # scheduler repeats the check (`scheduler._GridSplit.add_request`).
        del processed_inputs
        if not isinstance(params, SamplingParams):
            raise TypeError("only sampling requests are supported")
        if (reason := sampler.unsupported(params)) is not None:
            raise ValueError(reason)


def _check_shutdown(config: VllmConfig) -> None:
    """Warn when a drain timeout leaves the worker no time to close the mesh.

    vLLM gives EngineCore the shutdown window only with --shutdown-timeout 0.
    With a drain timeout, it kills EngineCore when the drain time runs out,
    which can come before the worker closes the mesh.
    """
    if config.shutdown_timeout > 0:
        logger.warning(
            "--shutdown-timeout %d drains requests within the same %d s after "
            "which vLLM kills EngineCore, so the worker may not close the mesh; "
            "use --shutdown-timeout 0 to abort requests and keep the %s s "
            "window of VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS",
            config.shutdown_timeout,
            config.shutdown_timeout,
            os.environ.get("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"),
        )


def _check_model(model: ModelConfig) -> None:
    if model.runner_type != "generate":
        raise ValueError("only generative models are supported")
    if model.logprobs_mode != "raw_logprobs":
        raise ValueError("only raw_logprobs is supported")
    # The runner passes token IDs only: no encoder inputs or embeddings.
    if model.supports_multimodal_inputs:
        raise ValueError(
            "multimodal inputs are not supported; pass --language-model-only"
        )
    if model.enable_prompt_embeds:
        raise ValueError("prompt embeddings are not supported")


def _check_speculative(config: VllmConfig) -> None:
    spec = config.speculative_config
    if spec is None:
        return
    # The model drafts by itself, from weights that come with the target.
    if spec.method not in ("mtp", "qwen4_exp_mtp", "dspark"):
        raise ValueError("only MTP and DSpark speculative decoding are supported")
