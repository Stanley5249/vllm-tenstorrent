"""The vLLM platform: configuration checks and the worker class."""

from typing import TYPE_CHECKING, override

import torch
from vllm.logger import init_logger
from vllm.platforms.interface import Platform, PlatformEnum

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.inputs import EngineInput
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
else:
    VllmConfig = EngineInput = PoolingParams = SamplingParams = object

logger = init_logger(__name__)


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

        if vllm_config.speculative_config is not None:
            raise ValueError("speculative decoding is not supported")
        if vllm_config.lora_config is not None:
            raise ValueError("LoRA is not supported")
        model = vllm_config.model_config
        if model is not None and model.runner_type != "generate":
            raise ValueError("only generative models are supported")
        if model is not None and model.logprobs_mode != "raw_logprobs":
            raise ValueError("only raw_logprobs is supported")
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

        del processed_inputs
        if not isinstance(params, SamplingParams):
            raise TypeError("only sampling requests are supported")
        if params.prompt_logprobs is not None:
            raise ValueError("prompt_logprobs is not supported")
        if params.bad_words:
            raise ValueError("bad_words is not supported")
        if params.logprob_token_ids is not None:
            raise ValueError("logprob_token_ids is not supported")
        if params.logprobs is not None and params.logprobs < 0:
            raise ValueError("logprobs of the whole vocabulary are not supported")
