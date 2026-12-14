"""The worker: owns the mesh and the model, and hands steps to the runner."""

import faulthandler
import os
import signal
from typing import Any, override

import torch
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.tasks import SupportedTask
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheLayerConfig
from vllm.v1.outputs import AsyncModelRunnerOutput, DraftTokenIds, ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes, WorkerBase

from vllm_tenstorrent import device, scheduler, tracing
from vllm_tenstorrent.model import MeshSpec, Model, resolve_model_class
from vllm_tenstorrent.runner import Runner

logger = init_logger(f"vllm.{__name__}")


def _cleanup_cpu_torch(shutdown_ray: bool = False) -> None:
    from vllm.distributed import cleanup_dist_env_and_memory

    try:
        cleanup_dist_env_and_memory(shutdown_ray=shutdown_ray)
    except RuntimeError as error:
        if str(error) != "Cannot access accelerator device when none is available.":
            raise


# Prints every thread's Python stack to stderr, the server log, and keeps running.
STACK_SIGNAL = signal.SIGUSR1


def install_stack_dumps() -> None:
    """Print this process's Python stacks on a fatal signal and on `STACK_SIGNAL`.

    ttnn calls hold the GIL, so a step that hangs on the device also blocks
    vLLM's watchdog thread. faulthandler writes from its C signal handler
    instead: a client that sees the engine stop stepping can ask where it
    waits, and a SIGBUS or SIGSEGV leaves the op that faulted in the log.
    """
    if not faulthandler.is_enabled():
        faulthandler.enable(all_threads=True)
    if signal.getsignal(STACK_SIGNAL) != signal.SIG_DFL:
        return
    faulthandler.register(STACK_SIGNAL, all_threads=True, chain=False)
    logger.info("Send %s to pid %d to print its stacks", STACK_SIGNAL.name, os.getpid())


class TTWorker(WorkerBase):
    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
        **_: object,
    ) -> None:
        super().__init__(
            vllm_config, local_rank, rank, distributed_init_method, is_driver_worker
        )
        self.model_cls = resolve_model_class(vllm_config)
        self.mesh_spec: MeshSpec | None = None
        self.mesh: Any = None
        self.model: Model | None = None
        self.runner: Runner | None = None

    @override
    def init_device(self) -> None:
        from vllm.v1.engine import core

        # Remove when vLLM guards accelerator cache cleanup on CPU torch.
        # Only replace EngineCore's import, leaving torch and distributed intact.
        if not torch.accelerator.is_available():
            core.cleanup_dist_env_and_memory = _cleanup_cpu_torch

        self.device = torch.device("cpu")
        install_stack_dumps()
        set_random_seed(self.model_config.seed)
        spec = self.vllm_config.speculative_config
        if spec and spec.num_speculative_tokens > getattr(
            self.model_cls, "max_drafts", 1
        ):
            raise ValueError("the model does not support the requested MTP depth")
        self.mesh_spec = self.model_cls.mesh_spec(self.vllm_config)
        if self.mesh_spec is not None:
            logger.info("Opening a %s mesh", self.mesh_spec.shape)
            self.mesh = device.open_mesh(self.mesh_spec)
            try:
                tracing.enable()
            except:
                # EngineCore's cleanup guard starts after the executor exists.
                self.shutdown()
                raise

    @override
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        if load_dummy_weights:
            raise ValueError("dummy weights are not supported")
        try:
            with tracing.zone("worker.load_model"):
                self.model = self.model_cls.load(self.vllm_config, self.mesh)
            if self.vllm_config.speculative_config is not None and not callable(
                getattr(self.model, "execute_speculative", None)
            ):
                raise ValueError("the model does not support speculative decoding")
            self.runner = Runner(self.vllm_config, self.model)
        except:
            # EngineCore's cleanup guard starts after the executor exists.
            self.shutdown()
            raise

    def _model(self) -> Model:
        if self.model is None:
            raise RuntimeError("the model is not loaded")
        return self.model

    def _runner(self) -> Runner:
        if self.runner is None:
            raise RuntimeError("the model is not loaded")
        return self.runner

    @override
    def get_model(self) -> Any:
        return self._model()

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        return ("generate",)

    @override
    def get_kv_cache_layer_configs(self) -> dict[str, KVCacheLayerConfig]:
        return self._model().kv_cache_layer_configs()

    @override
    def get_supported_kv_cache_layouts(self) -> list[str]:
        # Models lay out their own device buffers and read only which layers
        # share a buffer from the plan. Layer-major, block-compact LBHNC lets
        # vLLM alias groups whose layers differ in heads and head size.
        return ["LBHNC"]

    def determine_available_memory(self) -> int:
        return self._model().kv_cache_memory()

    def initialize_from_config(self, kv_cache_config: KVCacheConfig) -> None:
        # The scheduler checks this too, but only after warmup and outside the
        # engine's cleanup guard; fail here first, before the mesh warms up.
        scheduler.check_config(kv_cache_config, self.vllm_config.scheduler_config)
        self._model().init_kv_cache(kv_cache_config)

    @override
    def compile_or_warm_up_model(self) -> CompilationTimes:
        with tracing.zone("worker.warmup"):
            self._model().warmup()
        if self.mesh is not None and os.environ.get("TT_METAL_DEVICE_PROFILER") == "1":
            # Warmup can fill the device profiler's buffer before the first
            # request. tt-metal reads the buffer again when the mesh closes.
            import ttnn

            ttnn.DiscardDeviceProfiler(self.mesh)
            tracing.message("warmup done: device profiler emptied")
            logger.info("Discarded the device profiler's warmup markers")
        set_random_seed(self.model_config.seed)
        return CompilationTimes(language_model=0.0, encoder=0.0)

    @override
    def execute_model(
        self, scheduler_output: SchedulerOutput
    ) -> ModelRunnerOutput | None:
        return self._runner().execute(scheduler_output)

    @override
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput:
        return self._runner().sample(grammar_output)

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self._runner().take_draft_token_ids()

    def update_max_model_len(self, max_model_len: int) -> None:
        self.model_config.max_model_len = max_model_len

    @override
    def check_health(self) -> None:
        return

    @override
    def shutdown(self) -> None:
        model, mesh, self.model, self.runner, self.mesh = (
            self.model,
            self.mesh,
            None,
            None,
            None,
        )
        try:
            if model is not None:
                model.close()
        finally:
            if mesh is not None and self.mesh_spec is not None:
                device.close_mesh(mesh, self.mesh_spec)
