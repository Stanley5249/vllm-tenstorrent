"""Opening and closing the mesh a model asked for."""

from typing import Any

from vllm_tenstorrent.model import MeshSpec


def open_mesh(spec: MeshSpec) -> Any:
    """Open the mesh, with the fabric set first when the spec names one."""
    import ttnn

    if spec.fabric is not None:
        ttnn.set_fabric_config(getattr(ttnn.FabricConfig, spec.fabric))
    kwargs = {}
    if spec.worker_l1_size is not None:
        kwargs["worker_l1_size"] = spec.worker_l1_size
    try:
        return ttnn.open_mesh_device(
            ttnn.MeshShape(*spec.shape),
            trace_region_size=spec.trace_region_size,
            num_command_queues=spec.num_command_queues,
            **kwargs,
        )
    except:
        _reset_fabric(spec)
        raise


def close_mesh(mesh: Any, spec: MeshSpec) -> None:
    import ttnn

    try:
        ttnn.close_mesh_device(mesh)
    finally:
        _reset_fabric(spec)


def _reset_fabric(spec: MeshSpec) -> None:
    import ttnn

    if spec.fabric is not None:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
