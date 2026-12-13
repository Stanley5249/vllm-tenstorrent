"""Tracy annotations of the engine's steps.

A Tracy capture of EngineCore shows each step that schedules tokens as a
frame with zones for the runner, the model call, host sampling and the wait
for device tokens, alongside TTNN operations and
the device timeline. Zone names carry the step's scheduler output, so the
timeline shows what each step ran. docs/design.md#profiling lists them.

The worker enables this when it opens a mesh, so host-only models and tests
never import ttnn. With a ttnn build without Tracy the calls do nothing. With
tt-metal's Tracy build and no capture attached, a zone costs about 0.1 µs.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

_profiler: Any = None  # ttnn's profiler bindings, once enabled


def enable() -> None:
    global _profiler  # noqa: PLW0603 - one switch per process
    from ttnn._ttnn import profiler

    _profiler = profiler


@contextmanager
def zone(kind: str, name: Callable[[], str] | None = None) -> Generator[None]:
    """Record the block as a zone of `kind`, shown as `name()` when given.

    Tracy groups zone statistics by `kind`; `name` labels one instance.
    """
    profiler = _profiler
    if profiler is None:
        yield
        return
    profiler.start_tracy_zone(__file__, kind, 0)
    try:
        yield
    finally:
        profiler.stop_tracy_zone(name() if name is not None else "")


def frame() -> None:
    """Start a new Tracy frame: one engine step."""
    if _profiler is not None:
        _profiler.tracy_frame()


def message(text: str) -> None:
    """Add a Tracy message."""
    if _profiler is not None:
        _profiler.tracy_message(text)
