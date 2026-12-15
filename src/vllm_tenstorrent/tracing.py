"""The engine's events on the flight recorder's timeline.

tt-metal's flight recorder puts host and device work of one process on one
clock. This module adds what only the engine knows: which requests a step ran,
how long they waited, and what the scheduler did between steps.
docs/design.md#profiling lists the events.

The worker enables this when it opens a mesh, so host-only models and tests
never import ttnn. Without `TT_METAL_FLIGHT_RECORDER`, or with a ttnn build
that has no recorder, every call returns at once.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Any

_recorder: Any = None  # ttnn's recorder bindings, once enabled

type Args = tuple[int, ...]


def enable() -> None:
    global _recorder  # noqa: PLW0603 - one switch per process
    from ttnn import _ttnn

    recorder = getattr(_ttnn, "flight_recorder", None)
    _recorder = recorder if recorder is not None and recorder.enabled() else None


def _padded(args: Args) -> list[int]:
    return [*args, 0, 0, 0, 0][:4]


@contextmanager
def span(
    name: str, describe: Callable[[], tuple[Args, str]] | None = None
) -> Generator[None]:
    """Record the block. `describe` returns its numbers and text afterwards."""
    recorder = _recorder
    if recorder is None:
        yield
        return
    start = recorder.now_ns()
    try:
        yield
    finally:
        end = recorder.now_ns()
        args, text = describe() if describe is not None else ((), "")
        recorder.span(name, start, end, _padded(args), text)


def instant(name: str, args: Args = (), text: str = "") -> None:
    """Record a moment."""
    if _recorder is not None:
        _recorder.instant(name, _padded(args), text)
