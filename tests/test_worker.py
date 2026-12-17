import gc
import multiprocessing as mp
import os
import signal
import time
import weakref
from collections.abc import Sequence
from multiprocessing.synchronize import Event
from unittest.mock import Mock

import pytest

from vllm_tenstorrent import scheduler
from vllm_tenstorrent.worker import STACK_SIGNAL, TTWorker, install_stack_dumps


def spin_in_a_step(ready: Event) -> None:
    install_stack_dumps()
    ready.set()
    while True:
        time.sleep(0.01)


def test_the_stack_signal_prints_stacks_and_keeps_running(
    capfd: pytest.CaptureFixture[str],
) -> None:
    # spawn starts a fresh interpreter, so the child inherits no torch or ttnn state.
    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    child = ctx.Process(target=spin_in_a_step, args=(ready,))
    child.start()
    try:
        assert ready.wait(timeout=30)
        assert child.pid is not None
        os.kill(child.pid, STACK_SIGNAL)
        err = ""
        deadline = time.monotonic() + 5
        while "in spin_in_a_step" not in err and time.monotonic() < deadline:
            time.sleep(0.01)
            err += capfd.readouterr().err
        assert "in spin_in_a_step" in err
        assert child.is_alive()
    finally:
        child.kill()
        child.join()


def test_stack_dumps_leave_an_existing_handler_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("replaced the existing handler")

    monkeypatch.setattr(signal, "getsignal", Mock(return_value=signal.SIG_IGN))
    monkeypatch.setattr("faulthandler.register", unexpected)
    install_stack_dumps()


def test_shutdown_frees_the_model() -> None:
    """The model holds device buffers, and the process may go on without it."""

    class Model:
        def reusable_prefix(self, tokens: Sequence[int], limit: int) -> int:
            del tokens
            return limit

    model = Model()
    scheduler.bind(model)
    TTWorker.shutdown(Mock())
    gone = weakref.ref(model)
    del model
    gc.collect()
    assert gone() is None
