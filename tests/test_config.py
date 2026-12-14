from types import SimpleNamespace
from typing import cast

import pytest
from pydantic import ValidationError
from vllm.config import VllmConfig

from vllm_tenstorrent import platform
from vllm_tenstorrent.model import resolve_model_class
from vllm_tenstorrent.testing import FakeModel

FAKE = "vllm_tenstorrent.testing:FakeModel"


def config(section: object) -> VllmConfig:
    return cast(
        "VllmConfig", SimpleNamespace(additional_config={"tenstorrent": section})
    )


def test_model_key_overrides_the_entry_points() -> None:
    assert resolve_model_class(config({"model": FAKE})) is FakeModel


def test_model_keys_go_to_the_model_schema() -> None:
    resolve_model_class(config({"model": FAKE, "fake_kv_bytes": 1024}))
    with pytest.raises(ValidationError, match="fake_kv_bytes"):
        resolve_model_class(config({"model": FAKE, "fake_kv_bytes": "big"}))


def test_unknown_keys_fail() -> None:
    with pytest.raises(ValidationError, match="kv_pool_gib"):
        resolve_model_class(config({"model": FAKE, "kv_pool_gib": 1}))


def test_section_must_be_a_mapping() -> None:
    with pytest.raises(TypeError, match="mapping"):
        resolve_model_class(config(["model"]))


def test_a_drain_timeout_replaces_the_shutdown_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.v1.engine.utils import get_engine_process_shutdown_timeout

    monkeypatch.setenv("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "120")
    assert get_engine_process_shutdown_timeout(0, 0) == 120
    # vLLM's API server passes --shutdown-timeout as both budgets.
    assert get_engine_process_shutdown_timeout(60, 60) == 60
    warnings: list[tuple[object, ...]] = []

    def warn(*args: object) -> None:
        warnings.append(args)

    monkeypatch.setattr(platform.logger, "warning", warn)
    for timeout in (0, 60):
        platform._check_shutdown(
            cast("VllmConfig", SimpleNamespace(shutdown_timeout=timeout))
        )
    assert len(warnings) == 1
