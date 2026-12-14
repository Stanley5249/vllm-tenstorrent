import logging
from io import StringIO

import pytest

from vllm_tenstorrent import platform, runner, worker


@pytest.mark.parametrize("logger", [platform.logger, runner.logger, worker.logger])
def test_plugin_follows_vllm_logging(
    logger: logging.Logger,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    parent = logging.getLogger("vllm")
    monkeypatch.setattr(parent, "handlers", [handler])
    with caplog.at_level(logging.INFO, logger="vllm"):
        logger.debug("hidden")
        logger.info("open")
        logger.warning("close")
    assert stream.getvalue() == "INFO open\nWARNING close\n"
