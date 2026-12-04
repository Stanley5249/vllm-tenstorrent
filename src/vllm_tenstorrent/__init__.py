"""Tenstorrent platform plugin for vLLM."""


def platform_plugin() -> str:
    """Activate the platform wherever the package is installed.

    An `empty` vLLM build has no other platform, and the models decide which
    devices to open.
    """
    return "vllm_tenstorrent.platform.TTPlatform"
