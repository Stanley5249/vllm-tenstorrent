# vllm-tenstorrent

## Checks

- `pixi run ruff format --check`, `pixi run ruff check`, `pixi run pyrefly check`, and `pixi run pytest` run the host gates. The tests need a cached Gemma 4 tokenizer but no device.

## Configuration

Each setting has one owner:

1. vLLM's own settings use its CLI flags, YAML config files, and environment variables. Do not wrap them.
2. Backend and model settings go in vLLM's `additional_config["tenstorrent"]`, also from a config file. The section is flat: `TenstorrentConfig` in `model.py` owns the backend's keys, and each model class owns its keys through `config_type`. Both forbid unknown keys.
3. tt-metal and other dependencies use their own mechanisms, including the environment variables they document.
4. Add an environment variable of this repository only when none of the above fits, and prefix it with `VLLM_TT_`.

Use Pydantic for parsing, validation, and defaults. Declare every third-party package this code imports in `[project.dependencies]`.

## Upstream reuse

Prefer vLLM's and xgrammar's helpers over local copies, such as `xgrammar.apply_token_bitmask_inplace` for grammar masks. Keep a compatibility shim small, and note the upstream change that lets it go.
