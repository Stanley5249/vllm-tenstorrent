# vllm-tenstorrent

Use the [`tenstorrent` skill](https://github.com/Stanley5249/tt-skills/blob/main/skills/tenstorrent/SKILL.md) for device access, profiling and serving validation.

## Checks

- `just ci` runs the format checks, ruff, pyrefly and the host tests in about a minute, without a device. Without a cached Gemma 4 tokenizer, `test_engine.py` is skipped and vLLM's engine is untested, so check that the run reports no skipped tests.
- To check a change on the device before tt-models pins it, run tt-models' `scripts/suite.py` with `PYTHONPATH=<this checkout>/src`, so the server imports this checkout instead of the pinned copy. A change to the dependencies or entry points needs a real install instead.

## Configuration

Each setting has one owner:

1. vLLM's own settings use its CLI flags, YAML config files, and environment variables. Do not wrap them.
2. Backend and model settings go in vLLM's `additional_config["tenstorrent"]`, also from a config file. The section is flat: `TenstorrentConfig` in `model.py` owns the backend's keys, and each model class owns its keys through `config_type`. Both forbid unknown keys.
3. tt-metal and other dependencies use their own mechanisms, including the environment variables they document.
4. Add an environment variable of this repository only when none of the above fits, and prefix it with `VLLM_TT_`.

Use Pydantic for parsing, validation, and defaults. Declare every third-party package this code imports in `[project.dependencies]`.

## Upstream reuse

Prefer vLLM's and xgrammar's helpers over local copies, such as `xgrammar.apply_token_bitmask_inplace` for grammar masks. Keep a compatibility shim small, and note the upstream change that lets it go.

## Documentation

- Keep raw benchmark runs under `artifacts/`. Record the revision, command, conditions and comparison in [performance results](docs/performance.md). Keep model-specific evidence in the model package.
- Cite only files that a clean checkout contains.
