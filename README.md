# vllm-tenstorrent

A Tenstorrent backend for upstream vLLM. It plugs into vLLM as a platform, runs a Model Runner V2 style runner without CUDA, and works with vLLM's Rust frontend. Models live in their own packages and register under the `vllm_tenstorrent.models` entry point; [tt-models](https://github.com/Stanley5249/tt-models) provides Gemma 4 26B-A4B on an N300.

    pixi install                       # installs the vLLM main wheel (empty target, Rust frontend)
    pixi run pytest                    # host tests with a fake model under the real engine
    VLLM_USE_RUST_FRONTEND=1 pixi run vllm serve <checkpoint> --language-model-only ...

A model package depends on this one and adds an entry point:

```toml
[project.entry-points."vllm_tenstorrent.models"]
Gemma4ForConditionalGeneration = "tt_models.models.gemma4.tenstorrent:Gemma4"
```

`additional_config={"tenstorrent": {"model": "module:Class"}}` overrides the lookup. The `tenstorrent` section is one flat mapping: the backend owns `model`, and a model class names a Pydantic model of its own keys in `config_type`. Unknown keys fail at startup.

Run `pixi global install just bun tombi` for development. Use `just ci` to check formatting, lint Python and TOML, check types and run host tests.

## Layout

| Path | What |
| --- | --- |
| `src/vllm_tenstorrent/model.py` | The model interface: `Model`, `Batch`, `StepOutput`, `MeshSpec` |
| `src/vllm_tenstorrent/runner.py` | Request state, step batches, async outputs |
| `src/vllm_tenstorrent/sampler.py` | Host sampler for what the device sampler does not do |
| `src/vllm_tenstorrent/worker.py`, `platform.py`, `device.py` | vLLM worker and platform, mesh lifetime |
| `src/vllm_tenstorrent/testing.py` | `FakeModel`, a host-only model that checks the runner contract |
| `scripts/bench_agentic.py` | Multi-turn agentic serving benchmark |

[docs/design.md](docs/design.md) explains the design and its limitations; [docs/performance.md](docs/performance.md) has the measurements against the previous backend.

## License

MIT or Apache-2.0, at your option.
