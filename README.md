# vllm-tenstorrent

Installing this package registers the Tenstorrent platform with vLLM. To serve Gemma 4 or Qwen4 on an N300, follow the [tt-models quick start](https://github.com/Stanley5249/tt-models).

## Run the host tests

[Install Pixi](https://pixi.prefix.dev/latest/installation/) and run the checks from this checkout. You can test the runner without a card or model weights.

```sh
pixi global install just bun tombi
pixi install
just ci
```

The [engine tests](tests/test_engine.py) use a fake model with vLLM's scheduler. They look for `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` in the default Hugging Face cache. Without that snapshot, `just ci` can pass with the engine tests skipped. The serving checkpoint has a different cache path.

## Register a model

Implement the [model interface](src/vllm_tenstorrent/model.py) in your package. Add vllm-tenstorrent as a dependency and register the Hugging Face architecture in `pyproject.toml`.

```toml
[project.entry-points."vllm_tenstorrent.models"]
Gemma4ForConditionalGeneration = "tt_models.models.gemma4.tenstorrent:Gemma4"
```

To override the lookup, pass `--additional-config '{"tenstorrent":{"model":"module:Class"}}'` to `vllm serve`. In Python, pass the same mapping as `additional_config`.

The backend reserves `model`. Set your model class's `config_type` attribute to the Pydantic class that validates the other keys. Unknown keys fail at startup.

See [how the runner works](docs/design.md) or [reproduce the Gemma 4 benchmarks](docs/performance.md).

## License

MIT or Apache-2.0, at your option.
