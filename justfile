set default-list

# Format every source file.
[parallel]
fmt: _oxfmt (_ruff "format") _just-fmt

# Format, then apply the linter's automatic fixes.
fix: fmt (_ruff "check" "--fix")

# Lint Python and TOML.
lint: (_ruff "check" "--output-format=concise")
    tombi --quiet lint

# Type-check Python against the runtime environment.
typecheck:
    pixi run pyrefly check --progress-bar=no --output-format=min-text

# Fast local gate: format checks, lint and type check.
[parallel]
check: (_oxfmt "--check") (_ruff "format" "--check") (_just-fmt "--check") lint typecheck

# Host tests; `pixi run pytest -m device` runs the device ones.
test:
    pixi run pytest --quiet

# Everything CI would run: the gate and the host tests.
ci: check test

_ruff *args:
    pixi run ruff --quiet {{ args }}

_oxfmt *args:
    bunx oxfmt@latest {{ args }}

_just-fmt *args:
    just --fmt {{ args }}
