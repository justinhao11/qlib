# CLAUDE.md - Qlib Development Guide

## Project Overview

Qlib (package name: `pyqlib`) is Microsoft's open-source quantitative research platform for AI-oriented quantitative investment. It covers the full ML pipeline for quantitative research: data processing, model training, backtesting, and online serving. Licensed under MIT.

- **Python versions**: 3.8 - 3.12
- **Platforms**: Linux, Windows, macOS
- **CLI entry point**: `qrun` (maps to `qlib.cli.run:run`)

## Repository Structure

```
qlib/                   # Main Python package
  data/                 # Data providers, caching, expressions, storage backends
    _libs/              # Cython extensions (rolling.pyx, expanding.pyx)
    dataset/            # DataHandler, loaders, processors
    storage/            # File-based storage backends
  model/                # Base model abstractions, ensembles, risk models, meta-learning
  backtest/             # Exchange simulation, accounts, positions, order execution
  strategy/             # Trading strategy base classes
  workflow/             # Experiment management (MLflow integration), recorders
    online/             # Online model serving
    task/               # Task management and generation
  rl/                   # Reinforcement learning framework
  contrib/              # Community models, strategies, data handlers, reporting
    model/              # Pre-built models (LSTM, Transformer, LightGBM, etc.)
    strategy/           # Signal-based and rule-based strategies
  cli/                  # Command-line interface (qrun)
  utils/                # Serialization, file ops, parallel processing, time utils
  config.py             # Config system (QSettings with pydantic-settings)
  constant.py           # Region constants (REG_CN, REG_US, REG_TW)
examples/               # Benchmarks (27+ models), tutorials, notebooks
scripts/                # Data collection, dumping, and validation utilities
tests/                  # Test suite (pytest)
docs/                   # Sphinx documentation (hosted on ReadTheDocs)
```

### Key Singletons

- `C` - Global configuration (`qlib.config.C`)
- `D` - Data provider instance
- `H` - Cache instance (`qlib.data.cache.H`)
- `R` - Experiment recorder (`qlib.workflow.R`)

## Build & Install

### Prerequisites (Cython Extensions)

The project requires compiling two Cython C++ extensions before use:

```bash
make prerequisite    # Builds qlib/data/_libs/rolling.so and expanding.so
```

### Installation Commands

```bash
make install         # prerequisite + editable install (pip install -e .)
make dev             # prerequisite + all optional dependencies
```

### Optional Dependency Groups

```bash
pip install -e .[dev]       # pytest, statsmodels
pip install -e .[rl]        # tianshou, torch (numpy<2.0.0)
pip install -e .[lint]      # black, pylint, mypy, flake8, nbqa
pip install -e .[docs]      # sphinx, sphinx_rtd_theme
pip install -e .[test]      # yahooquery, baostock
pip install -e .[analysis]  # plotly, statsmodels
pip install -e .[package]   # twine, build
```

## Testing

### Running Tests

```bash
cd tests
python -m pytest . -m "not slow" --durations=0    # Standard tests
python -m pytest . -m "slow" --durations=0         # Slow tests only
```

### Test Structure

Tests live in `tests/` with `pytest.ini` configuration:
- **Markers**: `slow` for long-running tests (deselected by default in CI)
- **RL tests**: Only collected on Linux (skipped on other platforms via `conftest.py`)
- **CI retries**: Tests are retried up to 3 times in GitHub Actions

Key test files:
- `test_all_pipeline.py` - Full pipeline integration test (required for PRs)
- `test_contrib_model.py` / `test_contrib_workflow.py` - Contrib module tests
- `test_dump_data.py` / `test_get_data.py` - Data operations
- `test_pit.py` - Point-in-time database tests
- Subdirectories: `backtest/`, `data_mid_layer_tests/`, `misc/`, `model/`, `ops/`, `rl/`, `storage_tests/`

### Test Data

CI downloads test data before running tests:
```bash
python scripts/get_data.py qlib_data --name qlib_data_simple --target_dir ~/.qlib/qlib_data/cn_data --interval 1d --region cn
python scripts/get_data.py download_data --file_name rl_data.zip --target_dir tests/.data/rl
```

## Linting & Code Quality

### Running All Linters

```bash
make lint    # Runs: black, pylint, flake8, mypy, nbqa (in sequence)
```

### Individual Linters

```bash
make black       # Format check: black . -l 120 --check --diff
make pylint      # Lint qlib/ and scripts/ (many rules disabled, see Makefile)
make flake8      # flake8 --ignore=E501,F541,E266,E402,W503,E731,E203
make mypy        # Type checking (most modules excluded in .mypy.ini)
make nbqa        # Lint Jupyter notebooks with black + pylint
```

### Code Style Rules

- **Line length**: 120 characters (enforced by black)
- **Formatter**: black v23.7.0
- **Pre-commit hooks**: black + flake8 (configured in `.pre-commit-config.yaml`)

### Key flake8 Ignores

- `E501` - line too long (black handles this at 120 chars)
- `E402` - module level import not at top (sometimes necessary)
- `W503` - line break before binary operator (black formatting)
- `E731` - lambda expressions (sometimes needed)
- `__init__.py` files: additionally ignore `F401` (unused imports) and `F403` (star imports)

### mypy Configuration

Most of the codebase is excluded from mypy checking (see `.mypy.ini`). When adding new modules, follow existing patterns: `ignore_missing_imports = true`.

## Commit & PR Conventions

### Commit Message Format

Uses **Conventional Commits** (enforced by commitlint in CI):

```
<type>(<scope>): <description>
```

**Max header length**: 100 characters

**Allowed types**: `build`, `chore`, `ci`, `docs`, `feat`, `fix`, `perf`, `refactor`, `revert`, `style`, `test`

**Breaking changes**: Add `!` after type/scope or include `BREAKING CHANGE` in footer.

Examples:
```
fix(auth): correct login validation issue
feat(parser): add ability to parse arrays
feat(auth)!: remove support for old authentication method
```

### PR Requirements

- PR titles must follow the conventional commit format (validated by `lint_title.yml`)
- Must pass: `pytest tests/test_all_pipeline.py`
- New features require custom test scripts in `tests/`

## CI/CD

GitHub Actions workflows in `.github/workflows/`:

| Workflow | Trigger | Purpose |
|---|---|---|
| `test_qlib_from_source.yml` | Push/PR to main | Full test matrix (5 OS x 5 Python versions), lint, docs |
| `test_qlib_from_source_slow.yml` | Push/PR to main | Slow tests only (12h timeout) |
| `test_qlib_from_pip.yml` | Push/PR to main | Install from PyPI and test |
| `release.yml` | Push to main | release-please + manylinux wheel builds |
| `lint_title.yml` | PR events | Validate PR title format |
| `stale.yml` | Cron (every 3h) | Close stale issues/PRs |

### CI Lint Order

The CI runs lints in this order: black -> pylint -> flake8 -> mypy -> nbqa. Fix issues in this order.

## Architecture Patterns

### Configuration & Initialization

```python
import qlib
qlib.init(default_conf="client", provider_uri="~/.qlib/qlib_data/cn_data")
# Or from YAML:
qlib.init_from_yaml_conf("config.yaml")
# Or auto-detect:
qlib.auto_init()
```

Two modes: `client` (remote data) and `server` (local data).

### Instance-from-Config Pattern

Qlib heavily uses `init_instance_by_config()` to instantiate classes from YAML/dict configs:

```yaml
model:
  class: LGBModel
  module_path: qlib.contrib.model.gbdt
  kwargs:
    loss: mse
    num_leaves: 128
```

### Provider Pattern

Data access uses pluggable providers: `CalendarProvider`, `InstrumentProvider`, `FeatureProvider`, `ExpressionProvider`, `DatasetProvider`. Local and client implementations exist for each.

### Expression System

Composable expression DSL with operator overloading in `qlib/data/base.py` and operations in `qlib/data/ops.py`. Supports arithmetic, comparison, and logical operators on financial data fields.

### Workflow Recording

Uses context managers for experiment tracking (MLflow backend):

```python
with R.start(experiment_name="test"):
    R.log_params(**params)
    model.fit(dataset)
    R.save_objects(**{"model.pkl": model})
```

## Documentation

```bash
make docs-gen    # Build Sphinx docs (warnings are errors with -W flag)
```

Docs are hosted on ReadTheDocs. Source in `docs/` using Sphinx with `sphinx_rtd_theme`.

## Docker

```bash
# Build stable version
docker build -t qlib -f Dockerfile .

# Build from source (nightly)
docker build --build-arg IS_STABLE= -t qlib:nightly -f Dockerfile .
```

## Common Development Tasks

### Adding a New Model

1. Create model class in `qlib/contrib/model/` inheriting from `Model` or `ModelFT`
2. Add a YAML workflow config in `examples/benchmarks/<ModelName>/`
3. Add tests if needed
4. Follow existing model patterns (see `qlib/contrib/model/gbdt.py` as reference)

### Adding New Data Operations

1. Define new expression ops in `qlib/data/ops.py`
2. Register via `qlib/data/base.py` expression system
3. Test in `tests/ops/`

### Running a Workflow

```bash
qrun examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml
```

## Platform-Specific Notes

- **macOS**: LightGBM must be installed from source with libomp. Tests run with `OMP_NUM_THREADS=1` and related thread limits to prevent OpenMP conflicts.
- **Windows**: Requires `pywinpty` (installed as binary wheel via `make prerequisite`).
- **Linux**: Only platform where RL tests run.
