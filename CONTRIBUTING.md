# Contributing to AutoPTZ

**English** · [Português (Brasil)](CONTRIBUTING.pt-BR.md)

Thanks for helping! This guide covers local setup and the checks CI enforces.

## Setup

Requires **Python 3.12+**.

```bash
git clone https://github.com/AutoPTZ/autoptz
cd autoptz
python3.12 -m venv .venv            # at the repo root
source .venv/bin/activate           # Windows: .venv\Scripts\activate
python tools/install.py --dev --editable
pre-commit install                  # optional but recommended
```

## Quality gates (what CI runs)

Run these checks locally. CI runs tests on macOS, Windows and Linux and checks formatting and types on Linux.

```bash
ruff check autoptz/ tests/ tools/          # lint
ruff format --check autoptz/ tests/ tools/ # formatting
mypy autoptz/engine/runtime/ autoptz/config/   # strict types on the typed core
python -m pytest tests/ -q                 # unit tests
python -m autoptz --selftest               # smoke test
```

`pre-commit` runs ruff + ruff-format (and basic hygiene) on every commit, so
formatting never drifts. Run `pre-commit run --all-files` to apply it everywhere.

### Typing

`mypy` runs `--strict` on the typed core (`engine/runtime/`, `config/`). The UI
and pipeline are mid typing-migration and excluded in `pyproject.toml`; if you
fully type one of those modules, drop it from the exclude list. Tests aren't held
to strict annotations (see the `tests.*` mypy override).

## Conventions

- **Format/line length is owned by `ruff format`** (100 cols). Don't hand-wrap to
  fight it; run the formatter.
- **Match the surrounding code** — comment density, naming, and idioms.
- **Never hard-fail on a missing model/dep** — degrade to live-preview-only and
  log one actionable message (see existing `_log_*_once` helpers).
- **Cameras are addressed by UUID**, never list index.
- Large modules are being split into focused submodules (e.g.
  `engine/worker/`) — prefer adding new cohesive code in its own module over
  growing the giants.

## User-visible text and translations

Wrap UI strings in `QCoreApplication.translate("Context", "English text")` (see
[docs/translations.md](docs/translations.md)), then run `python tools/i18n.py update`,
translate the new entries in `autoptz/ui/translations/*.ts`, and run
`python tools/i18n.py release`. `tests/test_i18n.py` enforces this.

## Branching

`main` is the trunk. Branch from `main`, keep the suite green, and open a PR back
into `main`. Manual Release workflow runs build test artifacts. Publication requires pushing a `vX.Y.Z` or `vX.Y.Z-rcN` tag, which must match
`autoptz.__version__` (CI enforces this). See
[docs/architecture.md](docs/architecture.md) for the layout and
[docs/building.md](docs/building.md) for release/installer builds.
