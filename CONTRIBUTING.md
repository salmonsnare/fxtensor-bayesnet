# Contributing to fxtensor-bayesnet

Thank you for considering a contribution. This document explains the project's
scope, how to set up a development environment, how to run tests and docs
checks, and what to expect from review.

Please follow the [Code of Conduct](CODE_OF_CONDUCT.md). For usage questions,
see [SUPPORT.md](SUPPORT.md). For vulnerabilities, see [SECURITY.md](SECURITY.md).

## Vision and scope

fxtensor-bayesnet is a config-driven inference tool for **discrete** Bayesian
networks. Assumptions and probabilities live in a JSON file so they can be
revised without changing code. A run can:

- compare scenarios
- update beliefs from observations (including joint and soft evidence)
- infer likely root causes
- apply do-interventions and report causal effects
- rank prior / CPT entries by sensitivity
- record daily snapshots and optional figures

The library is built on [fxtensor-salmon](https://github.com/salmonsnare/fxtensor-salmon).
Every run cross-checks library results against a direct NumPy `einsum`
computation.

**In scope**

- Discrete variables with a finite set of labels
- Config validation, CLI, Python API, Markdown / mermaid output
- Optional matplotlib figures
- Bilingual documentation (English and Japanese)
- Bug fixes, tests, and docs that keep numerical results honest

**Out of scope**

- Continuous or mixed Bayesian networks
- Learning network structure or probabilities from data
- A graphical editor or hosted service
- Treating the probabilities in a config as facts: they are the user's
  assumptions, and the tool does not validate those assumptions

Changes that expand the public CLI, JSON keys, or config schema need a clear
reason and a changelog entry. Prefer a focused pull request over a large
redesign.

## Ways to contribute

- Report a bug or request a feature with the issue templates
- Improve documentation in `README.md`, `README-ja.md`, or `docs/`
- Add or fix tests under `tests/`
- Fix a bug or implement a change that fits the scope above

If you plan a non-trivial change, open an issue first so the approach can be
checked against the project scope before you spend time on a pull request.

Keep project discussion in public issues and pull requests whenever possible.

## Development setup

Python 3.8 or later is enough for the library. Building the documentation
needs Python 3.10 or later (Sphinx 8).

```bash
git clone https://github.com/salmonsnare/fxtensor-bayesnet.git
cd fxtensor-bayesnet
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev,docs]"
```

`[dev]` installs pytest and matplotlib. `[docs]` installs Sphinx, Furo, and
MyST. Neither extra is required for a normal install from PyPI.

## Tests

From the repository root, with the virtual environment active:

```bash
pytest
```

The suite lives in `tests/`. Add or update tests for any behaviour change.
`tests/test_readme_snippets.py` runs the config and Python snippets in both
READMEs, so keep those examples executable.

CI runs `python -m pytest` on every pull request (see
`.github/workflows/docs.yml`).

## Documentation checks

English pages are under `docs/en/`; Japanese pages are under `docs/ja/`.
Warnings are treated as errors.

```bash
pip install -e ".[docs]"
make -C docs html doctest
```

Equivalent Sphinx commands (the same ones CI uses):

```bash
python -m sphinx -W --keep-going -b html docs/en docs/_build/html
python -m sphinx -W --keep-going -b html docs/ja docs/_build/html/ja
python -m sphinx -W --keep-going -b doctest docs/en docs/_build/doctest/en
python -m sphinx -W --keep-going -b doctest docs/ja docs/_build/doctest/ja
```

If you change user-facing behaviour, update:

- `README.md` and `README-ja.md` together
- the matching Sphinx pages in both languages
- `CHANGELOG.md`

When an issue is resolved, the docs also expect a corresponding TikZ figure
in `docs/_static/figures/` (see `docs/_static/figures/README.md`), shown in
both languages.

## Issue reports

Use the GitHub issue forms:

- [Bug report](https://github.com/salmonsnare/fxtensor-bayesnet/issues/new?template=bug_report.yml)
- [Feature request](https://github.com/salmonsnare/fxtensor-bayesnet/issues/new?template=feature_request.yml)

A useful bug report includes:

- package version (`fxtensor-bayesnet --version`) and Python version
- how you installed the package
- a minimal config or command that reproduces the problem
- expected behaviour and what actually happened
- the full error message, if there is one

Do **not** open a public issue for a security vulnerability. Follow
[SECURITY.md](SECURITY.md) instead.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Keep the change focused. Match the existing code style in `src/`.
3. Add or update tests. Run `pytest`.
4. If docs or README examples change, run the Sphinx HTML and doctest builds.
5. Update `CHANGELOG.md` for user-visible changes.
6. Fill in the pull request template: summary, related issue, and the
   test / docs checklist.
7. Open the pull request against `main`.

A pull request is easier to review when it:

- explains why the change is needed
- stays within the project scope
- does not mix unrelated refactors with a bug fix
- keeps English and Japanese docs in sync when either language changes

## Maintainer response expectations

This project is maintained by one person in spare time. It is not a staffed
product.

- You can usually expect a first reply on an issue or pull request within
  **14 days**.
- Review, requested changes, or a merge may take longer, especially for
  changes that touch numerical results or the config schema.
- If two weeks pass with no reply, a short ping on the same thread is welcome.
- Security reports follow the timeline in [SECURITY.md](SECURITY.md).

Not every request will be accepted. If a change is out of scope, the
maintainer will say so and close the issue or pull request. A fork is always
available under the MIT license.

## License

By contributing, you agree that your contributions are licensed under the
[MIT License](LICENSE).
