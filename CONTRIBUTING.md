# Contributing to OpenRingDetector

Thank you for helping. OpenRingDetector is released under the [GNU Affero General Public License
v3.0](LICENSE) (AGPL-3.0). By sending a contribution you say that it is your own work, or that you
have the right to send it, and that it is licensed under the same AGPL-3.0 terms.

## Reporting a bug or asking for a feature

Search the [existing issues](https://github.com/davidamacey/OpenRingDetector/issues) first, then use
the bug report or feature request template. The repository is public: take passwords, tokens, ntfy
topics, addresses, device ids and camera pictures out of logs and screenshots. Report a security
problem as described in [SECURITY.md](SECURITY.md), not in an issue.

## Set up for development

You need Linux, Docker with Compose, Python 3.12 or newer, Node 22.17 or newer and
[hadolint](https://github.com/hadolint/hadolint) on your `PATH`.

```bash
git clone https://github.com/davidamacey/OpenRingDetector.git
cd OpenRingDetector
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
(cd frontend && npm ci)
.venv/bin/pre-commit install   # commit, merge, commit message and push hooks
```

## Checks

Run both before you open a pull request. The first covers the commit hooks, the second the slower
push hooks (mypy, unit tests, svelte-check, frontend tests, docs checks).

```bash
.venv/bin/pre-commit run --all-files
.venv/bin/pre-commit run --all-files --hook-stage pre-push
```

Never skip the hooks (`--no-verify`). If one fails, fix the cause.

Tests are in tiers, listed in [scripts/guards/tiers.toml](scripts/guards/tiers.toml):

| Tier | Needs | Run |
|---|---|---|
| unit | nothing | `.venv/bin/python -m pytest tests/unit` |
| db | the project's PostgreSQL (`docker compose up -d db`) | `DB_PORT=9550 DB_PASSWORD=<password> .venv/bin/python -m pytest -m db tests/db` |
| models | the downloaded models | `bash scripts/download_models.sh && .venv/bin/python -m pytest -m models` |
| frontend-unit | `npm ci` | `npm --prefix frontend test` |

Add or change a test with every change of behaviour. A deleted or renamed test needs a row in the
ledger in `tests/parity/`. The numbers in `scripts/guards/baselines/` only go down.

## Pull requests

1. Fork and branch from `main`.
2. Keep one concern to a change. Update the docs in the same change.
3. After an API change, regenerate the contract and the frontend types:
   `.venv/bin/ringd openapi > frontend/openapi.json && npm --prefix frontend run gen:api`.
4. Use [Conventional Commits](https://www.conventionalcommits.org/), for example
   `fix(worker): read the history mark after a restart`.
5. Fill in the pull request template.

Be respectful and constructive. Harassment is not accepted.
