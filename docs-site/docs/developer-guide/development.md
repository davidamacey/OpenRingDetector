---
description: Set up a development environment and run the checks.
---

# Development

You need Linux, Docker with Compose, Python 3.12 or newer, Node 22.17 or newer and [hadolint](https://github.com/hadolint/hadolint) on your `PATH`.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
(cd frontend && npm ci)
.venv/bin/pre-commit install
.venv/bin/pre-commit run --all-files
.venv/bin/pre-commit run --all-files --hook-stage pre-push
```

The second run adds the slower checks: mypy, the unit tests, svelte-check and the frontend tests.

The database tests need the project's PostgreSQL with pgvector and VectorChord (`docker compose up -d db`). They create and drop their own database, `ring_pytest`, on the server that `DB_HOST` and `DB_PORT` point at:

```bash
DB_HOST=localhost DB_PORT=9550 DB_PASSWORD=<password> .venv/bin/pytest
```

Set `TEST_DB_NAME` to use another name, ending in `_pytest`, `_ci` or `_test`, for example when two checkouts test at once. Without a reachable database those tests are skipped; with `CI=1` they fail instead.

The test tiers, the pull request rules and the commit style are in [CONTRIBUTING.md](https://github.com/davidamacey/OpenRingDetector/blob/main/CONTRIBUTING.md).

## This documentation

The site is in `docs-site/`:

```bash
cd docs-site
npm ci
npm run typecheck
npm run build
```
