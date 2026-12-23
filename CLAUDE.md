# CLAUDE.md — OpenRingDetector

Guidance for coding agents in this repository. The user guide is [README.md](README.md); the design is
[docs/design/v3_plan.md](docs/design/v3_plan.md).

## What it is

Self-hosted monitoring for Ring cameras at a rented-out house: known vehicles (the housekeeper's car),
visits and what to pay, wildlife, weather and accidents. Ring events arrive by push (history as a
fallback), clips are analysed on the processor with ONNX models, alerts go to ntfy or email, and a
SvelteKit app and an Open WebUI tool read the results through the API.

## Layout

| Path | Role |
|---|---|
| `ring_detector/cli.py` | `ringd`: migrate, worker, api, auth, import, healthcheck, openapi |
| `ring_detector/config.py` | Every setting, one `pydantic-settings` class (`.env`) |
| `ring_detector/ring_client.py` | Ring sign-in, push events, history, clips and snapshots (`ring-doorbell`) |
| `ring_detector/worker.py` | The background process: listens, analyses, sends, tidies up |
| `ring_detector/services/` | Analysis, pipeline, visits, teaching, notifications, descriptions, storage, status |
| `ring_detector/vision/` | YOLO26 detector, CLIP, plates (fast-alpr), faces (SCRFD + ArcFace), frames |
| `ring_detector/db/` | SQLAlchemy models and the only SQL (`events`, `people`, `alerts`), session, migrate |
| `ring_detector/api/` | FastAPI routes (thin), schemas, presenters, token auth |
| `alembic/` | Migrations; `ringd migrate` applies them |
| `frontend/` | SvelteKit app; `src/lib/api/types.ts` is generated from `frontend/openapi.json` |
| `integrations/openwebui/` | The Open WebUI tool, read-only token |
| `scripts/` | `download_models.sh`, `guards/` (ratchet hooks), `release/trivy_gate.sh` |

Tables: cameras, events, frames, detections, subjects, subject_examples, visits, watches,
notifications, worker_state. Integer keys inside, `uuid` columns outside.

## Run

```bash
./ring setup && ./ring login && ./ring start   # or docker compose up -d
```

Services: `db` (PostgreSQL 18 + pgvector 0.8.7 + VectorChord 1.5.0, built from `docker/postgres`,
`vchordrq` indexes; host port 9550; `scripts/upgrade_db_pg18.sh` moves a PostgreSQL 17 volume),
`migrate`, `worker`, `api` (9553), `web` (9554), `ntfy` (9552). Overlays: `docker-compose.gpu.yml`
(ONNX on CUDA), `docker-compose.openwebui.yml`, `docker-compose.ntfy-shared.yml`.

## Checks

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]" && (cd frontend && npm ci)
.venv/bin/pre-commit install                       # commit, merge, commit-msg and push hooks
.venv/bin/pre-commit run --all-files               # commit stage
.venv/bin/pre-commit run --all-files --hook-stage pre-push   # mypy --strict, unit tests, svelte-check, vitest
TEST_DB_NAME=ring_<you> DB_PORT=9550 DB_PASSWORD=... .venv/bin/python -m pytest -m db tests/db
```

- Test tiers are in `scripts/guards/tiers.toml`: unit, db (PostgreSQL), models (downloaded ONNX
  files), frontend-unit. CI (`.github/workflows/ci.yml`) runs all but models.
- After an API change: `ringd openapi > frontend/openapi.json && npm --prefix frontend run gen:api`;
  `tests/unit/test_contract.py` and the `api-types-current` hook fail on a stale copy.
- Baselines in `scripts/guards/baselines/` only shrink: fix, then run the guard with `--tighten`.
- `requirements.lock` pins the runtime, `requirements-dev.lock` the tools. Held pins: `tokenizers<1`
  (1.0 changes the API used in `vision/clip.py`), `http-ece` (held by `firebase-messaging`),
  TypeScript 6 (typescript-eslint does not support 7 yet).

## Rules for this repo

- The repo is public: no LAN addresses, ntfy topics, Ring device ids, emails or tokens in code, docs
  or tests. `.env`, `tokens/` and `archive/` are never read or committed.
- Every setting the code reads is in `.env.example` (common ones, or the commented tuning tier) and
  in the README; the `docs-vs-code` hook checks that the docs name only real ones.
- Settings Docker Compose sets itself (`DB_HOST`, `DB_PORT`, `RING_TOKEN_PATH`, `NTFY_URL`,
  `ONNX_DEVICE`) stay out of `.env.example`.
