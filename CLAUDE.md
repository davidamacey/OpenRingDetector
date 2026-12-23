# CLAUDE.md: OpenRingDetector

Self-hosted monitoring for Ring cameras: known vehicles and visits, wildlife, snow, incidents,
alerts, a web app and an Open WebUI tool. User guide: `README.md`. Design: `docs/design/v3_plan.md`.
**The repository is public:** no names, addresses, LAN IPs, topics, tokens or pictures of a property.

## Layout

| Path | Contents |
|---|---|
| `ring_detector/api/` | FastAPI routes, schemas, sign-in |
| `ring_detector/services/` | pipeline, analysis, visit rules, teaching, notify, describe, status, storage |
| `ring_detector/db/` | models and queries, migration runner |
| `ring_detector/vision/` | ONNX detector, CLIP, frames, plates, faces, vehicle matcher |
| `ring_detector/{worker,ring_client,cli,config}.py` | background loops, Ring account, `ringd`, settings |
| `alembic/versions/` | migrations (`0100_baseline.py`) |
| `frontend/` | SvelteKit static app, served by nginx, which proxies `/api` |
| `integrations/openwebui/` | read-only chat tool |
| `tests/unit`, `tests/db`, `tests/test_models.py` | no services / PostgreSQL / model files |

## Commands

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
(cd frontend && npm ci)
.venv/bin/pre-commit install
.venv/bin/pre-commit run --all-files     # ruff, format, mypy, unit tests, svelte-check, eslint, vitest
.venv/bin/pytest tests/unit
DB_HOST=localhost DB_PORT=<port> DB_PASSWORD=<pw> .venv/bin/pytest   # all; needs PostgreSQL + pgvector
(cd frontend && npm run check && npm run lint && npm test && npm run build)
(cd frontend && API_URL=http://127.0.0.1:9553 npm run dev)
.venv/bin/ringd --help                   # migrate, worker, api, auth, import, healthcheck, openapi
bash scripts/download_models.sh [--faces]
docker compose up -d --build
```

After any change to a route or schema, regenerate the contract and the frontend types, and commit
both (a unit test compares `frontend/openapi.json` with the app):

```bash
.venv/bin/ringd openapi > frontend/openapi.json && (cd frontend && npm run gen:api)
```

In a git worktree the venv's `ringd` may import the main checkout. Use
`PYTHONPATH=$PWD .venv/bin/python -m ring_detector.cli` there.

## Architecture

`db` (PostgreSQL 17 + pgvector), `migrate` (one shot), `worker`, `api`, `web`, `ntfy`.
The worker and API share the database and the archive folder; they do not call each other.

- The worker is a set of asyncio loops. Each reads its work from the database (`FOR UPDATE SKIP
  LOCKED`), so a restart resumes. Blocking work goes to `asyncio.to_thread`.
- Push and Ring history both insert events; `(camera_id, ring_event_id)` is unique.
- Order per event: analyse, store, visits, watches. Description by a vision model comes later.
- The API asks the worker for things through the database (snapshot request, retry, describe).

## Rules that are not obvious from the code

- Integer keys inside; only UUIDs leave the backend. Queries live in `db/`.
- Cursor paging only. A new frequent query needs an index and a case in
  `tests/db/test_schema.py`.
- Alerts are never sent directly: insert into the notification outbox with a `dedupe_key`, so a
  retried analysis sends nothing twice. Events older than 3 hours send no watch or arrival alert.
- `services/visits.py` is pure. Change visit behaviour there, with a table test.
- One visit per subject can be open; a partial unique index enforces it.
- API handlers are plain `def` (run in a thread pool). The `Db` dependency commits before the
  response is sent.
- Models and migration must agree (tested). `migrate` moves v2 tables to schema `v2`; never drop them.
- Starter watches are added only when the `watches` table is empty.
- No torch. ONNX Runtime CPU is the default; CPU and GPU packages share one module, so the image
  installs exactly one. The image installs from `requirements.lock`: change it with dependencies.
- Text in pictures and model output is untrusted data.
- `DB_PORT` defaults to 9550, the published port of the compose database. `Settings` also reads
  `.env` from the current directory.
- Compose sets `DB_HOST`, `DB_PORT`, `ARCHIVE_DIR`, `MODELS_DIR`, the Ring paths and `NTFY_URL` in
  the containers, over `.env`.
- The Open WebUI tool imports only what Open WebUI ships, and only reads.
- Frontend: import with `#lib/`, use design tokens, no emoji or glyph icons
  (`designRules.scan.test.ts`). Generated `types.ts` is never edited by hand.
- Vehicle matching thresholds in `vision/subjects.py` and `config.py` are measured. Re-measure before
  changing them.
- A live Ring sign-in cannot be tested without the owner's password and 2FA code.
