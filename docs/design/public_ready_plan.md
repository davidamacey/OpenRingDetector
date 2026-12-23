# Public-ready plan (2026-12-22)

Fixes from the public-release audit of `feat/v3-monitor` (audited at `9107152`, rechecked at `125876f`).
The audit report, with its evidence and the history items, is private to the owner. This plan names the
finding IDs, the files to change, the order of the work and how each fix is checked. A fresh agent can
run one lane from it without reading the report.

## 0. Rules for every lane

- One lane = one agent in `.claude/worktrees/<lane>` on its own branch from `feat/v3-monitor`. Each
  lane shares the main checkout's `.venv` and `frontend/node_modules` and installs nothing.
- Light checks only in a lane:
  - `.venv/bin/ruff check`, `.venv/bin/ruff format --check`, `.venv/bin/python -m mypy`
  - `.venv/bin/python -m pytest -q tests/unit`
  - `npm --prefix frontend run check`, `lint`, `test`
  - `.venv/bin/pre-commit run --files <touched files>`
- Never in a lane: database, compose, image builds, GPU or the models tier. Those run in the wave
  (section 3).
- Red, then green: every behaviour fix has a test you watched fail on the old code. Never weaken a test
  or raise a baseline. After a fix, run the guard with `--tighten`.
- Code standards that apply: `rules/api.md` (thin handlers), `rules/database.md` (SQL only in `db/`),
  `rules/docker.md`, `rules/shell.md`, standards 02 (ratchets), 03 (test integrity), 05
  (docs-vs-code), 07 (release round), 08 (supply chain), 09 (migrations) and 17 (files and cleanup).
- Another lane is still changing `ring_detector/worker.py`, `ring_client.py`, `db/events.py` and
  `services/analysis.py`. Lane C and task T1 touch those files: they start only after that lane is
  merged.
- Conventional commits, merged with `--no-ff`. The coordinator owns `CHANGELOG.md` entries for the
  whole wave, except where lane D rewrites the file's structure.

## 1. Severity summary

2 blockers, 30 important, 30 nits. Both blockers are owner actions (section 4): the public `main` tip
still serves the v2 files, which carry machine-specific values, and the history needs a decision.
No credential was found in the tree or the history: gitleaks over every ref found nothing.

## 2. Lanes and file ownership

| Lane | Branch | Model | Findings | Owns (only this lane edits these) |
|---|---|---|---|---|
| P platform | `chore/supply-chain` | Sonnet, high | P1 to P7, T8, D12 | `scripts/release/**`, new `scripts/lock-requirements.sh`, `scripts/download_models.sh`, `Dockerfile`, `frontend/Dockerfile`, `.dockerignore`, `requirements.lock`, `requirements-dev.lock`, `.github/workflows/ci.yml`, the `image:` lines of `docker-compose.yml`, new `tests/unit/test_dockerfiles.py` |
| G guards | `chore/guards` | Sonnet, medium | D6, E5, T7, T9, lesson 20 | `scripts/guards/**` (except `tiers.toml` lines added by T), `.pre-commit-config.yaml`, new `tests/db/test_migrations.py`, `alembic/versions/0101_summaries.py`, `0104_camera_pictures.py`, `0105_vchordrq.py` (`op.f()` only), new `tests/unit/test_settings_documented.py` |
| T tests and scripts | `test/scripts-and-isolation` | Sonnet, high | T2, T3, T4, T6, E3, E4; T1 after the other lane | `tests/conftest.py`, `ring`, new `tests/unit/test_scripts.py` and `tests/unit/fakebin/*`, new `scripts/test/round.sh` and `scripts/test/fresh_install.sh`, `tests/db/test_worker.py` (T1 only, last) |
| C code | `refactor/thin-handlers` | Sonnet, high | C1, C2, C4 to C8; C3 last | `ring_detector/vision/onnx.py`, `services/status.py`, `api/settings.py`, `api/house.py`, `api/app.py`, `api/present.py`, `db/session.py`, `db/alerts.py`, `db/summaries.py`, new `services/watches.py`, `pyproject.toml` (`[tool.mypy]` only); after the other lane: `worker.py`, `services/analysis.py`, `db/events.py` |
| D docs | `docs/public-ready` | Sonnet, medium | D1 to D5, D9 text, D10, D11, E1, E2, S8 | `README.md`, `CLAUDE.md`, `CHANGELOG.md` (structure), new `SECURITY.md`, `CONTRIBUTING.md`, `.github/ISSUE_TEMPLATE/*`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/CODEOWNERS`, `docs/security.md`, `.env.example` (comments only), `docs/design/product_roadmap.md`, `summaries_plan.md`, `ux_audit_plan.md`, `.gitignore`, new `VERSION` and `tests/unit/test_version.py` |

Shared files:

| File | Edited by | Rule |
|---|---|---|
| `scripts/guards/tiers.toml` | G (PostgreSQL 18 text), T (only if a new tier is needed) | Merge G first. T's script tests live in `tests/unit/`, so they need no new tier |
| `scripts/download_models.sh` | P (checksums), T (test only) | P merges first; T's test pins P's behaviour |
| `docker-compose.yml` | P (`image:` lines) | Only P |
| `pyproject.toml` | C (`[tool.mypy]`), P (none) | Only C |
| `README.md`, `.env.example` | D | Other lanes give their wording to D or the coordinator |

Merge order: G, P, T (without T1), D, then C. T1 and C3 come after the other lane's merge.

## 2b. Traps to check before coding

1. **T4.** `ring` changes into its own folder (`readlink -f "$0"`), and `setup` copies `.env.example`
   to `.env` there. Copy `ring`, `.env.example`, `docker-compose.yml` and `scripts/download_models.sh`
   into `tmp_path` and run the copy. Never run the repo's own `ring` from a test.
2. **T3.** When clearing env vars named after `Settings` fields, keep `DB_HOST`, `DB_PORT`, `DB_USER`,
   `DB_PASSWORD`, `DB_NAME` and `TEST_DB_NAME`: the DB tier needs them.
3. **P1.** Copy the kit's `trivy_gate.sh` logic, but keep the 2-space indent: the shfmt hook uses
   `-i 2` and would rewrite the file.
4. **P6.** The Dockerfile deletes the `onnxruntime==` line from the lock and installs
   `${ORT}==<version>` separately. With hashes, that second install needs its own hash for both the
   CPU and the GPU wheel. Measure it with a local `pip download` before committing to `--require-hashes`.
   If it does not fit cleanly, drop P6 (a nit).
5. **G (lesson 20).** Wrapping the existing index names in `op.f()` changes no name. Confirm that
   `command.check` and `test_down_and_up_again` still pass in the wave.
6. **D6.** With `--openapi frontend/openapi.json` and `route_prefixes = ["/api"]`, `/api/docs` still
   fails (it is the Swagger page, not an OpenAPI path). Baseline it with a reason; do not add a
   fake route.
7. **C1.** The provider must be recorded where the models are opened in the worker process (the API
   process opens only the text encoder). Report from `worker_state`, not from the API's own session.

## 3. Tasks

### Lane P: supply chain

- **P1.** In `scripts/release/trivy_gate.sh`, pass `--no-progress --scanners vuln` only when the mode
  is not `config`. Prove it: `trivy_gate.sh config .` scans and does not print usage.
- **P2.** In fs mode, add `--file-patterns 'pip:requirements.*\.lock'` and
  `--skip-dirs .claude,.venv,frontend/node_modules`. In CI, add `trivy_gate.sh fs .` and
  `trivy_gate.sh config .` steps to the images job. Prove it: the fs JSON output lists both
  `requirements*.lock` targets.
- **P3.** In `scripts/download_models.sh`, fetch `yolo26s.pt` with `fetch` and its sha256 from the
  Ultralytics release, mount it read-only into the export, and pin `ultralytics/ultralytics` by
  digest. If `yolo26s.onnx` exists but `yolo26s.pt` does not match, export again.
- **P4.** New `scripts/release/check_image_contents.sh <image>`. It runs
  `docker run --rm --entrypoint sh <image> -c 'ls -R /app; pip list'` and fails on `tests/`,
  `pytest`, `ruff`, `mypy` or `pre-commit`. Run it in the CI images job for the api image. New
  `tests/unit/test_dockerfiles.py`: every `FROM` has `@sha256:`, the final stage of `Dockerfile` and
  `frontend/Dockerfile` sets a non-root `USER`, and no `pip install` runs in a final stage.
- **P5.** Pin the ntfy image by digest. Tag the db image `open-ring-detector-postgres:3` (it stays
  local, `pull_policy: never`).
- **P6** (optional, see trap 4). Hashes in `requirements.lock`; `--require-hashes` in the Dockerfile
  and CI.
- **P7.** Comment in the Dockerfile that the fast-alpr models come from the library's own release
  URLs at build time.
- **T8.** CI's python job on Python 3.13, the runtime version.
- **D12.** `scripts/lock-requirements.sh` regenerates both locks the same way they were made. Name the
  command in `CLAUDE.md` through lane D, or in a coordinator commit.

### Lane G: guards and hooks

- **D6.** Copy `check_docs_vs_code.py`, `check_tier_matrix.py` and `check_cited_paths.py` from the
  claude-setup kit. Set `route_prefixes = ["/api"]`. Run the hook with
  `--openapi frontend/openapi.json`. Baseline `/api/docs`. Prove it: a fake backticked
  `/api/nothing` in a scratch doc fails.
- **E5.** Add `BACKFILL_`, `TIMEZONE` and `COMPOSE_` to `env_prefixes`. New
  `tests/unit/test_settings_documented.py`: every `Settings` field appears in `.env.example`
  (commented tiers count) and in the README Settings tables, except the compose-set list in
  `CLAUDE.md` (`DB_HOST`, `DB_PORT`, `RING_TOKEN_PATH`, `RING_FCM_CREDENTIALS_PATH`, `NTFY_URL`,
  `ONNX_DEVICE`, `ARCHIVE_DIR`, `MODELS_DIR`). Watch it fail by deleting one README row.
- **T7.** In `tiers.toml`, the DB tier needs "PostgreSQL 18 with pgvector and VectorChord
  (docker/postgres)".
- **T9.** Give each baseline entry a real reason instead of "adopted".
- **Lesson 20.** New `tests/db/test_migrations.py` holds the two checks the kit template has and
  `tests/db/test_schema.py` lacks: released revisions import no `ring_detector` code, and explicit
  constraint and index names use `op.f()`. Wrap the bare names in `0101`, `0104` and `0105` in
  `op.f()`. Watch the new test fail before the wrap.

### Lane T: tests and scripts

- **T2.** In `tests/conftest.py`, refuse to recreate the database when `TEST_DB` equals the real
  `DB_NAME` or does not end in `_pytest`, `_ci` or `_test`. Unit-test the check.
- **T3.** Clear every environment variable named after a `Settings` field (upper case) except the
  DB connection names (trap 2). Prove it: `RING_CAMERA_NAME=x pytest tests/unit` behaves like an
  empty value.
- **E3, E4.** `ring setup` passes `MODELS_DIR` from `.env` to the download script, and `setting()`
  strips single as well as double quotes.
- **T4.** New `tests/unit/test_scripts.py` with fake `docker`, `curl` and `sha256sum` in
  `tests/unit/fakebin/` first on PATH. Each fake logs its arguments to a file, and the fake `curl`
  writes a known payload. Cases:
  - `ring setup` on a fresh copy makes `.env` and stops.
  - A second `ring setup` makes the folders and calls the download script, then `docker compose build`.
  - With `MODELS_DIR=/x` in `.env`, the models land in `/x`, non-empty, with a passing checksum.
  - `ring login` and `ring start` run the documented compose commands.
  - `download_models.sh` rejects a payload with a wrong checksum and leaves no `.part` file.
  - `trivy_gate.sh` rejects an allowlist line with no reason (exit 2).

  Watch each case fail on the old `ring` (E3) or by breaking the fake.
- **T6.** `scripts/test/round.sh` (from the release-round skill; tiers: `precommit`, `unit`,
  `frontend`, `images`, `db`, `stack`, `fresh`) and `scripts/test/fresh_install.sh`, adapted from
  OpenAudio's. It uses its own `COMPOSE_PROJECT_NAME` and ports, runs the README steps literally
  (`mkdir`, `.env`, models, `docker compose up -d`, `worker import` of a public sample, API health,
  web `/healthz`), mounts the models read-only and purges at the end. When an image fails to build,
  the round marks the stack and browser tiers "not run" (red), never "skipped". The models tier runs
  in strict mode in the round.
- **T1** (after the other lane merges). In `test_a_new_sign_in_is_used_within_ten_seconds`, count the
  `_notice_sign_in` polls and assert the reconnect happens within 2 polls after `new_sign_in`. Keep a
  10 s real-time safety timeout only. Watch it fail by making `_notice_sign_in` ignore one poll. The
  wave runs it 20 times on the DB tier.

### Lane C: code

- **C1.** `open_model` returns or records the provider it got. The worker saves
  `{"models": {name: provider}}` to `worker_state` when it opens them (trap 7). `status._models`
  reports "graphics card" only when every model got CUDA, and an error naming the model when
  `ONNX_DEVICE=cuda` fell back to the CPU. Unit test with a stub `InferenceSession`.
- **C2.** Move `try_watch` scoring into a new `services/watches.py`. Move the create, edit and
  delete flows of subjects, examples, visits and watches out of `api/house.py` and
  `api/settings.py` into service functions. The handlers parse, call one service function and map
  errors. The API tests must pass unchanged, and `frontend/openapi.json` must not change.
- **C4.** Check whether `docs/design/summaries_plan.md` uses `worth_telling`, `visits_between` and
  `by_keys`. If it does, leave them and say so in the plan. If not, delete each with its tests and
  add parity-ledger rows.
  Checked: all three stay. The unbuilt lanes of the summaries plan use them: `by_keys` for the alert
  update, `worth_telling` for the 120 clips of a day, `visits_between` for the day's visits.
- **C5.** In `[tool.mypy]`, set `ignore_missing_imports` per module (`ring_doorbell.*`,
  `onnxruntime.*`, `fast_alpr.*`, `pgvector.*`) and remove the `arg-type` override for
  `api.present` by narrowing the Literals.
- **C6** (after the other lane). Type the two cached properties in `services/analysis.py`, then
  `--tighten` the suppressions baseline.
- **C7.** `db/session.ping()` replaces the raw SQL in `api/app.py`.
- **C8.** One `now()` helper used by the services and the worker.
- **C3** (after the other lane, last). Split `worker.py` by concern (the Ring link, events, backfill,
  housekeeping) with no behaviour change. The worker tests must pass unchanged.

### Lane D: docs and community files

- **E1.** README "Accidents and summaries": three providers, `LLM_PROVIDER` order, and who receives
  the pictures (Anthropic, OpenAI).
- **E2.** One topic recipe (`openssl rand -hex 16`) in the README, `.env.example` and
  `docs/security.md`.
- **D1.** Root `SECURITY.md`: private reporting through GitHub security advisories, supported version
  (3.x), the no-accounts LAN model, and a link to `docs/security.md`.
- **D2.** `CONTRIBUTING.md`:
  - setup
  - both pre-commit runs
  - tiers
  - conventional commits
  - hooks never skipped
  - contribution licence terms from owner decision O7

  `.github/ISSUE_TEMPLATE/bug_report.md` and `feature_request.md`, `PULL_REQUEST_TEMPLATE.md` and
  `CODEOWNERS`, adapted from OpenSpeakers.
- **D3.** `CHANGELOG.md`: `## [Unreleased]` holds the v3 entries until release; older versions keep
  their text under Keep a Changelog headings; add link references.
- **D4, D5.**
  - `CLAUDE.md`: the `ringd` list with `history` and `visits`; the tables with `summaries`; one line
    per test tier.
  - README: the `./openringdetector.sh` launcher in the quick start, and `ringd visits --rebuild` with when to use it.
- **S8.** Generalise `product_roadmap.md:13`, `summaries_plan.md:70` and `ux_audit_plan.md:415` (no
  private product names or local folder names). The remote push plan moved out of the repo (O6, done).
- **D10.** Trim `.gitignore` to what v3 makes. Keep every secret pattern.
- **D11.** A `VERSION` file, plus `tests/unit/test_version.py`: `VERSION`, `pyproject.toml`,
  `ring_detector/__init__.py` and `frontend/package.json` agree.
- **D7** (screenshots) is done in the wave on demo data: no real faces, plates, guests, machine paths
  or LAN addresses.

## 4. Owner decisions (before or during the wave)

| # | Decision |
|---|---|
| O1 | Lock the old personal ntfy server whose address and topics are in the public history (deny-all, per-app tokens, new topics). Needed whatever O2 decides |
| O2 | Rewrite the public history (`git filter-repo` plus a force-push), or accept it. The path list is in the private report. Agents may not run either command |
| O3 | Merge v3 to `main` and push after the wave (and after O2 if rewriting) |
| O4 | Publish images to Docker Hub; a published-image quick start and a release workflow |
| O5 | Docusaurus `docs-site/` (optional for 3.0.0) |
| O6 | Remote push plan moved out of the public repo (done) |
| O7 | Copyright holder and contribution terms for `CONTRIBUTING.md` |
| O8 | GitHub: private vulnerability reporting, Dependabot alerts and updates, branch protection on `main`, new description |
| O9 | Models tier in CI (cached models) or in the release round only |
| O10 | Commit email for new commits |
| O11 | Remove the stale worktrees and branches |

## 5. Wave (coordinator, on the merged head)

1. `.venv/bin/pre-commit install` (all four hook types; the pre-push and pre-merge-commit hooks are
   not installed today).
2. `.venv/bin/pre-commit run --all-files` and `--hook-stage pre-push`.
3. DB tier with its own `TEST_DB_NAME`. Then T1 twenty times:
   `pytest -m db tests/db/test_worker.py -k new_sign_in --count` or a shell loop.
4. Images: build all three, run `trivy_gate.sh image`, `fs .` and `config .`, and
   `check_image_contents.sh`.
5. `scripts/test/fresh_install.sh` on a clean clone: the README commands, run literally.
6. Models tier, strict.
7. Mutation spot check: plant 5 to 8 bugs on the departure rules, vehicle matching and retention; each
   must turn a test red. Revert.
8. Screenshots (D7) from the fresh install's demo import.
9. Rerun the history and tree scans (gitleaks over all refs; `rg` for private IPs, home paths and
   emails).
10. An Opus reviewer checks the CI and test pipeline for duplicate runs and rebuilds.
11. `CHANGELOG.md` entries.
12. Clean up: merged worktrees, branches and `.claude/tmp`.
