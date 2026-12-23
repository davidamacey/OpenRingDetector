# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Releases are tagged in git from 3.0.0. For
versions below 3.0.0, the date is when the version first appeared in `pyproject.toml`.

## [Unreleased]

### Added

- `DB_DATA_DIR` puts the database in a folder in place of the Docker volume, and `BACKUP_DIR` says where backups go, so the database, clips and backups can share one folder on a storage disk.

## [3.1.0] - 2026-12-23

### Added

- A daily brief: each day and each visit told, facts by code and a few sentences by the vision model
  from the clips' descriptions. `DIGEST_HOUR` now sends yesterday's (`GET /api/summaries`), shown on
  Overview, Timeline and Visits and read by the Open WebUI tool.
- A button on Setup that describes the clips of the last 14 days, and a Setup line that says when the
  vision model is not answering. A clip is given up after 3 bad answers, and an accident found within
  48 hours is still told.
- Alert titles that say who or what and where, text that says what was seen, and the description
  replacing the alert once it is written.
- "Mark paid" and "Snooze 1 h" buttons in ntfy alerts: signed, expiring and good for one use
  (`/api/actions`, migration 0110).
- Health alerts: no events for `QUIET_ALERT_DAYS`, a low camera battery, and clips that do not
  download.
- People with an owner or viewer role and their own token, managed on Setup. Each chooses which kinds of
  alert they get, on their own ntfy topic or by email (`/api/users`, migration 0113).
- House state: Empty, Guests or Owner, set on the Overview (`PUT /api/house`), by an unknown car parked
  for over an hour, or by a booking calendar (`ICAL_URL`); the Open WebUI tool says it (migration 0111).
- Pay log: arrival and departure pictures on the Visits page, and a CSV download (`/api/visits.csv`).
- A review queue on Known: "Is this the housekeeper?" for the vehicle matches the monitor is not sure
  of, answered on the page (`GET /api/review`).
- Ignore and parking areas drawn on each camera's picture on Setup. What stands in an ignore area is
  dropped before matching and alerts; once a camera has a parking area, only a vehicle parked in one
  starts or keeps a visit or makes the house Guests (`/api/cameras/{uuid}/zones`, migration 0114).
- Name a vehicle from a box drawn on a clip, also one that detection missed
  (`POST /api/subjects/{uuid}/examples/box`).
- A Wildlife and snow page under Activity: wild animals by month with their best pictures, whose
  clips are kept for good, and one picture each morning while snow is on the ground
  (`/api/wildlife`, `/api/snow`, `SNOW_PICTURE_HOUR`, migration 0112).
- A light theme that follows the device, and a System, Light or Dark choice in the About dialog.
- An end-of-stay report for each stay of guests or the owner: dates, who came, wildlife, incidents and
  the turnover clean with whether it is paid. It is one alert of its own kind (`STAY_REPORT_HOURS`),
  listed under Visits, Stays (`GET /api/stays`, migration 0115).
- Open WebUI tool 2.0: `who_is_there`, `pay_log`, `read_stays`, `wildlife_log` and `snow_report`.

### Changed

- Matches read "sure", "likely" or "maybe" instead of a percentage, and outside the settings a
  description says where its model runs, not the model's name.
- The timeline calls a folded run "quiet clips", new clip cards fade in, and a camera picture taken
  from a clip says how old it is. On a phone the keep and download buttons sit under the picture.

## [3.0.0] - 2026-12-23

Version 3.0.0, a rewrite. See [Upgrading](docs-site/docs/operations/upgrading.md).

### Upgrading

- The bundled ntfy server sends nothing to ntfy.sh unless `NTFY_UPSTREAM_BASE_URL` is set. For instant
  alerts on an iPhone, add `NTFY_UPSTREAM_BASE_URL=https://ntfy.sh` to `.env`.
- Running setup again on an existing `.env` generates `API_TOKEN` while it is empty: sign in with it, and
  give it (or `READ_TOKEN`) to Open WebUI. It also sets `IMAGE_TAG` to the release.
- An `.env` without `docker-compose.prod.yml` in `COMPOSE_FILE` keeps building from the checkout. For the
  published images set `COMPOSE_FILE` as `.env.example` has it.

### Added

- Video analysis on the processor with ONNX Runtime; a graphics card is optional.
- Known vehicles taught from a clip in the web app, with licence plate reading.
- Visits with departure rules, payments and daily reminders.
- Alerts for bears and other things, for scenes such as snow, and in your own words; doorbell alerts;
  a daily digest; email besides ntfy.
- Optional descriptions and incident check by an OpenAI-compatible vision server, Claude or OpenAI,
  in the order `LLM_PROVIDER` gives.
- Clip descriptions on the Setup page: choose the order of the local model, Claude and ChatGPT,
  turn each on or off, change its model and the local address, and test each with a made-up
  picture, without editing `.env` or restarting. Shows when each last worked or failed and who
  wrote the newest descriptions. Keys stay in `.env` (`/api/llm-providers`, migration 0109).
- Visits found in older clips, and `ringd visits --rebuild` to work them out again.
- Retention by importance with a size limit, and starred clips that are kept.
- Read-only Open WebUI tool. Its pictures are shown to the person in the chat.
- Sign-in token and read-only token.
- Ring sign-in on the Setup page; the worker connects by itself.
- One `ringd` command: `migrate`, `worker`, `api`, `auth`, `import`, `healthcheck`, `openapi`.
- New web app in the style of OpenProcessor's Cropwright, OpenAudio and OpenSpeakers.
- A documentation site (`docs-site/`), a code of conduct and Dependabot updates.
- `openringdetector.sh` (start, stop, update, logs, backup, restore, uninstall) and the one-line
  installer `setup-openringdetector.sh`.
- Published images `davidamacey/openringdetector-{app,gpu,web,postgres}`, pulled by default;
  `setup-openringdetector.sh --build` builds them from a clone. `scripts/build-push.sh` builds, scans and
  pushes them.
- Publishing to a shared, token-protected ntfy server (`docker-compose.ntfy-shared.yml`);
  `ALLOWED_HOSTS`; the Setup checklist says when alerts would only work at home.
- The "Open" link in alerts is sent only when `PUBLIC_URL` is https.
- The Overview shows each camera's newest picture with its date and time.
- Old clips from `ringd history` are worked through politely: one at a time with `BACKFILL_GAP_S`
  (3 s) between calls to Ring, a growing pause for every call after HTTP 429 or repeated errors,
  and downloads `BACKFILL_AHEAD` (2) clips ahead while one is analysed. New motion goes first and
  never waits for that pace. `ringd history --resume` releases events that were put off, and reads
  Ring's history again first, so that none is given up on the word of an earlier read; with
  `--sample N` it releases only a random N of them, spread over the calendar months. The
  System page shows the backlog and the time it still takes. Clips put off for more than a day
  are counted as parked: the header and the time left count only the others.
- Old clips in which nobody came are not sent to the vision model (`BACKFILL_DESCRIBE_QUIET`).

### Changed

- What Ring's history says of each event is kept on it, so an old clip needs no call to Ring
  before its download; Ring answered 404 to the per-event lookup (December 2026). Every Ring error
  is kept on the event and logged once.
- Object detector: YOLO26s (was YOLO26m on PyTorch).
- New database schema. A version 2 database is moved to schema `v2`; vehicles must be named again.
- Face recognition is off by default.
- Setup generates every password and token; none has a default that works.
- One worker service replaces the watcher started from the dashboard.

### Removed

- Local Ollama chat and captions.
- Triton face backend.
- The separate store of unknown faces and the page for unmatched detections. With face recognition
  on, a face vector is still kept with each detected face.
- Analytics page.
- The `ring-*` commands, `ring-detector.sh`, PyTorch and the NVIDIA requirement.

## [2.1.0] - 2026-03-20

### Added

- Face detection and recognition (SCRFD and ArcFace), with a Triton backend option.
- CLIP embeddings for vehicle matching, PostgreSQL 17, Alembic migrations.
- Video-first analysis over several frames.
- Web dashboard (FastAPI and SvelteKit) with start and stop of the watcher, analytics and chat with
  a local model.
- Departure detection driven by whether the vehicle is still there.

## [2.0.0] - 2026-03-19

### Added

- Rewrite around Ring push events.
- Arrival and departure tracking with pay reminders, visit history.
- ntfy alerts with snapshots, cooldown and duplicate removal.
- Optional captions with a local Gemma 3 model, and a status command.

[Unreleased]: https://github.com/davidamacey/OpenRingDetector/compare/v3.1.0...HEAD
[3.1.0]: https://github.com/davidamacey/OpenRingDetector/compare/v3.0.0...v3.1.0
[3.0.0]: https://github.com/davidamacey/OpenRingDetector/releases/tag/v3.0.0
[2.1.0]: https://github.com/davidamacey/OpenRingDetector/commits/main/pyproject.toml
[2.0.0]: https://github.com/davidamacey/OpenRingDetector/commits/main/pyproject.toml
