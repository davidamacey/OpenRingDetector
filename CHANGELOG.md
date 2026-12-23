# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). No release has been
tagged in git. Versions below 3.0.0 are taken from `pyproject.toml` in the history.

## [3.0.0] - Unreleased

A rewrite. See "Upgrade from version 2" in the README.

### Added

- Video analysis on the processor with ONNX Runtime; a graphics card is optional.
- Known vehicles taught from a clip in the web app, with licence plate reading.
- Visits with departure rules, payments and daily reminders.
- Alerts for bears and other things, for scenes such as snow, and in your own words; doorbell alerts;
  a daily digest; email besides ntfy.
- Optional descriptions and incident check by an OpenAI-compatible vision server or Claude.
- Retention by importance with a size limit, and starred clips that are kept.
- Read-only Open WebUI tool.
- Sign-in token and read-only token.
- Ring sign-in on the Setup page; the worker connects by itself.
- One `ringd` command: `migrate`, `worker`, `api`, `auth`, `import`, `healthcheck`, `openapi`.
- New web app in the style of OpenProcessor's Cropwright, OpenAudio and OpenSpeakers.
- Publishing to a shared, token-protected ntfy server (`docker-compose.ntfy-shared.yml`);
  `ALLOWED_HOSTS`; the Setup checklist says when alerts would only work at home.
- The "Open" link in alerts is sent only when `PUBLIC_URL` is https.
- The Overview shows each camera's newest picture with its date and time.

### Changed

- Object detector: YOLO26s (was YOLO26m on PyTorch).
- New database schema. A version 2 database is moved to schema `v2`; vehicles must be named again.
- Face recognition is off by default.
- One worker service replaces the watcher started from the dashboard.

### Removed

- Local Ollama chat and captions.
- Triton face backend.
- The separate store of unknown faces and the page for unmatched detections. With face recognition
  on, a face vector is still kept with each detected face.
- Analytics page.
- The `ring-*` commands, `ring-detector.sh`, PyTorch and the NVIDIA requirement.

## [2.1.0] - not tagged

### Added

- Face detection and recognition (SCRFD and ArcFace), with a Triton backend option.
- CLIP embeddings for vehicle matching, PostgreSQL 17, Alembic migrations.
- Video-first analysis over several frames.
- Web dashboard (FastAPI and SvelteKit) with start and stop of the watcher, analytics and chat with
  a local model.
- Departure detection driven by whether the vehicle is still there.

## [2.0.0] - not tagged

### Added

- Rewrite around Ring push events.
- Arrival and departure tracking with pay reminders, visit history.
- ntfy alerts with snapshots, cooldown and duplicate removal.
- Optional captions with a local Gemma 3 model, and a status command.
