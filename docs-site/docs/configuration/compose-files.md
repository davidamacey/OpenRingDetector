---
description: The services, their ports and the optional Compose overlays.
---

# Compose files

`docker-compose.yml` runs these services:

| Service | What it does | Port on the host |
| --- | --- | --- |
| `db` | PostgreSQL 18 with pgvector and VectorChord | 9550 (this computer only) |
| `migrate` | Creates or upgrades the database, then ends | none |
| `worker` | Listens to Ring, analyses clips, sends alerts | none |
| `api` | HTTP API | 9553 |
| `web` | Web app | 9554 |
| `ntfy` | Notification server | 9552 |

## Overlays

`COMPOSE_FILE` in `.env` adds overlays, separated by `:`.

| Use | `COMPOSE_FILE` |
| --- | --- |
| Default | `docker-compose.yml` |
| [NVIDIA graphics card](gpu.md) | `docker-compose.yml:docker-compose.gpu.yml` |
| [Open WebUI tool](../guides/open-webui.md) | `docker-compose.yml:docker-compose.openwebui.yml` |
| An ntfy server shared by several projects | `docker-compose.yml:docker-compose.ntfy-shared.yml` |

## A shared ntfy server

For an ntfy server that another compose project runs for the whole house, add `docker-compose.ntfy-shared.yml` to `COMPOSE_FILE`: the bundled ntfy is then not started, and the app joins that server's Docker network (`SHARED_NTFY_NETWORK`, default `homelab_ntfy`). Set `NTFY_PUBLISH_URL=http://homelab-ntfy/<topic>`, `NTFY_TOKEN` and `NTFY_BASE_URL`.
