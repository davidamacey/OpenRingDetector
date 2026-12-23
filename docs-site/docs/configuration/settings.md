---
description: Every setting in .env, with its default.
---

# Settings

Settings are read from `.env`; `.env.example` lists them with comments. Only `DB_PASSWORD` is required, and setup generates it and `API_TOKEN`. After a change, run `docker compose up -d`.

## App and access

| Setting | Default | Meaning |
| --- | --- | --- |
| `DB_PASSWORD` | required | Database password. |
| `TIMEZONE` | `America/New_York` | Time zone of the house. |
| `PUBLIC_URL` | `http://localhost:9554` | The address you open the app at. |
| `ALLOWED_HOSTS` | empty | More names the app answers to, comma separated, without a port. |
| `BIND_ADDR` | `127.0.0.1` | `0.0.0.0` opens the app, API and ntfy to your network. |
| `API_TOKEN` | empty | Sign-in token. |
| `READ_TOKEN` | empty | A token that can only read, for Open WebUI. |

## Ring

| Setting | Default | Meaning |
| --- | --- | --- |
| `RING_CAMERA_NAME` | empty | Cameras to watch, comma separated. Empty means all. |
| `HISTORY_MINUTES` | 5 | How often Ring history is read. |
| `CLIP_WAIT_MINUTES` | 10 | How long to wait for Ring to make a clip before the event is marked "no recording". |
| `BACKFILL_GAP_S` | 3 | Seconds between calls to Ring for old clips (`ringd history`). New motion never waits for it. |
| `BACKFILL_AHEAD` | 2 | Old clips downloaded ahead while one is analysed. |
| `BACKFILL_DESCRIBE_QUIET` | false | Also describe old clips in which nothing was found. New clips are always described. |

## House state

| Setting | Default | Meaning |
| --- | --- | --- |
| `ICAL_URL` | empty | iCal (`.ics` or `webcal`) link of a booking calendar, read every 5 minutes. See [Empty, guests or owner](../guides/house-state.md). Treat it like a password. |

## Alerts

| Setting | Default | Meaning |
| --- | --- | --- |
| `NTFY_TOPIC` | empty | Topic on the bundled ntfy server. |
| `NTFY_BASE_URL` | `http://localhost:9552` | The address your phone uses for ntfy. |
| `NTFY_PUBLISH_URL` | empty | Another ntfy server: the address with the topic. |
| `NTFY_TOKEN` | empty | Token for that server. |
| `NTFY_UPSTREAM_BASE_URL` | empty | `https://ntfy.sh` wakes iPhones at once. Empty sends nothing to ntfy.sh. |
| `SMTP_HOST`, `SMTP_PORT` | empty, 587 | Mail server. |
| `SMTP_USER`, `SMTP_PASSWORD` | empty | Mail sign-in. |
| `EMAIL_TO` | empty | Where alerts are mailed. |
| `EMAIL_FROM` | `SMTP_USER` | Sender address. |
| `DIGEST_HOUR` | empty | Hour (0 to 23) the [daily brief](../guides/alerts.md#the-daily-brief) is sent: yesterday told, so pick a morning hour. Empty means none. |
| `STAY_REPORT_HOURS` | 24 | How long the [end-of-stay report](../guides/house-state.md#end-of-stay-report) waits for the turnover clean, 0 to 168 hours. 0 sends it when the stay ends. |
| `SNOW_PICTURE_HOUR` | 8 | Hour (0 to 23) of the morning picture while the snow alert sees snow. |
| `PAYMENT_REMINDER_HOURS` | 24 | How often an unpaid visit is reminded about. |
| `QUIET_ALERT_DAYS` | 7 | Alert when there has been no event for this many days. 0 turns it off. |
| `LOW_BATTERY_PERCENT` | 20 | Alert when a camera's battery is down to this. 0 turns it off. |

## Descriptions

| Setting | Default | Meaning |
| --- | --- | --- |
| `LLM_PROVIDER` | empty | Order of `local`, `claude`, `openai`. |
| `VLM_URL`, `VLM_MODEL`, `VLM_API_KEY` | empty | Your own model server. |
| `ANTHROPIC_API_KEY` | empty | Claude. |
| `ANTHROPIC_MODEL` | `claude-haiku-5-5` | Claude model. |
| `OPENAI_API_KEY` | empty | OpenAI. |
| `OPENAI_MODEL` | `gpt-6-luna` | OpenAI model. |

## Images

| Setting | Default | Meaning |
| --- | --- | --- |
| `IMAGE_TAG` | `latest` | Release of the images `davidamacey/openringdetector-app`, `-gpu`, `-web` and `-postgres`, also the tag of what you build. Setup sets it to its own release. |
| `COMPOSE_FILE` | `docker-compose.yml:docker-compose.prod.yml` | Which [Compose files](compose-files.md) are used. Without `docker-compose.prod.yml` the images are built from a clone. |

## Storage

| Setting | Default | Meaning |
| --- | --- | --- |
| `ARCHIVE_DIR` | `./archive` | Folder for clips and pictures. |
| `DB_DATA_DIR` | empty | Folder for the database. Empty keeps it in the Docker volume `ring_data`. Set it with `ARCHIVE_DIR` to keep all the data in one place, such as a storage disk. |
| `BACKUP_DIR` | `./backups` | Where `./openringdetector.sh backup` writes. |
| `KEEP_ROUTINE_DAYS` | 14 | See [Storage and retention](storage.md). |
| `KEEP_IMPORTANT_DAYS` | 365 | As above. |
| `ARCHIVE_MAX_GB` | 100 | Size limit for clips. |

## This machine

| Setting | Default | Meaning |
| --- | --- | --- |
| `APP_UID`, `APP_GID` | 1000 | User the app containers run as. |
| `TOKENS_DIR`, `MODELS_DIR` | `./tokens`, `./models` | Folders. `./openringdetector.sh setup` downloads into `MODELS_DIR`; when you run the download script yourself, set it in the shell. |
| `WEB_PORT` | 9554 | Web app. |
| `API_PORT` | 9553 | API. Its documentation is at `/api/docs`. |
| `NTFY_PORT` | 9552 | ntfy. |
| `DB_HOST_PORT` | 9550 | Database, on this computer only. |
| `DB_USER`, `DB_NAME` | `postgres`, `ring` | Database user and name. |

## Recognition and visits

The defaults were measured; see the [design](https://github.com/davidamacey/OpenRingDetector/blob/main/docs/design/v3_plan.md) before changing them.

| Setting | Default | Meaning |
| --- | --- | --- |
| `READ_PLATES` | true | Read licence plates of vehicles. |
| `FACE_RECOGNITION` | false | See [Face recognition](../guides/faces.md). |
| `MAX_FRAMES` | 12 | Frames of each clip that are looked at. |
| `DETECTOR_THRESHOLD` | 0.4 | Lowest score of the object detector that counts. |
| `VEHICLE_THRESHOLD` | 0.35 | Lowest similarity for a vehicle to match a named one. |
| `VEHICLE_SURE` | 0.6 | One frame of the clip has to reach this for the match to count. |
| `FACE_THRESHOLD` | 0.5 | Lowest similarity for a face to match a named person. |
| `ONNX_THREADS` | 4 | Processor threads for each model. |
| `MIN_VISIT_MINUTES` | 15 | The shortest visit. See the visit rules in the design. |
| `DEPARTURE_MISSES` | 2 | Checks without the parked car before it counts as gone. |
| `VISIT_TIMEOUT_HOURS` | 6 | A visit with no sighting for this long is closed. |
| `SNAPSHOT_CHECK_MINUTES` | 15 | How often to look while someone is there. |

## Set by Docker Compose

Docker Compose sets these itself, so they matter only when you run the program outside it: `DB_HOST`, `DB_PORT`, `ARCHIVE_DIR` and `MODELS_DIR` (inside the containers), `RING_TOKEN_PATH` and `RING_FCM_CREDENTIALS_PATH` (default `tokens/token.cache` and `tokens/fcm_credentials.json`), `NTFY_URL` (made from `NTFY_PUBLISH_URL` or `NTFY_TOPIC`) and `ONNX_DEVICE` (`cuda` with `docker-compose.gpu.yml`, otherwise `cpu`).
