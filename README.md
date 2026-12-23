# OpenRingDetector

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)

OpenRingDetector watches a Ring camera and tells you only what matters. It was built for a house you
rent out and do not live in.

- The housekeeper arrived or left, so you know she came and what to pay.
- A bear, snow on the ground, or anything else you describe in words.
- An accident or damage (needs a vision model, see below).
- The doorbell rang.

It keeps the useful footage, deletes the rest after a while, and lets you search it in a web app or
ask about it in Open WebUI. The analysis runs on your own computer, on the processor. No graphics
card is needed.

## Read this first

- **Ring keeps the recordings.** OpenRingDetector downloads each clip from Ring. That needs a Ring
  subscription with video recording for the camera. Without it you get at best one still picture per
  event, and many events fail with "no Ring subscription".
- **It is not a safety system.** It can miss things and it can be wrong. Alerts arrive after Ring has
  prepared the clip, usually a minute or two after the motion. The doorbell alert does not wait for
  the clip.
- **It has not been tested against a live Ring account yet.** See [Status](#status).

## How it works

```mermaid
flowchart LR
    C[Ring camera] --> R[Ring cloud]
    R -->|push and history| W[worker]
    W --> A[objects, known cars, wildlife, snow]
    A --> D[(PostgreSQL and clip folder)]
    D --> N[alerts by ntfy or email]
    D --> V[vision model, optional]
    D --> API[API]
    API --> UI[web app]
    API --> O[Open WebUI, optional]
```

1. Ring sends a push message when the camera sees motion. Ring history is also read every few
   minutes, so a lost push loses nothing.
2. The worker saves the clip and picks up to 12 pictures from it.
3. It finds people, vehicles and animals. It compares vehicles with the ones you named.
4. It updates visits (arrived, left) and sends alerts.
5. If you set up a vision model, it then writes a sentence about the clip and checks for an incident.

## Requirements

- A Linux computer that stays on, with Docker and Docker Compose.
- `curl` and `sha256sum` (present on most Linux systems), for the model download.
- Internet access.
- A Ring camera or doorbell, and a Ring subscription for the recordings.
- Memory: the worker used about 1.3 GB and the API about 0.3 GB in tests. The database, the web
  server and ntfy come on top.
- Disk: clips are limited to 100 GB by default. Pictures and the database need some space besides.
- A phone with the [ntfy](https://ntfy.sh) app, or an email account that can send mail.

## Set up

### 1. Get the code and make the folders

```bash
git clone https://github.com/davidamacey/OpenRingDetector.git
cd OpenRingDetector
mkdir -p archive tokens models
```

Make the folders yourself. If Docker makes them, they belong to root and the app cannot write to
them. The containers run as user 1000. If `id -u` shows another number, set `APP_UID` and `APP_GID`
in the next step.

### 2. Fill in `.env`

```bash
cp .env.example .env
```

Open `.env` in an editor. Set at least these:

| Setting | What to put |
|---|---|
| `DB_PASSWORD` | Any long random text. Required. |
| `TIMEZONE` | Your time zone, for example `America/New_York`. |
| `BIND_ADDR` | `0.0.0.0` so that your phone can reach the server. The default, `127.0.0.1`, allows only this computer. |
| `API_TOKEN` | A sign-in token. Make one with `openssl rand -hex 24`. Required if `BIND_ADDR` is `0.0.0.0`. |
| `PUBLIC_URL` | The address you open the app at, for example `http://<server-address>:9554`. |
| `NTFY_BASE_URL` | The address your phone uses for ntfy, for example `http://<server-address>:9552`. Away from home it must be https. |
| `NTFY_TOPIC` | A name nobody can guess. Make one with `openssl rand -hex 16`. |

`<server-address>` is a placeholder for your server's name or IP address on your network.

### 3. Download the models

```bash
bash scripts/download_models.sh
```

This puts about 200 MB into `models/`. It uses Docker once to convert the object detector, so it
takes a while the first time.

### 4. Start

```bash
docker compose up -d
```

The first start builds the images. This starts the database, the worker, the API, the web app and
ntfy.

### 5. Sign in to Ring

Open `PUBLIC_URL` in a browser, enter the `API_TOKEN` if you set one, and go to **Setup**. Under
**Ring account**, enter your Ring email, your password and the code Ring sends you (two-factor
sign-in). The page then shows your cameras.

Over plain HTTP, others on your network could read the password. The page warns you. Use HTTPS or
the server's own browser at `localhost`, or sign in from a terminal instead:

```bash
docker compose run --rm worker auth
```

The password goes to Ring and is not stored. A token is saved in `tokens/`. Keep that folder
private. The worker connects within about ten seconds. On first connection it also reads recent history, up to 48 hours back.

To watch only some cameras, set `RING_CAMERA_NAME` to their names as shown in the Ring app,
separated by commas.

### 6. Set up alerts on your phone

**ntfy.** Install the ntfy app. Add your server (`NTFY_BASE_URL`) and subscribe to your
`NTFY_TOPIC`. **Anyone who can reach the server and knows the topic can read your alerts, including
the pictures.** So the topic must be hard to guess.

iPhones only wake up through ntfy.sh. By default your server sends ntfy.sh a message id, not the
message. To turn that off, set `NTFY_UPSTREAM_BASE_URL=` (empty) in `.env`.

To use ntfy.sh or another ntfy server instead, set `NTFY_PUBLISH_URL` to the address with the topic,
and `NTFY_TOKEN` if it needs one.

For an ntfy server that another compose project runs for the whole house, add
`docker-compose.ntfy-shared.yml` to `COMPOSE_FILE`: the bundled ntfy is then not started, and the app
joins that server's Docker network (`SHARED_NTFY_NETWORK`, default `homelab_ntfy`). Set
`NTFY_PUBLISH_URL=http://homelab-ntfy/<topic>`, `NTFY_TOKEN` and `NTFY_BASE_URL`.

Away from home, an iPhone shows only "New message" unless `NTFY_BASE_URL` is an https address it can
reach over the mobile network. The **Setup** page says so while it is not. Alerts carry an "Open"
link only when `PUBLIC_URL` is https.

**Email**, as well or instead: set `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` and
`EMAIL_TO`. Use port 587 or 465.

After changing `.env`, run `docker compose up -d` again. Then open the app, go to **Alerts** and
press **Send a test**.

### 7. Open the app

Open `PUBLIC_URL` in a browser and enter the `API_TOKEN`. The **Setup** page lists what works and
what is left to do.

| Page | What it shows |
|---|---|
| Overview | Who is there now, what to pay, recent events. |
| Timeline | Every clip, with search. |
| Visits | Arrivals, departures and payments. |
| Known | The vehicles and people you named. |
| Alerts | What you are told about, and what was sent. |
| Setup | A checklist and storage use. |

### 8. Name the housekeeper's car

1. Wait for a clip with her car in it. Open it from the **Timeline**.
2. Select the box around the car.
3. Press **Name this vehicle**.
4. Give a name, for example `Housekeeper`. Tick **leave and have to be paid** and set the amount.
   A payment link is optional.
5. Press **Save and learn**.

From the next clip on, you are told when she arrives and leaves. Visits are not created for past
clips. A reminder comes every 24 hours until you press **Mark paid**.

To help it learn:

- **Add a night example.** The camera has no colour at night, so the car looks different. Open a
  night clip, select the car and press **This is Housekeeper**.
- If it names the wrong car, select the box and press **Not Housekeeper**.
- A readable licence plate, if you enter one, settles the question.

### Try it without waiting for motion

You can add video files you already have. This works without a Ring account.

```bash
docker compose run --rm -v "$PWD/clips:/in:ro" worker import /in/clip.mp4 --camera Porch
```

`--at 2026-01-31T09:00` sets the recording time. Without it the file's date is used. All files in one
command get the same `--at` time. An old date can open a visit that is closed again at once, with an
alert, so name vehicles first only if you want that.

### Analyse older clips from Ring

```bash
docker compose run --rm worker history --days 90   # read Ring's history back 90 days (at most 180)
docker compose run --rm worker history --resume    # work on events that were put off, now
```

The worker reads the history within `HISTORY_MINUTES` and queues every event it did not have. It
takes new motion first and the old clips one at a time, `BACKFILL_GAP_S` seconds apart, so that Ring
is not flooded. The **System** page shows how many wait and about how long that takes.

## Alerts

These are set up on first start. Switch them on or off on the **Alerts** page.

| Alert | On at first | Note |
|---|---|---|
| Bear | yes | Urgent. |
| Snow on the ground | yes | Sent when snow appears, not for every clip. |
| Accident or damage | yes | Works only with a vision model. |
| Doorbell | yes | |
| Deer | no | |
| Person | no | |

Arrival and departure alerts are set per vehicle or person, on the **Known** page.

**Add one in words:** on **Alerts**, press **New alert**, choose **Anything, in words**, and describe
the thing, for example `a photo of a delivery van`. Press **Try on past clips** and move the slider
until the right clips pass. Then **Save**. Choose **How it looks** for a state of the place, such as
standing water. Words work for things that are easy to see. They cannot judge actions, such as
someone falling.

An alert stays quiet for a set time after it fires. Arrival and new-event alerts older than three
hours are not sent. Set `DIGEST_HOUR` (0 to 23) for a short daily summary.

## Accidents and summaries (optional)

These need a vision model. It is off unless you set one of these in `.env`:

- **Your own model:** an OpenAI-compatible server. Set `VLM_URL` (including `/v1`, for example
  `http://host.docker.internal:8000/v1` for a server on the same computer), `VLM_MODEL`, and
  `VLM_API_KEY` if it needs one. The model must accept pictures and JSON schema output.
- **Claude:** set `ANTHROPIC_API_KEY`. `ANTHROPIC_MODEL` chooses the model.

**With Claude, a contact sheet of each clip is sent to Anthropic**, with whoever is in it, and a short
note listing what was detected, including the names you gave. Anthropic charges for it.

If both are set, your own server is asked first and Claude is asked when it fails. So pictures can
still go to Anthropic. Leave `ANTHROPIC_API_KEY` empty if they must not.

The model runs after the other alerts are sent, so a slow model delays nothing else.

## Storage and retention

Files are in `ARCHIVE_DIR` (default `./archive`). The database is in a Docker volume. It is
PostgreSQL 18 with pgvector and VectorChord, built from `docker/postgres` on the first start.

| Footage | Kept |
|---|---|
| Routine clips | `KEEP_ROUTINE_DAYS`, 14 days |
| Known visitors, wildlife, incidents, clips that set off an alert | `KEEP_IMPORTANT_DAYS`, 365 days |
| Clips you press **Keep** on | for good |

After that, the clip and most of its pictures are deleted. The record and its best picture stay. If
clips take more than `ARCHIVE_MAX_GB` (100), the oldest routine clips go first. Important and kept
clips are not removed for size.

## Ask in Open WebUI (optional)

A read-only tool lets a model answer "was the housekeeper there this week?" or "any bears lately?".
See [integrations/openwebui/README.md](integrations/openwebui/README.md).

## Face recognition (optional)

It is off by default. To recognise people you name:

```bash
bash scripts/download_models.sh --faces
```

Set `FACE_RECOGNITION=true` in `.env`, run `docker compose up -d`, then name a person from a clip the
same way as a car.

- **Licence:** the face models come from InsightFace. Their weights are for non-commercial research
  only. Check that your use is allowed.
- **Privacy:** while it is on, a face vector is stored for every clear face, also of people you have
  not named. It stays in the database after the clip is deleted. Guests may need to be told; check
  the law where the camera is.

## Graphics card (optional)

Not needed. To run the worker's models on an NVIDIA card, install the NVIDIA Container Toolkit, set
this in `.env`, and run `docker compose up -d --build`:

```bash
COMPOSE_FILE=docker-compose.yml:docker-compose.gpu.yml
```

`GPU_ID` chooses the card (default 0). For Open WebUI as well, add
`:docker-compose.openwebui.yml` to the same line.

On an RTX 3080 Ti the detector took 20 to 28 ms a picture instead of about 190 ms, with 400 MiB of
graphics memory. The other models stay on the processor, so a whole clip gains less than that.

## Access from outside your home

- A VPN into your network is the simplest safe way.
- Or put a reverse proxy with HTTPS in front of the web app (port 9554) and ntfy (port 9552). Set
  `PUBLIC_URL` and `NTFY_BASE_URL` to the `https://` addresses. If the proxy runs on the same
  computer, `BIND_ADDR` can stay `127.0.0.1`. To keep opening the app by its LAN address as well,
  put that address in `ALLOWED_HOSTS`.
- Always set `API_TOKEN`. Without it, anyone who can reach the app can use it. They could also sign in
  to a Ring account of their own while none is connected; a sign-in that works cannot be replaced
  without the token. Do not forward the plain HTTP ports from your router.

`READ_TOKEN` is a second token that can only read. It is meant for Open WebUI.

## Settings

`.env.example` lists the common settings with comments. These also work:

| Setting | Default | Meaning |
|---|---|---|
| `APP_UID`, `APP_GID` | 1000 | User the app containers run as. |
| `WEB_PORT` | 9554 | Web app. |
| `API_PORT` | 9553 | API. Its documentation is at `/api/docs`. |
| `NTFY_PORT` | 9552 | ntfy. |
| `DB_HOST_PORT` | 9550 | Database, on this computer only. |
| `DB_USER`, `DB_NAME` | `postgres`, `ring` | Database user and name. |
| `TOKENS_DIR`, `MODELS_DIR` | `./tokens`, `./models` | Folders. For another `MODELS_DIR`, also set it in the shell when running the download script. |
| `EMAIL_FROM` | `SMTP_USER` | Sender address. |
| `MIN_VISIT_MINUTES` | 15 | See visit rules in [the design](docs/design/v3_plan.md). |
| `DEPARTURE_MISSES` | 2 | Checks without the parked car before it counts as gone. |
| `VISIT_TIMEOUT_HOURS` | 6 | A visit with no sighting for this long is closed. |
| `SNAPSHOT_CHECK_MINUTES` | 15 | How often to look while someone is there. |
| `HISTORY_MINUTES` | 5 | How often Ring history is read. |
| `CLIP_WAIT_MINUTES` | 10 | How long to wait for Ring to make a clip before the event is marked "no recording". |
| `BACKFILL_GAP_S` | 3 | Seconds between calls to Ring for old clips (`ringd history`). New motion never waits for it. |
| `BACKFILL_AHEAD` | 2 | Old clips downloaded ahead while one is analysed. |
| `BACKFILL_DESCRIBE_QUIET` | false | Also describe old clips in which nothing was found. New clips are always described. |
| `PAYMENT_REMINDER_HOURS` | 24 | How often an unpaid visit is reminded about. |
| `READ_PLATES` | true | Read licence plates of vehicles. |
| `MAX_FRAMES` | 12 | Frames of each clip that are looked at. |
| `DETECTOR_THRESHOLD` | 0.4 | Lowest score of the object detector that counts. |
| `VEHICLE_THRESHOLD` | 0.35 | Lowest similarity for a vehicle to match a named one. |
| `VEHICLE_SURE` | 0.6 | One frame of the clip has to reach this for the match to count. |
| `FACE_THRESHOLD` | 0.5 | Lowest similarity for a face to match a named person. |
| `ONNX_THREADS` | 4 | Processor threads for each model. |

Docker Compose sets these itself, so they matter only when you run the program outside it:
`DB_HOST`, `DB_PORT`, `ARCHIVE_DIR` and `MODELS_DIR` (inside the containers), `RING_TOKEN_PATH`
and `RING_FCM_CREDENTIALS_PATH` (default `tokens/token.cache` and `tokens/fcm_credentials.json`),
`NTFY_URL` (made from `NTFY_PUBLISH_URL` or `NTFY_TOPIC`) and `ONNX_DEVICE` (`cuda` with
`docker-compose.gpu.yml`, otherwise `cpu`).

## Upgrade from version 2

Version 3 is a new program that uses the same database volume.

1. **Before** you update the code, stop version 2: `docker compose down`. Do **not** add `-v`; that
   deletes the database.
2. Keep a copy of your old `.env`, and back up the database and the `archive/` folder.
3. Update the code. Make a new `.env` from `.env.example`. Use the **same** `DB_PASSWORD`, `DB_USER`
   and `DB_NAME` as before.
4. Version 2 ran as root, so fix the folder owner:
   `sudo chown -R "$(id -u):$(id -g)" archive tokens models`
5. Follow the set-up steps from step 3, including the Ring sign-in.

The first start moves the old tables to the database schema `v2`. Nothing is dropped. Old data does
not show in the new app, and **you have to name your vehicles again**.

To back up the database (add your `DB_USER` and `DB_NAME` if you changed them):

```bash
docker compose up -d db
docker compose exec db pg_dump -U postgres ring > ring-backup.sql
```

## Upgrade the database from PostgreSQL 17

Installs from before December 2026 ran PostgreSQL 17. The new image cannot open those files, so the
data is copied once. With the old version still running, update the code, then run:

```bash
scripts/upgrade_db_pg18.sh
```

It stops the worker and the API, dumps the database to `backups/`, starts PostgreSQL 18 on the same
volume, restores, migrates, checks that every table has as many rows as before, and starts the rest.
The PostgreSQL 17 files stay in the volume and the dump stays in `backups/`: to go back, check out
the previous version and run `docker compose up -d`. Coming from version 2: in step 1 run
`docker compose stop` instead, start the old database alone (`docker compose start db`) before you
update the code, and run the script before step 5.

## Troubleshooting

Start with the **Setup** page, then `docker compose logs -f worker`.

| Problem | What to do |
|---|---|
| "Permission denied" in the logs | `archive/` or `tokens/` belong to another user. See step 1. |
| Setup says models are missing | `bash scripts/download_models.sh`, then `docker compose up -d`. |
| "Not signed in to Ring", or Ring no longer accepts the sign-in | Sign in on **Setup**, or run `docker compose run --rm worker auth`. |
| "The tokens folder has to belong to the user" | See step 1. After an update, run `docker compose up -d` so that the API gets the folder. |
| Events show "no recording" | Check that the camera has a Ring subscription with recording. A failed clip has a **Try again** button. |
| Events arrive minutes late | Push is down and history is used. Setup shows it. |
| No alerts | Press **Send a test** on **Alerts**. The error is shown there. |
| Phone or other computer cannot connect | Set `BIND_ADDR=0.0.0.0` and `API_TOKEN`, then `docker compose up -d`. |
| The car is not recognised | Add more examples, especially at night and from the far end of the drive. |
| Changes in the code have no effect | `docker compose up -d --build`. |

## Why not Frigate

[Frigate](https://frigate.video) is a good recorder, but it needs a continuous video stream. A Ring
camera sends event clips to Ring's cloud. The ring-mqtt project, which can turn Ring cameras into
streams, says continuous streaming
["is not a supported use case"](https://github.com/tsightler/ring-mqtt/wiki), including with NVR
tools like Frigate. OpenRingDetector works on the clips instead. It takes three ideas from Frigate:
review items, known names, and keeping footage by importance.

## Status

Measured on a few local clips and public photos. Treat the numbers as a first indication.

- Speed, on the processor of a busy shared server: a 94 second clip took 7 to 22 s, a short one 2 to
  4 s. The worker used about 1.3 GB of memory and the API about 0.3 GB. No graphics memory is used by
  default.
- Cars: naming the housekeeper's car once found it in both copies of the one clip available and in
  none of three other clips, including a night clip with another truck. The closest other vehicle
  scored 0.68 similarity against a floor of 0.70, the right car 0.73 or more. **The margin is thin**
  until you add more examples.
- Bears: the object detector called 7 of 10 raccoon photos a bear, so a second check was added. It
  scored the raccoons 0.02 or less except one at 0.48, and bears 0.25 to 0.98. So some false and some
  missed bear alerts can happen.
- Snow: 8 of 10 snow photos passed.
- The bear, snow and accident test clips were made from public photos. They are not real Ring
  footage.
- **Not tested yet:** a live Ring account, and real vision models (only a stand-in server).

## Models and licences

| Part | Model | Licence |
|---|---|---|
| Objects | Ultralytics YOLO26s | AGPL-3.0 (commercial use needs an Ultralytics licence) |
| Pictures and words | OpenAI CLIP ViT-B/32, int8 ONNX | MIT |
| Licence plates | [fast-alpr](https://github.com/ankandrew/fast-alpr) | MIT |
| Faces (optional) | InsightFace SCRFD-10G and ArcFace w600k_r50 | Weights for non-commercial research only |

OpenRingDetector itself is [AGPL-3.0](LICENSE). Ring access uses
[python-ring-doorbell](https://github.com/python-ring-doorbell/python-ring-doorbell). It is not made
or endorsed by Ring. The interface style comes from OpenProcessor's Cropwright, OpenAudio and
OpenSpeakers.

## Development and checks

Python 3.12 or newer, Node 22.17 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
(cd frontend && npm ci)
.venv/bin/pre-commit install
.venv/bin/pre-commit run --all-files
.venv/bin/pre-commit run --all-files --hook-stage pre-push
```

The second run adds the slower checks: mypy, the unit tests, svelte-check and the frontend tests.

The database tests need the project's PostgreSQL with pgvector and VectorChord
(`docker compose up -d db`). They create and drop their own database,
`ring_pytest`, on the server that `DB_HOST` and `DB_PORT` point at:

```bash
DB_HOST=localhost DB_PORT=9550 DB_PASSWORD=<password> .venv/bin/pytest
```

Set `TEST_DB_NAME` to use another name, for example when two checkouts test at once. Without a
reachable database those tests are skipped; with `CI=1` they fail instead. See [CLAUDE.md](CLAUDE.md) for more.
