---
description: Install with the setup script, the launcher or step by step.
---

# Install

The images are published on Docker Hub as `davidamacey/openringdetector-app`, `-gpu`, `-web` and `-postgres`. To build them from the source instead, run `./setup-openringdetector.sh --build` in a clone.

## With the setup script

On a computer with Docker, `curl` and `sha256sum`:

```bash
curl -fsSL https://raw.githubusercontent.com/davidamacey/OpenRingDetector/v3.1.0/setup-openringdetector.sh | bash
```

In a clone, run `./setup-openringdetector.sh` instead. The script:

- fetches the compose files and scripts of that release into `~/openringdetector` (the one-line form only; `OPENRINGDETECTOR_DIR` names another folder);
- writes `.env` with a random database password, sign-in token and ntfy topic, and your time zone. In an `.env` that is there, it fills only an empty `DB_PASSWORD` or `API_TOKEN` and sets `IMAGE_TAG` to the release;
- downloads the models (about 200 MB), pulls the images, starts everything and waits until the app answers.

Its options: `--build` (build the images from the clone), `--env-only` (write `.env` and the folders, then stop) and `--no-models`. A setting given in the environment is written to `.env`, for example `WEB_PORT=8088 ./setup-openringdetector.sh`.

Read a script before you pipe it into a shell. Then continue with [First start](first-start.md).

## With the launcher

```bash
git clone https://github.com/davidamacey/OpenRingDetector.git
cd OpenRingDetector
./openringdetector.sh setup    # makes .env with random secrets and stops: check it (step 2 below)
./openringdetector.sh setup    # makes the folders, downloads the models, pulls the images
./openringdetector.sh start    # starts everything and prints the address
```

All its commands are listed in [Commands](../operations/commands.md). The same steps by hand follow.

## By hand

### 1. Get the code and make the folders

```bash
git clone https://github.com/davidamacey/OpenRingDetector.git
cd OpenRingDetector
mkdir -p archive tokens models
```

Make the folders yourself. If Docker makes them, they belong to root and the app cannot write to them. The containers run as user 1000. If `id -u` shows another number, set `APP_UID` and `APP_GID` in the next step.

### 2. Fill in `.env`

```bash
cp .env.example .env
```

Open `.env` in an editor. Set at least these:

| Setting | What to put |
| --- | --- |
| `IMAGE_TAG` | The release you cloned, for example `3.1.0`. |
| `DB_PASSWORD` | Any long random text. Required. |
| `TIMEZONE` | Your time zone, for example `America/New_York`. |
| `BIND_ADDR` | `0.0.0.0` so that your phone can reach the server. The default, `127.0.0.1`, allows only this computer. |
| `API_TOKEN` | A sign-in token. Make one with `openssl rand -hex 24`. Without it, anyone who reaches the app can use it. |
| `PUBLIC_URL` | The address you open the app at, for example `http://<server-address>:9554`. |
| `NTFY_BASE_URL` | The address your phone uses for ntfy, for example `http://<server-address>:9552`. Away from home it must be https. |
| `NTFY_TOPIC` | A name nobody can guess. Make one with `openssl rand -hex 16`. |

`<server-address>` is a placeholder for your server's name or IP address on your network. Every setting is listed in [Settings](../configuration/settings.md).

### 3. Download the models

```bash
bash scripts/download_models.sh
```

This puts about 200 MB into `models/`. It uses Docker once to convert the object detector, so it takes a while the first time.

### 4. Start

```bash
docker compose up -d
```

The first start pulls the images. This starts the database, the worker, the API, the web app and ntfy. Then continue with [First start](first-start.md).
