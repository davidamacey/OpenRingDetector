# OpenRingDetector

Self-hosted monitoring for Ring cameras: Ring records the clips, this app analyses them on your own computer and tells you only what matters.

**Documentation:** <https://davidamacey.github.io/OpenRingDetector/> (source in [docs-site/](docs-site/)).

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)

## What it does

- **Known visitors.** Name the housekeeper's car (or a person) once. You are told when they arrive and leave, and a pay log shows which visits are still to pay.
- **Wildlife, snow and more.** A bear, snow on the ground, the doorbell, or anything you describe in words.
- **Video timeline.** Search every clip, and see each day or week at a glance on the Activity page.
- **Daily brief.** Each morning, yesterday on your phone: what was seen, who came and what to pay; with a vision model, in a few sentences.
- **Accidents and descriptions (optional).** A vision model of your choice: your own server, Claude or OpenAI. With Claude or OpenAI, [pictures of the clip leave your home](docs-site/docs/guides/descriptions.md#what-leaves-your-home).
- **Open WebUI tool (optional).** Ask "did the housekeeper come this week?".

It was built for a house you rent out and do not live in. It keeps the useful footage and deletes the rest after a while. The analysis runs on the processor. No graphics card is needed.

Before you start:

- **Ring keeps the recordings.** A Ring subscription with video recording is needed for the camera.
- **It is not a safety system.** It can miss things and be wrong, and alerts usually arrive a minute or two after the motion.
- **It is new** and has had little use on a live Ring account: see [Status](docs-site/docs/about/status.md).

It is not made or endorsed by Ring.

## Screenshots

There are none yet: every page of the app shows the house it watches. [How it works](docs-site/docs/architecture/how-it-works.md) describes what you will see.

## Requirements

- A Linux computer that stays on, with Docker, Docker Compose v2, `curl` and `sha256sum` (and `git` to install from a clone).
- A Ring camera or doorbell with a Ring recording subscription.
- Memory: the worker used about 1.3 GB and the API about 0.3 GB in tests, plus the database and web server. Clips take at most 100 GB of disk by default.
- A phone with the [ntfy](https://ntfy.sh) app, or an email account that can send mail.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/davidamacey/OpenRingDetector/v3.0.0/setup-openringdetector.sh | bash
```

Or from a clone:

```bash
git clone https://github.com/davidamacey/OpenRingDetector.git
cd OpenRingDetector
./setup-openringdetector.sh
```

Both use the published images, and the one-line form installs into `~/openringdetector`. The script writes `.env` with a random database password, sign-in token and ntfy topic, downloads the models, pulls the images and starts everything. From a clone, `./setup-openringdetector.sh --build` builds the images from the checkout instead; do that too if an image cannot be pulled. Other ways, and every step by hand: [Install](docs-site/docs/getting-started/install.md).

## First start

1. Open `http://localhost:9554` and sign in with the `API_TOKEN` line of `.env`.
2. On **Setup**, under **Ring account**, sign in to Ring.
3. Add your ntfy server and topic in the ntfy app, then press **Send a test** on **Alerts**.
4. Open a clip with the housekeeper's car, select the box around it and give it a name.

The app listens only on this computer until you set `BIND_ADDR`: see [First start](docs-site/docs/getting-started/first-start.md) and [Remote access](docs-site/docs/configuration/remote-access.md). The app is made for a trusted network: read [Security](docs-site/docs/operations/security.md). Every setting is in [Settings](docs-site/docs/configuration/settings.md).

## Update

Make a [backup](#backup-and-restore) first. `IMAGE_TAG` in `.env` names the release of the images, and setup sets it to the release of the compose files, so the two always match.

An installation made with the one-line installer: run the installer of the newer release (the [releases page](https://github.com/davidamacey/OpenRingDetector/releases) lists them; put its number in place of `3.0.0`). It refreshes the compose files and scripts, keeps `.env` and moves `IMAGE_TAG` to that release.

```bash
curl -fsSL https://raw.githubusercontent.com/davidamacey/OpenRingDetector/v3.0.0/setup-openringdetector.sh | bash
```

A clone: check out the release, let setup move `IMAGE_TAG` to it, then update.

```bash
git fetch --tags
git checkout v3.0.0
./setup-openringdetector.sh --env-only
./openringdetector.sh update
```

`update` pulls the images of `IMAGE_TAG`, or rebuilds them for a `--build` installation.

Coming from version 2 or PostgreSQL 17 needs extra steps: [Upgrading](docs-site/docs/operations/upgrading.md).

## Backup and restore

```bash
./openringdetector.sh backup
./openringdetector.sh restore backups/openringdetector-DATE-TIME.dump
```

Also keep `.env` and the `archive/` folder: [Backup and restore](docs-site/docs/operations/backup-restore.md).

## Uninstall

```bash
./openringdetector.sh uninstall
```

It asks first, then removes the containers, images and database. Delete the folder to remove the clips and settings too.

## Development

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
(cd frontend && npm ci)
.venv/bin/pre-commit install
.venv/bin/pre-commit run --all-files
.venv/bin/pre-commit run --all-files --hook-stage pre-push
```

See [Development](docs-site/docs/developer-guide/development.md), [Releasing](docs-site/docs/development/releasing.md), the [design](docs/design/v3_plan.md), the [research notes](docs/research/README.md) and [CLAUDE.md](CLAUDE.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [code of conduct](CODE_OF_CONDUCT.md). Report security problems as [SECURITY.md](SECURITY.md) says, not in a public issue. Changes are in the [changelog](CHANGELOG.md).

OpenRingDetector is [AGPL-3.0](LICENSE). The models it uses have [their own licences](docs-site/docs/about/license-and-credits.md).
