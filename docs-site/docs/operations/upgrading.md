---
description: Update to new code, and move from version 2 or PostgreSQL 17.
---

# Upgrading

## Update

Make a [backup](backup-restore.md) first. `IMAGE_TAG` in `.env` names the release of the images, and setup sets it to the release of the compose files, so the two always match.

An installation made with the one-line installer: run the installer of the newer release, with its number in place of `3.0.0`. It refreshes the compose files and scripts, keeps `.env` and moves `IMAGE_TAG` to that release.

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

`update` pulls the images of `IMAGE_TAG`, or rebuilds them for a `--build` installation (no `docker-compose.prod.yml` in `COMPOSE_FILE`), and restarts. The database is migrated when the new version starts. Read the [changelog](https://github.com/davidamacey/OpenRingDetector/blob/main/CHANGELOG.md) for what changed.

## From version 2

Version 3 is a new program that uses the same database volume.

1. **Before** you update the code, stop version 2: `docker compose down`. Do **not** add `-v`; that deletes the database.
2. Keep a copy of your old `.env`, and back up the database and the `archive/` folder.
3. Update the code. Make a new `.env` from `.env.example`. Use the **same** `DB_PASSWORD`, `DB_USER` and `DB_NAME` as before.
4. Version 2 ran as root, so fix the folder owner: `sudo chown -R "$(id -u):$(id -g)" archive tokens models`
5. Follow the [install steps](../getting-started/install.md#3-download-the-models) from the model download on, including the Ring sign-in.

The first start moves the old tables to the database schema `v2`. Nothing is dropped. Old data does not show in the new app, and **you have to name your vehicles again**.

To back up a version 2 database (add your `DB_USER` and `DB_NAME` if you changed them):

```bash
docker compose up -d db
docker compose exec db pg_dump -U postgres ring > ring-backup.sql
```

## From PostgreSQL 17

Installs from before December 2026 ran PostgreSQL 17. The new image cannot open those files, so the data is copied once. With the old version still running, update the code, then run:

```bash
scripts/upgrade_db_pg18.sh
```

It stops the worker and the API, dumps the database to `backups/`, starts PostgreSQL 18 on the same volume, restores, migrates, checks that every table has as many rows as before, and starts the rest. The PostgreSQL 17 files stay in the volume and the dump stays in `backups/`: to go back, check out the previous version and run `docker compose up -d`.

Coming from version 2: in step 1 above run `docker compose stop` instead, start the old database alone (`docker compose start db`) before you update the code, and run the script before step 5.
