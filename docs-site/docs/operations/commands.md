---
description: The launcher, the ringd commands and the logs.
---

# Commands

## The launcher

Run `./openringdetector.sh help` in the project folder, or from anywhere with its full path.

| Command | What it does |
| --- | --- |
| `setup` | Makes `.env`, the folders and the models, pulls the images (or builds them). `--no-models` skips the download. |
| `start` | Starts everything and prints the address. |
| `login` | Signs in to Ring from the terminal. |
| `stop` | Stops everything. |
| `restart` | Restarts, to pick up changes to `.env`. |
| `update` | Pulls the images of `IMAGE_TAG` (a `--build` install is rebuilt), then restarts. |
| `status` | Shows what runs. |
| `logs` | Follows the worker's log, or another service's: `logs api`. |
| `backup` | Saves the database to `backups/`. See [Backup and restore](backup-restore.md). |
| `restore` | Replaces the database with a backup. Asks first. |
| `uninstall` | Removes the containers, images and database. Asks first. |

## The program

`ringd` runs inside the containers: `docker compose run --rm worker COMMAND`.

| Command | What it does |
| --- | --- |
| `auth` | Signs in to Ring. |
| `import` | Adds video files as events. See [Older clips](../guides/older-clips.md). |
| `history` | Reads Ring's history further back. |
| `visits --rebuild` | Puts the past visits together again from the stored clips. |
| `migrate` | Creates or upgrades the database. Compose runs it at every start. |
| `worker`, `api` | The two long-running services. |
| `healthcheck` | Fails when the worker has stopped. |
| `openapi` | Prints the API contract. |
