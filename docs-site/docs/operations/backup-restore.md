---
description: Save the database, restore it and remove the app.
---

# Backup, restore and uninstall

## Backup

```bash
./openringdetector.sh backup
```

This writes the database to `backups/openringdetector-DATE-TIME.dump`, readable only by your user. Copy it somewhere safe together with:

- `.env`: the database password, tokens and keys;
- the `ARCHIVE_DIR` folder (default `archive/`): clips and pictures.

The `tokens/` folder holds the Ring sign-in. It can be left out: sign in again after a restore. The dump holds names, visits and, with face recognition, face vectors, so keep it private.

## Restore

Install the same or a newer version, put `.env` and the `archive/` folder back, then run:

```bash
./openringdetector.sh restore backups/openringdetector-DATE-TIME.dump
```

It asks first, stops the worker and the API, checks that the file can be read, replaces the database and starts everything again. If the restore fails, the worker and the API stay stopped.

## Uninstall

```bash
./openringdetector.sh uninstall
```

It asks first, then removes the containers, the images and the Docker volumes, **including the database**. `.env`, `archive/`, `tokens/`, `models/` and `backups/` stay: delete the project folder to remove them too.
