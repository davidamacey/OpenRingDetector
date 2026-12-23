---
description: Add video files you have, or read Ring's history further back.
---

# Older clips

## Add video files

You can add video files you already have. This works without a Ring account, so it is also a way to try the app without waiting for motion.

```bash
docker compose run --rm -v "$PWD/clips:/in:ro" worker import /in/clip.mp4 --camera Porch
```

`--at 2026-01-31T09:00` sets the recording time. Without it the file's date is used. All files in one command get the same `--at` time. A clip more than three hours old sends no arrival alert and can only add a past visit.

## Analyse older clips from Ring

```bash
docker compose run --rm worker history --days 90   # read Ring's history back 90 days (at most 180)
docker compose run --rm worker history --resume    # work on events that were put off, now
docker compose run --rm worker history --resume --sample 200    # only a random 200 of them
```

The worker reads the history within `HISTORY_MINUTES` and queues every event it did not have. It takes new motion first and the old clips one at a time, `BACKFILL_GAP_S` seconds apart, so that Ring is not flooded. The **Setup** page shows how many wait and about how long that takes.

`--sample N` (1 to 5000) releases N of the put-off events, picked at random and spread as evenly over the calendar months as they go, and prints how many of each month. The others stay put off until the time they were put off to. Before an old event is given up as not listed, the worker reads Ring's history again.
