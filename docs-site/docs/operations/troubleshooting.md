---
description: Common problems and what to do about them.
---

# Troubleshooting

Start with the **Setup** page, then `./openringdetector.sh logs`.

| Problem | What to do |
| --- | --- |
| "Permission denied" in the logs | `archive/` or `tokens/` belong to another user. See [the folders](../getting-started/install.md#1-get-the-code-and-make-the-folders). |
| Setup says models are missing | `bash scripts/download_models.sh`, then `docker compose up -d`. |
| "Not signed in to Ring", or Ring no longer accepts the sign-in | Sign in on **Setup**, or run `docker compose run --rm worker auth`. |
| "The tokens folder has to belong to the user" | See [the folders](../getting-started/install.md#1-get-the-code-and-make-the-folders). After an update, run `docker compose up -d` so that the API gets the folder. |
| Events show "no recording" | Check that the camera has a Ring subscription with recording. A failed clip has a **Try again** button. |
| Events arrive minutes late | Push is down and history is used. Setup shows it. |
| No alerts | Press **Send a test** on **Alerts**. The error is shown there. |
| Phone or other computer cannot connect | Set `BIND_ADDR=0.0.0.0` and `API_TOKEN`, then `docker compose up -d`. |
| The car is not recognised | Add more examples, especially at night and from the far end of the drive. |
| Changes in the code have no effect | The published images do not hold them: run `./setup-openringdetector.sh --build`. In a `--build` install, `docker compose up -d --build`. |
