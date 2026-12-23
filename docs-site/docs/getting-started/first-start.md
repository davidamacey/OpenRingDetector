---
description: Sign in to Ring, set up alerts on your phone and open the app.
---

# First start

## Sign in to Ring

Open `PUBLIC_URL` in a browser (on the server itself, `http://localhost:9554`), enter the `API_TOKEN` if you set one, and go to **Setup**. Under **Ring account**, enter your Ring email, your password and the code Ring sends you (two-factor sign-in). The page then shows your cameras.

Over plain HTTP, others on your network could read the password. The page warns you. Use HTTPS or the server's own browser at `localhost`, or sign in from a terminal instead:

```bash
docker compose run --rm worker auth
```

The password goes to Ring and is not stored. A token is saved in `tokens/`. Keep that folder private. The worker connects within about ten seconds. On first connection it also reads recent history, up to 48 hours back.

To watch only some cameras, set `RING_CAMERA_NAME` to their names as shown in the Ring app, separated by commas.

## Set up alerts on your phone

**ntfy.** Install the ntfy app. Add your server (`NTFY_BASE_URL`) and subscribe to your `NTFY_TOPIC`. **Anyone who can reach the server and knows the topic can read your alerts, including the pictures.** So the topic must be hard to guess.

On an iPhone, alerts arrive at once only through ntfy.sh. Nothing is sent there by default: to turn it on, set `NTFY_UPSTREAM_BASE_URL=https://ntfy.sh` in `.env`. Your server then sends ntfy.sh a message id, not the message.

To use ntfy.sh or another ntfy server instead, set `NTFY_PUBLISH_URL` to the address with the topic, and `NTFY_TOKEN` if it needs one. For an ntfy server that another compose project runs for the whole house, see [Compose files](../configuration/compose-files.md#a-shared-ntfy-server).

Away from home, an iPhone shows only "New message" unless `NTFY_BASE_URL` is an https address it can reach over the mobile network. The **Setup** page says so while it is not. Alerts carry an "Open" link only when `PUBLIC_URL` is https. See [Remote access](../configuration/remote-access.md).

**Email**, as well or instead: set `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` and `EMAIL_TO`. Use port 587 or 465.

After changing `.env`, run `docker compose up -d` again. Then open the app, go to **Alerts** and press **Send a test**.

## Open the app

The **Setup** page lists what works and what is left to do. The pages are described in the [introduction](introduction.md#what-it-does).

Next: [name your known visitors](../guides/known-visitors.md) and look at [the alerts](../guides/alerts.md).
