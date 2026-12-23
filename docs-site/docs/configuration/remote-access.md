---
description: Reach the app and your alerts from outside your home, safely.
---

# Remote access

- A VPN into your network is the simplest safe way.
- Or put a reverse proxy with HTTPS in front of the web app (port 9554) and ntfy (port 9552). Set `PUBLIC_URL` and `NTFY_BASE_URL` to the `https://` addresses. If the proxy runs on the same computer, `BIND_ADDR` can stay `127.0.0.1`. To keep opening the app by its LAN address as well, put that address in `ALLOWED_HOSTS`.
- Always set `API_TOKEN`. Without it, anyone who can reach the app can use it. They could also sign in to a Ring account of their own while none is connected; a sign-in that works cannot be replaced without the token. Do not forward the plain HTTP ports from your router.

`READ_TOKEN` is a second token that can only read. It is meant for Open WebUI.

See [Security](../operations/security.md) for what each caller can do.
