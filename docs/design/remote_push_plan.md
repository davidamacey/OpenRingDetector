# Plan: push alerts to the owner's iPhone from any home app, away from home, with no VPN

Status: plan, 2026-12-22. Nothing here has been built or changed yet. This file lives in OpenRingDetector because
OpenRingDetector is the first app to use it; the shared pieces belong to the `run_openwebui` project (Hearth).

Placeholders, used everywhere below and in every file the plan creates: `<domain>` (the owner's domain on Cloudflare),
`<server-ip>` (this server's LAN address), `<prefix>` (a random topic prefix, `openssl rand -hex 4`), `<owner-email>`.
The real values go only into git-ignored `.env` files and the Cloudflare dashboard. All three repos are public.

## 1. Summary of the decisions

| # | Decision | Why |
|---|---|---|
| D1 | **One Cloudflare Tunnel and one ntfy server for the whole house**, run by the `run_openwebui` project as its own small compose project `hearth-edge` (folder `run_openwebui/edge/`), separate from the Hearth model stack | Owner decision: Hearth is the home hub. A separate compose project means `scripts/hearth.sh down` or a GPU shuffle never stops alerts. |
| D2 | Service definitions are **taken from OpenHomeLab** (`services/infra/cloudflared`, `services/utilities/ntfy`) and hardened (pinned images, token not on the command line, bridge network, auth). OpenHomeLab's templates are updated to the same shape afterwards (section 9). | Reuse; OpenHomeLab is the public template, `run_openwebui/edge` is the live deployment. |
| D3 | Two Docker networks, both created by `hearth-edge` with fixed names: **`homelab_ntfy`** (ntfy + every app that publishes) and **`homelab_edge`** (cloudflared + ntfy + any app page that is exposed). ntfy answers on both as **`homelab-ntfy`**. Nothing else joins them. | ntfy becomes reachable from the internet, so it must not sit on a network full of unauthenticated model APIs (`oi_net`). cloudflared only reaches what is on `homelab_edge`, so a wrong route in the dashboard cannot reach a database. A distinct alias avoids clashing with any app's own `ntfy` service. OpenHomeLab's catch-all `homelab` network does not exist on this server and is not used. |
| D4 | ntfy keeps **`upstream-base-url: https://ntfy.sh`**, sets **`base-url: https://ntfy.<domain>`**, **`auth-default-access: deny-all`**, users, access and tokens **declared in config** (`NTFY_AUTH_USERS`, `NTFY_AUTH_ACCESS`, `NTFY_AUTH_TOKENS`) from a git-ignored `.env`. | The iOS app is woken through ntfy.sh, then fetches the real message and picture from `base-url`, so `base-url` must be reachable from the internet. Declared auth is reproducible and needs no `ntfy user add` by hand. |
| D5 | **ntfy is NOT behind Cloudflare Access.** It is protected by its own tokens and passwords. App pages (optional, section 7) are behind Access. | The iPhone app and the publishers cannot do an Access browser login. |
| D6 | OpenRingDetector **stops running its own ntfy** on this server and publishes to `http://homelab-ntfy/<prefix>-ring` with its own write-only token. The bundled ntfy stays in its compose file for other people's installs and is switched off by an overlay. | One server, one phone setup. The app stays usable stand-alone. |
| D7 | The "Open" link in an alert is sent **only when `PUBLIC_URL` is `https://`**. The Setup checklist warns when the ntfy address the phone uses is `localhost` or plain `http`. | An `http://localhost` link is a dead tap on a phone; an `http` ntfy base-url means "New message" with no text away from home. |

What exists today (checked read-only on 2026-12-22):

- No `cloudflared` container and no second ntfy run on this server. No `homelab` network exists.
- The only ntfy is OpenRingDetector's `ringdetector-ntfy-1` (`binwiederhier/ntfy:v2.39.0`, volume `ringdetector_ntfy_data`,
  network `ringdetector_default`). It has **no auth**, its `NTFY_BASE_URL` is plain `http` on the LAN address, and it
  sets no `NTFY_CACHE_DURATION`, so its 72 h attachment expiry is cut to ntfy's 12 h default cache (the docs say the
  attachment expiry is capped at `cache-duration`).
- `/mnt/nvm/repos/run_ntfy` (2023) holds the earlier ntfy + `cloudflare-tunnel` sidecar setup (its `server.yml` sets
  `base-url`, `auth-file`, `auth-default-access`, `upstream-base-url`). Neither container exists on this server now.
  Whether that tunnel still exists in the Cloudflare dashboard, or runs a connector on another machine, cannot be seen
  from here: the owner checks in step O2.
- Hearth's Open WebUI (`hearth-webui`) listens on the LAN address only. `run_openwebui` has no reverse proxy and no
  exposure plan. Its plan `docs/design/hearth_search_memory_alerts_plan.md` section 3 (status alerts) is not built yet
  and assumed the ring ntfy would join `oi_net` as `ntfy`; this plan replaces that assumption (section 6).

## 2. How it works

```text
 iPhone (cellular)                      Cloudflare edge                      this server
 ntfy app ── https://ntfy.<domain> ──►  TLS, tunnel route  ══ tunnel ══►  cloudflared ─┐ homelab_edge
     ▲                                                                               ▼
     │ "New message" wake-up                                                    homelab-ntfy (ntfy)
 APNs ◄── ntfy.sh ◄── poll request (message id + SHA-256 of topic URL) ─────────────┘   ▲ homelab_ntfy
                                                                                       │ http://homelab-ntfy/<topic>
                                                         ring worker/api, hearth-gateway, other apps (token each)
```

1. An app PUTs/POSTs the alert (text and picture) to `http://homelab-ntfy/<prefix>-<app>` on `homelab_ntfy`, with
   `Authorization: Bearer <its token>`. Nothing leaves the house for this step.
2. ntfy stores it and sends ntfy.sh a poll request: the message id and the SHA-256 of the topic URL, body "New message".
3. ntfy.sh wakes the iPhone through APNs. The app fetches the real message from `https://ntfy.<domain>` (through the
   tunnel, signed in as the phone user) and the picture from `https://ntfy.<domain>/file/<id>.jpg`.

Who sees what:

| Party | Sees | Does not see |
|---|---|---|
| ntfy.sh (upstream) | message ids, the SHA-256 of each topic URL, how many alerts and when, the server's public IP address (it sends the poll request) | titles, text, pictures, topic names |
| Apple (APNs) | a generic "New message" push to the device | content |
| Cloudflare | everything that passes through the tunnel in clear text: titles, text, pictures, the phone's login (TLS ends at Cloudflare's edge) | traffic that stays on `homelab_ntfy` |
| Anyone on the internet | that `ntfy.<domain>` exists and answers `/v1/health` | any topic (deny-all), any publish |

If the owner does not want Cloudflare to see alert content, the same recipe works with Tailscale Funnel (TLS ends on
this server, no domain needed); see the research note `.claude/work/research_plates_push.md`, question 2.

## 3. Shared stack: `run_openwebui/edge/` (agent: **runopenwebui**)

Files to create (all in `/mnt/nvm/repos/run_openwebui`):

| File | Content |
|---|---|
| `edge/compose.yaml` | the stack below, top-level `name: hearth-edge` |
| `edge/.env.example` | every setting below with placeholders and comments; no real value |
| `scripts/edge.sh` | `up`, `down`, `status`, `logs`, `test` (wraps `docker compose -f edge/compose.yaml`) |
| `scripts/edge_secrets_init.sh` | makes the ntfy users, hashes and tokens into `edge/.env` without printing them (below) |
| `docs/REMOTE_ACCESS.md` | what runs, who sees what (copy the table from section 2), the owner's steps (section 8), checks, rollback |
| `.gitignore` | add `edge/tunnel_token` (`.env` is already ignored in every folder: confirm with `git check-ignore edge/.env edge/tunnel_token`) |
| tests in `tests/hearth/unit/test_edge_compose.py` | parse `edge/compose.yaml` and assert the security-relevant settings (list under "Checks") |

### 3.1 `edge/compose.yaml`

```yaml
name: hearth-edge

services:
  ntfy:
    image: binwiederhier/ntfy:v2.39.0@sha256:<digest>     # same version as OpenRingDetector; pin the digest (rules/docker.md)
    command: serve
    restart: unless-stopped
    env_file: .env                     # NTFY_AUTH_USERS, NTFY_AUTH_ACCESS, NTFY_AUTH_TOKENS, NTFY_BASE_URL
    environment:
      NTFY_BASE_URL: ${NTFY_BASE_URL:?set NTFY_BASE_URL=https://ntfy.<domain> in edge/.env}
      NTFY_UPSTREAM_BASE_URL: https://ntfy.sh
      NTFY_BEHIND_PROXY: "true"
      NTFY_PROXY_FORWARDED_HEADER: CF-Connecting-IP
      NTFY_AUTH_FILE: /var/lib/ntfy/user.db
      NTFY_AUTH_DEFAULT_ACCESS: deny-all
      NTFY_ENABLE_SIGNUP: "false"
      NTFY_ENABLE_LOGIN: "false"
      NTFY_WEB_ROOT: disable           # the iPhone app needs no web app; see open question Q4
      NTFY_CACHE_FILE: /var/lib/ntfy/cache.db
      NTFY_CACHE_DURATION: 72h         # must be >= the attachment expiry, which is capped at it
      NTFY_ATTACHMENT_CACHE_DIR: /var/lib/ntfy/attachments
      NTFY_ATTACHMENT_FILE_SIZE_LIMIT: 10M
      NTFY_ATTACHMENT_TOTAL_SIZE_LIMIT: 1G
      NTFY_ATTACHMENT_EXPIRY_DURATION: 72h
      NTFY_VISITOR_REQUEST_LIMIT_EXEMPT_HOSTS: ${NTFY_PUBLISHER_SUBNET}   # the homelab_ntfy subnet below
      TZ: ${TZ:-America/New_York}
    volumes: ["ntfy_data:/var/lib/ntfy"]
    # No host port: admin through `docker compose exec`, phones through the tunnel.
    networks:
      ntfy:  { aliases: [homelab-ntfy] }
      edge:  { aliases: [homelab-ntfy] }
    healthcheck:
      test: ["CMD-SHELL", "wget -q --tries=1 http://localhost:80/v1/health -O - | grep -Eo '\"healthy\"\\s*:\\s*true' || exit 1"]
      interval: 60s
      timeout: 10s
      retries: 3
      start_period: 20s
    security_opt: ["no-new-privileges:true"]
    logging: { driver: json-file, options: { max-size: 10m, max-file: "3" } }

  cloudflared:
    image: cloudflare/cloudflared:<release>@sha256:<digest>   # a current release >= 2025.4.0 (needed for --token-file); never :latest
    restart: unless-stopped
    user: "${EDGE_UID:-1000}:${EDGE_GID:-1000}"                # reads the 0600 token file owned by the owner
    command: ["tunnel", "--no-autoupdate", "--metrics", "0.0.0.0:2000", "run", "--token-file", "/run/secrets/tunnel_token"]
    secrets: [tunnel_token]
    networks: [edge]
    depends_on: { ntfy: { condition: service_healthy } }
    security_opt: ["no-new-privileges:true"]
    cap_drop: [ALL]
    logging: { driver: json-file, options: { max-size: 10m, max-file: "3" } }

secrets:
  tunnel_token:
    file: ./tunnel_token               # git-ignored, written by the owner (step O4)

volumes:
  ntfy_data:

networks:
  ntfy:
    name: homelab_ntfy
    ipam: { config: [{ subnet: "${NTFY_PUBLISHER_SUBNET}" }] }
  edge:
    name: homelab_edge
```

Notes for the implementing agent:

- **Token never on the command line.** OpenHomeLab's file passes `--token ${CLOUDFLARE_TUNNEL_TOKEN}` in `command`, which
  shows in `docker inspect` and `ps`. `--token-file` (cloudflared >= 2025.4.0) avoids that. If the pinned image cannot
  read the file as uid 1000, fall back to `TUNNEL_TOKEN` from `edge/.env` (still not in the command) and say so in the
  doc.
- **No `network_mode: host`** (OpenHomeLab's default): in host mode cloudflared can reach every `127.0.0.1` port on the
  server, including databases.
- **Healthcheck for cloudflared:** OpenHomeLab's `cloudflared tunnel info` needs an origin certificate that a token
  tunnel does not have, so it cannot work. The image has no shell. Check the pinned version for a readiness endpoint
  (`/ready` on the `--metrics` address, in the cloudflared source) or a `tunnel ready` subcommand
  (`docker run --rm <image> tunnel --help`); add a healthcheck only if one exists, else rely on the dashboard status and
  `scripts/edge.sh status`. Do not publish port 2000.
- `NTFY_PUBLISHER_SUBNET`: a fixed private /24 chosen by the agent, unused on this server
  (`docker network inspect $(docker network ls -q) --format '{{range .IPAM.Config}}{{.Subnet}} {{end}}'`), written to
  `edge/.env.example` as a commented example and to `edge/.env` by the init script.
- **Behind-proxy check.** With `NTFY_BEHIND_PROXY=true`, internal publishers send no `CF-Connecting-IP`. Verify in the
  test (section 3.4) that ntfy then uses the container's address (the exemption works, no 429 after 70 quick
  messages). Cloudflare overwrites `CF-Connecting-IP`, so a visitor on the internet cannot fake an exempt address.
- Rate limits otherwise stay at ntfy's defaults (burst 60, one request per 5 s after that, 100M attachments and 500M a
  day per visitor, 30 subscriptions). ntfy v2.39 also bans repeat offenders by default (`--ban-weights`); leave it on.
- Compose interpolates `$` in `.env` unless the value is in single quotes. bcrypt hashes contain `$`: the init script
  writes the three `NTFY_AUTH_*` lines single-quoted.

### 3.2 Users, topics and tokens

Topic names: `<prefix>-<app>[-<kind>]`, for example `<prefix>-ring`, `<prefix>-hearth-status`. A random `<prefix>`
keeps them unguessable even if an access rule is ever wrong. One publisher user per app, so a leaked token can only
write to that app's topics (ntfy tokens carry the whole account of their user).

| User | Role | Access (`NTFY_AUTH_ACCESS`) | Credential | Used by |
|---|---|---|---|---|
| `phone` | user | `phone:<prefix>-*:read-only` | password the owner picks | the ntfy iPhone app |
| `pub-ring` | user | `pub-ring:<prefix>-ring*:write-only` | token `tk_...` (label `ring`) | OpenRingDetector worker and api |
| `pub-hearth` | user | `pub-hearth:<prefix>-hearth*:write-only` | token (label `hearth`) | hearth-gateway |
| one more row per later app | user | `pub-<app>:<prefix>-<app>*:write-only` | token | that app |

No admin user is declared (admins read and write everything). The anonymous user gets nothing (`deny-all`).

`scripts/edge_secrets_init.sh` (shellcheck-clean, `set -euo pipefail`):

1. Refuses to run if `edge/.env` already holds `NTFY_AUTH_USERS` unless `--rotate` is given.
2. Asks for `<domain>` and writes `NTFY_BASE_URL=https://ntfy.<domain>`; picks `<prefix>` (`openssl rand -hex 4`) and
   `NTFY_PUBLISHER_SUBNET`.
3. Asks for the phone password twice with `read -s` (the owner runs this script himself, `! scripts/edge_secrets_init.sh`),
   hashes it with `docker run --rm -i binwiederhier/ntfy:v2.39.0 user hash` (the documented hash command).
4. For each publisher: a random password nobody keeps (hashed the same way) and a token from `ntfy token generate`.
5. Writes the three `NTFY_AUTH_*` lines, single-quoted, to `edge/.env` with mode 0600.
6. With `--app-env ring=/mnt/nvm/repos/ring_detector/.claude/worktrees/v3/.env` (or the live checkout's `.env`), sets
   `NTFY_TOKEN=` and `NTFY_PUBLISH_URL=http://homelab-ntfy/<prefix>-ring` in that file in place, keeping a dated copy of
   the old line values in `<file>.pre-edge` (mode 0600) for rollback. Same for `hearth=<path>` with `HEARTH_NTFY_TOKEN`
   and `HEARTH_NTFY_URL`.
7. Prints only names: "wrote NTFY_TOKEN to <path>", the topic names to subscribe to, and never a token, hash or
   password. Agents never read the files it writes.

### 3.3 Cloudflare settings that matter for ntfy (owner, in section 8)

- The route `ntfy.<domain>` → `http://homelab-ntfy:80`. No "Protect with Access" on it, and no Access application may
  cover `ntfy.<domain>` (a wildcard `*.<domain>` Access app would break the phone and the publishers).
- A **Cache Rule** "bypass cache" for hostname `ntfy.<domain>`: Cloudflare caches `.jpg` by default, and ntfy's
  attachment links end in `.jpg`, so pictures would otherwise sit on Cloudflare's edge.
- Leave **Bot Fight Mode** off for the zone: it challenges non-browser clients such as the ntfy app.
- WebSockets: supported on all plans (ntfy's JSON/WebSocket streams); ntfy's 45 s keepalive keeps idle streams open.

### 3.4 Checks (agent, before and after the owner's steps)

Before the tunnel exists (ntfy alone, `scripts/edge.sh up ntfy`):

```bash
docker compose -f edge/compose.yaml exec ntfy ntfy user list            # phone, pub-ring, pub-hearth with the access above
docker compose -f edge/compose.yaml exec ntfy ntfy access                # ACL table; no '*' (everyone) line except deny
# From a throwaway container on homelab_ntfy (curlimages/curl pinned), token read from edge/.env by the shell, not echoed:
#   anonymous publish to <prefix>-ring          -> 403
#   pub-ring publish to <prefix>-ring           -> 200
#   pub-ring publish to <prefix>-hearth-status  -> 403
#   pub-ring read of <prefix>-ring/json?poll=1  -> 403
#   70 quick publishes by pub-ring              -> no 429 (exempt subnet)
```

`scripts/edge.sh test` runs exactly these and prints pass/fail per line, no secrets.

Unit test `test_edge_compose.py` asserts: images pinned by digest, no `:latest`; no `ports` on either service; no
`network_mode`; ntfy has `NTFY_AUTH_DEFAULT_ACCESS=deny-all`, `NTFY_UPSTREAM_BASE_URL=https://ntfy.sh`,
`NTFY_BEHIND_PROXY=true`, `NTFY_CACHE_DURATION` >= `NTFY_ATTACHMENT_EXPIRY_DURATION`; cloudflared uses `--token-file`
and no `--token`; network names `homelab_ntfy` and `homelab_edge`; `edge/tunnel_token` and `edge/.env` are ignored by
git. Watch it fail once (for example with `deny-all` removed) before trusting it.

After the owner's steps O1–O6 (section 8): the checks in section 8, "Verify".

## 4. OpenRingDetector: move to the shared ntfy (agent: **ringdetector**)

Work in the v3 worktree `/mnt/nvm/repos/ring_detector/.claude/worktrees/v3` (branch `feat/v3-monitor`), or wherever v3
lives when this is picked up.

### 4.1 Compose overlay `docker-compose.ntfy-shared.yml`

```yaml
# Publishes alerts to a shared ntfy on another compose project (for example Hearth's edge stack) instead of the
# bundled one. Set NTFY_PUBLISH_URL=http://homelab-ntfy/<topic> and NTFY_TOKEN in .env.
#   COMPOSE_FILE=docker-compose.yml:docker-compose.ntfy-shared.yml
services:
  ntfy:
    profiles: [bundled-ntfy]          # not started; checked with `docker compose config --services`
  worker:
    networks: [default, shared_ntfy]
  api:
    networks: [default, shared_ntfy]  # the Settings page "Send a test alert"

networks:
  shared_ntfy:
    external: true
    name: ${SHARED_NTFY_NETWORK:-homelab_ntfy}
```

If `docker-compose.openwebui.yml` is also used, the `networks` lists must merge: check the merged result with
`docker compose config` and, if Compose replaces instead of merging the list, give both overlays the map form
(`networks: { default: {}, shared_ntfy: {} }`). Checked here: an overlay that sets `profiles` on `ntfy` removes it from
`docker compose config --services` (Compose v5.8.1). An already-created `ntfy` container is not removed by `up`; the
cutover removes it by hand (section 4.4).

### 4.2 App changes

| File | Change |
|---|---|
| `ring_detector/config.py` | add `ntfy_base_url: str = ""` (the address the phone uses; `.env` already passes `NTFY_BASE_URL` to the app containers through `env_file`) and `allowed_hosts: list[str] = []` (section 7) |
| `ring_detector/services/notify.py` | in `_ntfy`, add the `Click` header and the "Open" view action only when `m.link` starts with `https://`. The `Pay` action (`action_url`, an outside https link) is unchanged. Email keeps the link as text (it is readable on the LAN). |
| `ring_detector/services/status.py` `_notifications` | after the topic check: when the ntfy channel is on, take the phone's address = `ntfy_base_url`, or the scheme and host of `ntfy_url` when that is not an internal name (`homelab-ntfy`, `ntfy`, a host with no dot). If it is empty, `localhost`/`127.0.0.1`, or plain `http://`: status `todo`, "Away from home your iPhone shows only 'New message': the ntfy address is not https", fix "Set NTFY_BASE_URL to the https address of your ntfy server (docs/remote_push.md)". `https://ntfy.sh/...` publish URLs pass. |
| `ring_detector/api/auth.py` `allowed_hosts` | add `settings.allowed_hosts` (section 7) |
| `.env.example` | `NTFY_BASE_URL` comment: "must be https and reachable from your phone's mobile network, or away from home it shows only 'New message'"; a commented block for the shared server (`NTFY_PUBLISH_URL=http://homelab-ntfy/<topic>`, `NTFY_TOKEN=`, `SHARED_NTFY_NETWORK=homelab_ntfy`, the overlay in `COMPOSE_FILE`); `ALLOWED_HOSTS=` |
| bundled `ntfy` service in `docker-compose.yml` | add `NTFY_CACHE_DURATION: 72h` (today the 72 h attachment expiry is silently cut to 12 h) |
| `README.md` | the ntfy section: three ways (bundled on the LAN, a shared server with a token, ntfy.sh); the note that iPhones away from home need an https `NTFY_BASE_URL` |
| `docs/remote_push.md` (new, public) | how to reach the phone away from home with a Cloudflare Tunnel or Tailscale Funnel in front of ntfy, with placeholders only; links to ntfy and Cloudflare docs. Keep it generic: it is for every user of the app. |
| `docs/security.md` | "The ntfy topic is a secret" gains: with a token-protected server (`deny-all`) the topic is no longer the only lock; the "Open" link is only sent for https `PUBLIC_URL`; the Host rule section names `ALLOWED_HOSTS` |

Tests (watch each fail before the change):

- `tests/unit/`: `notify._ntfy` with `link="http://localhost:9554/events/x"` sends no `Click` and no "Open" action;
  with `https://ring.example/events/x` sends both; the `Pay` action is sent either way (mock `httpx.put`).
- `tests/unit/test_setup.py` (or the status tests): `_notifications` returns `todo` for base urls `""`,
  `http://localhost:9552`, `http://<an-ip>:9552`; `ok` for `https://ntfy.example`; `ok` for publish URL
  `https://ntfy.sh/<topic>` with no base url.
- `allowed_hosts` includes the extra names; a request with another `Host` still gets 400.

Gates: `ruff check`, `ruff format --check`, the repo's type check and `pytest -v` on the touched tests (lane rules:
light checks only), pre-commit on touched files. The full suite runs in the coordinator's test wave.

### 4.3 What the owner's `.env` gets (written by `edge_secrets_init.sh --app-env`, or by the owner)

```text
COMPOSE_FILE=docker-compose.yml:docker-compose.ntfy-shared.yml[:docker-compose.openwebui.yml][:docker-compose.gpu.yml]
NTFY_PUBLISH_URL=http://homelab-ntfy/<prefix>-ring
NTFY_TOKEN=<pub-ring token>
NTFY_BASE_URL=https://ntfy.<domain>
```

`NTFY_TOPIC` may stay set; `NTFY_PUBLISH_URL` wins in `docker-compose.yml`.

### 4.4 Cutover with no lost alerts

ntfy keeps no phone subscriptions on the server: the iPhone app holds them, per server address. The phone is moved
first, the app second, the old server last.

1. Shared stack up and tunnel healthy (sections 3 and 8, O1–O6), phone subscribed to `<prefix>-ring` on
   `https://ntfy.<domain>` (O7), and a test push from `scripts/edge.sh test --to-phone` received on mobile data.
2. Write the ring `.env` lines (4.3). `docker compose config --services` must not list `ntfy`.
3. `docker compose up -d worker api` (recreates them on `homelab_ntfy`), then `docker compose stop ntfy`.
   Do not remove the `ringdetector_ntfy_data` volume.
4. Setup page → "Send a test alert": the phone (Wi-Fi off) shows title, text and picture. The Setup checklist shows
   "Alerts to your phone" ok, with no https warning.
5. Wait for one real camera alert on the phone.
6. The owner deletes the old LAN subscription in the ntfy app.
7. After 7 days without a rollback: `docker compose rm -f ntfy` (container only). The volume is removed only when the
   owner says so (Docker volumes need the owner, standard 17).

## 5. Rollback

| Piece | Rollback |
|---|---|
| OpenRingDetector | Restore the old `NTFY_*` lines from `.env.pre-edge` (owner), drop the overlay from `COMPOSE_FILE`, `docker compose up -d ntfy worker api`. The old volume is still there; the phone's old LAN subscription works again on Wi-Fi. |
| Shared stack | `scripts/edge.sh down` (keeps the `ntfy_data` volume). Apps then get "ntfy cannot be reached" in their alert log, nothing else breaks. |
| Cloudflare | Dashboard: delete the `ntfy.<domain>` route (and its DNS record under DNS → Records if it stays), or delete the tunnel. No router or firewall change was made, so there is nothing else to undo. |
| A leaked token | Run `scripts/edge_secrets_init.sh --rotate` for that app only, `scripts/edge.sh up` (declared users and tokens are re-applied on restart; tokens removed from config are deleted). The tunnel token: dashboard → tunnel → refresh token, write the new one to `edge/tunnel_token`, `scripts/edge.sh up cloudflared`. |

## 6. Hearth and other apps (agent: **runopenwebui**)

- Update `docs/design/hearth_search_memory_alerts_plan.md` section 3: hearth-gateway joins `homelab_ntfy`
  (in `compose/hearth-studio.yaml` or wherever the gateway service is defined, as an external network); `HEARTH_NTFY_URL`
  defaults to empty (off) and is set to `http://homelab-ntfy/<prefix>-hearth-status`; new `HEARTH_NTFY_TOKEN` sent as
  `Authorization: Bearer`. The ring ntfy no longer joins `oi_net`.
- Recipe for any later app, written into `run_openwebui/docs/REMOTE_ACCESS.md`: add a `pub-<app>` user, its access row
  and token (`edge_secrets_init.sh --add-app <app> --app-env <app>=<path>`), join the app's sending container to the
  external network `homelab_ntfy`, publish to `http://homelab-ntfy/<prefix>-<app>` with the bearer token, subscribe on
  the phone. The phone user's `<prefix>-*` read access already covers new topics.

## 7. Optional: app pages through the same tunnel, behind Cloudflare Access

Do this after alerts work, one app at a time. Candidates: OpenRingDetector's web app (so the "Open" link works away from
home), Hearth's Open WebUI.

For OpenRingDetector (agent **ringdetector** for the files, owner for the dashboard):

1. Overlay `docker-compose.tunnel.yml`: `web` joins the external network `homelab_edge` with alias `ring-detector-web`.
   Only `web` (nginx) joins: it already proxies `/api` to `api` on the app's own network, and it already passes
   `X-Forwarded-Proto` so the session cookie is marked secure.
2. Dashboard (owner): an Access application for `ring.<domain>` (section 8, A1–A5), then a tunnel route
   `ring.<domain>` → `http://ring-detector-web:8080` with **Protect with Access** on (cloudflared then checks the
   Access token itself before passing a request on).
3. `.env`: `PUBLIC_URL=https://ring.<domain>`, `API_TOKEN` set (it stays required: Access is the outer door, the app's
   own sign-in the inner one), `ALLOWED_HOSTS=<server-ip>` so the LAN address keeps working at home.
4. The Host rule: `allowed_hosts` is `localhost`, `127.0.0.1`, `api`, `ring-detector-api`, the host of `PUBLIC_URL`
   and now `ALLOWED_HOSTS`. Without step 3's `ALLOWED_HOSTS`, opening the app at `http://<server-ip>:9554` gets 400
   once `PUBLIC_URL` names the https host. The cross-site check (`same_origin`) needs no change: over the tunnel the
   browser sends `Sec-Fetch-Site`; on the LAN the `Origin` host equals the request host.
5. With `PUBLIC_URL` https, alerts carry the "Open" link again (D7). On the phone: tap → Access one-time PIN (once per
   session duration) → the app's sign-in (cookie lasts 90 days).
6. Clips: watching an occasional clip is fine; Cloudflare's service terms limit serving large amounts of video through
   its network on the free plan (read the "Application Services" service-specific terms before relying on it).

For Hearth: same pattern (`hearth-webui` joins `homelab_edge`, route `chat.<domain>` → `http://hearth-webui:8080`,
Access in front, `HEARTH_PUBLIC_URL=https://chat.<domain>`), done by **runopenwebui** under its own plan; the family
members' emails go in the Access policy. Hearth's app links (`HEARTH_PHOTOS_WEB_URL`, `HEARTH_TRANSCRIPTS_WEB_URL`, the
camera links) can then point at https names.

Access limits on the free Zero Trust plan: 50 users, $0, logs kept 24 h. Every exposed page counts its users against
the 50.

## 8. The owner's steps (Cloudflare dashboard and iPhone)

Agents cannot do these: they need the owner's Cloudflare login, the phone, and secrets. Do them in this order. The
menu names below are from Cloudflare's docs in December 2026; if a name differs, the docs links in section 11 have the
current ones.

**Before you start: is the domain on Cloudflare?** Log in at `dash.cloudflare.com`. If the domain you want to use is
listed on the home page with status **Active**, go on. If it is not:

- Best: **Add a domain** in Cloudflare (free plan), let it import the existing DNS records, check them, then change the
  domain's nameservers at your registrar to the two Cloudflare shows. The registrar does not change. Cloudflare marks the
  domain **Active** when the change has spread (minutes to a day). Mail and other records keep working if the import
  was complete: compare against the old DNS before switching.
- If you do not want to move that domain's DNS: use another domain you own (or buy a cheap one) only for the home,
  and put that one on Cloudflare. A "partial" (CNAME) setup that leaves DNS elsewhere needs the Business plan.
- Without any domain: Tailscale Funnel instead (section 2, last paragraph); this plan would need a rewrite for it.

**O1. Pick the name.** Use `ntfy.<domain>` (one level below the domain: deeper names such as `ntfy.home.<domain>` need
a paid certificate).

**O2. Look for the old tunnel.** Cloudflare dashboard → **Networking** → **Tunnels** (older menus: Zero Trust →
Networks → Tunnels). If a tunnel from the 2023 ntfy setup is listed: you will see its name and a status (**Inactive** or
**Down** means no connector runs anywhere; **Healthy** means one still runs on some machine: find and stop it before
going on, or tell the agent). You may reuse it (rename it to "home") or delete it and make a new one. Reusing it keeps
its old `ntfy.<domain>` route, which you will edit in O5.

**O3. Create the tunnel** (skip if reusing). **Create a tunnel** → type **Cloudflared** → name `home` → **Create
Tunnel**. You see "Install and run a connector" with a choice of system and a command containing a long token after
`--token`. Do not run that command.

**O4. Save the token on the server.** Copy only the token (the long string after `--token`). On the server, in a
terminal:

```bash
cd /mnt/nvm/repos/run_openwebui
umask 077; read -rs -p 'tunnel token: ' t; printf '%s' "$t" > edge/tunnel_token; unset t; echo
git check-ignore edge/tunnel_token     # must print the path; if it prints nothing, stop and tell the agent
scripts/edge_secrets_init.sh           # asks for your domain and a password for the phone; prints only names
scripts/edge.sh up
scripts/edge.sh status                 # ntfy healthy, cloudflared running
```

Back in the dashboard, the connector list on the tunnel page shows a connector within a minute; press **Continue**.
(If you are reusing an old tunnel, its page has the same install command with its token; use that.)

**O5. Add the route.** On the tunnel → **Routes** tab (older menus: **Public Hostname**) → **Add route** →
**Published application**:

- Subdomain `ntfy`, Domain `<domain>`, Path empty
- Service URL `http://homelab-ntfy:80` (older menus: Type `HTTP`, URL `homelab-ntfy:80`)
- Leave **Protect with Access** off. Save.

You are taken back to the tunnel list and the tunnel shows **Healthy**. Cloudflare creates the DNS record for
`ntfy.<domain>` by itself.

**O6. Two zone settings** (the domain's own menu in the dashboard, not Zero Trust):

- **Caching** → **Cache Rules** → **Create rule**: name "ntfy no cache", when "Hostname equals `ntfy.<domain>`", then
  **Bypass cache**. Deploy.
- **Security** → **Bots**: **Bot Fight Mode** off (if it was on).

Quick look from your phone's browser on mobile data: `https://ntfy.<domain>/v1/health` shows `{"healthy":true}`.
`https://ntfy.<domain>/` shows a 404 or empty page (the web app is off, which is intended).

**O7. iPhone.**

1. App Store: install or update **ntfy** (version 1.7.0 or newer shows pictures).
2. ntfy app → **Settings** → **Default server**: `https://ntfy.<domain>` (exactly the same text as `NTFY_BASE_URL`, no
   slash at the end).
3. **Settings** → **Users** → add user: server `https://ntfy.<domain>`, user `phone`, the password from O4.
4. **+** → topic `<prefix>-ring` (the init script printed the names) → it appears in the list. Add `<prefix>-hearth-status`
   too.
5. Allow notifications when iOS asks.
6. On the server: `scripts/edge.sh test --to-phone` (sends one message with a picture to `<prefix>-ring` as
   `pub-ring`). With **Wi-Fi off**, the phone shows the title and text, and the picture when you open it.

**O8. OpenRingDetector.** When the agent says the app side is ready: check the `.env` lines in section 4.3 (the init
script can write them, `--app-env`), then follow section 4.4.

**Optional A1–A5: an app page behind Access** (section 7). Zero Trust → **Access controls** → **Applications** →
**Create new application** → **Self-hosted and private** → **Add public hostname**: subdomain `ring`, domain
`<domain>`. A2: **Access policies** → create a policy "owner", action **Allow**, include **Emails** `<owner-email>`
(add family emails for Hearth). A3: login methods: **One-time PIN** (Cloudflare emails a code; on by default on new
accounts, otherwise **Settings** → **Authentication** → add One-time PIN), and Google if you set it up. A4: **Session
duration** 7 days (fewer PIN prompts on the phone) or 24 hours. A5: **Create**, then copy the application's **AUD tag**
and add the tunnel route `ring.<domain>` → `http://ring-detector-web:8080` with **Protect with Access** on and that AUD
tag. Open `https://ring.<domain>` on the phone: an Access page asks for your email, the code arrives, then the app's own
sign-in.

### Verify (agent with the owner, each on mobile data with Wi-Fi off)

| Check | Expected |
|---|---|
| Dashboard → Tunnels | `home` **Healthy** |
| `curl -sS https://ntfy.<domain>/v1/health` from outside the house (phone browser) | `{"healthy":true}` |
| anonymous `curl -d x https://ntfy.<domain>/<prefix>-ring` (agent, from the server; goes out through Cloudflare) | 403 |
| anonymous `https://ntfy.<domain>/<prefix>-ring/json?poll=1` | 403 |
| the picture link of a test message, opened without login | note the result: if it opens (ntfy's `/file/` links are not checked against topic access), it is an unguessable link that expires in 72 h. Record it in `REMOTE_ACCESS.md`. |
| response headers of that picture link | `cf-cache-status: BYPASS` or `DYNAMIC`, never `HIT` |
| `scripts/edge.sh logs ntfy` after a phone fetch | the visitor address is the phone's public address, not cloudflared's container address |
| OpenRingDetector "Send a test alert" | phone shows title, text, picture; no "Open" until `PUBLIC_URL` is https |
| a real camera alert | same |
| Hearth status alert (after section 6) | phone shows it under `<prefix>-hearth-status` |
| `ringd status` / Setup page | "Alerts to your phone" ok |

## 9. OpenHomeLab follow-up (agent: an **OpenHomeLab** session, after section 8 works)

`/mnt/nvm/repos/OpenHomeLab` is the public template; bring it in line so nobody copies the old shape:

- `services/infra/cloudflared/docker-compose.yml`: pinned image, `--token-file` from a compose secret (or `TUNNEL_TOKEN`
  in the environment) instead of `--token` in `command`, bridge network by default with host mode as the commented
  alternative, drop the `tunnel info` healthcheck that cannot work with a token tunnel; `.env.example` placeholder only.
- `services/utilities/ntfy/docker-compose.yml`: pinned image, `NTFY_BASE_URL`, `NTFY_UPSTREAM_BASE_URL=https://ntfy.sh`,
  `NTFY_BEHIND_PROXY`, `NTFY_AUTH_DEFAULT_ACCESS=deny-all`, `NTFY_CACHE_DURATION` >= attachment expiry, declared users;
  remove the commented tunnel sidecar (the shared cloudflared does it).
- `docs/caddy-reverse-proxy.md`: the line "Remove the `NTFY_UPSTREAM_BASE_URL` setting" is wrong for the native iOS app
  (it is only true for the PWA): keep upstream for the app.
- `docs/networking-guide.md`: say that ntfy must not be behind Access, add the Cache Rule and Bot Fight Mode notes,
  replace the `run_ntfy` migration text with a pointer to the shared-stack pattern; `docs/port-map.md` unchanged (no
  host port).
- Note in `services/utilities/ntfy` and `services/infra/cloudflared` READMEs or headers that on this owner's server the
  live deployment is `run_openwebui/edge` (no hostnames, no IPs).

`/mnt/nvm/repos/run_ntfy` is superseded; the owner decides whether to archive it (its `ntfy-lib/user.db` is from 2023
and is not migrated: the new users are declared).

## 10. Order, owners and standards

| Step | Who | Depends on |
|---|---|---|
| 1. Domain on Cloudflare (section 8, "Before you start") | owner | — |
| 2. `run_openwebui/edge/` files, scripts, tests, doc (section 3) | **runopenwebui** agent | — |
| 3. OpenRingDetector overlay and app changes (section 4.1–4.2) | **ringdetector** agent | — (parallel with 2) |
| 4. O1–O7 | owner, agent standing by for `scripts/edge.sh` checks | 1, 2 |
| 5. Cutover (4.4) and Verify | owner + ringdetector agent | 3, 4 |
| 6. Hearth alerts on the shared ntfy (section 6) | **runopenwebui** agent | 4 |
| 7. Optional pages behind Access (section 7) | owner + the app's agent | 5 |
| 8. OpenHomeLab templates and docs (section 9) | **OpenHomeLab** session | 5 |

Standards that apply (from `~/.claude/rules`), and how each is checked:

- Docker (`rules/docker.md`): images pinned by tag and digest, no `latest`, non-root (`user:` on cloudflared; ntfy runs
  its own `serve`), `no-new-privileges`, `cap_drop` where the image allows it, log rotation. Checked by
  `test_edge_compose.py` and review.
- Shell (`rules/shell.md`): `set -euo pipefail`, shellcheck in pre-commit for `scripts/edge*.sh`.
- Python (`rules/python.md`) and API (`rules/api.md`) for the OpenRingDetector changes: ruff, type check, tests that
  failed first; the existing 20 s timeout on ntfy calls stays.
- Secrets (global rules): agents never read `.env`, `tunnel_token` or `*.pre-edge`; scripts print names, never values;
  every committed file uses placeholders only. Each repo's gitleaks / pre-commit runs on touched files; reviewers grep
  the diff for the real domain, LAN address and topic.
- Docs (official sources, section 11) cited in `run_openwebui/docs/REMOTE_ACCESS.md` and `ring_detector/docs/remote_push.md`.

## 11. Open questions for the owner

- Q1. Which domain? It must be (or become) Active on Cloudflare. Is its DNS already there?
- Q2. Is Cloudflare seeing alert text and pictures acceptable (TLS ends at its edge)? If not: Tailscale Funnel.
- Q3. Reuse the 2023 tunnel (O2) or start fresh?
- Q4. Keep ntfy's web app off (`NTFY_WEB_ROOT=disable`)? Turn it on only if you want the ntfy PWA or browser
  notifications on a computer.
- Q5. Expose app pages too (section 7), and which: OpenRingDetector, Hearth? Who goes in the Access email list, and
  which login (one-time PIN, Google)?
- Q6. When may the old `ringdetector_ntfy_data` volume and the `run_ntfy` folder be removed?

## Sources

ntfy (read 2026-12-22; flags also checked with `ntfy serve --help` in `binwiederhier/ntfy:v2.39.0`):

- Configuration: base-url, `upstream-base-url` and what the poll request carries, `behind-proxy`,
  `proxy-forwarded-header`, `proxy-trusted-hosts`, `auth-file`, `auth-default-access`, declarative `auth-users` /
  `auth-access` / `auth-tokens` (format, `$$` escaping, removal on restart), access patterns with `*`, tokens
  (`ntfy token add/generate`, 60 per user, a token carries the whole account), attachments (defaults 15M / 5G / 3h,
  expiry capped at `cache-duration`), rate limits and exempt hosts, `keepalive-interval` 45 s, `web-root`,
  `enable-signup`, `enable-login`: <https://docs.ntfy.sh/config/> (sections "iOS instant notifications", "Behind a
  proxy", "Access control", "Attachments", "Rate limiting")
- Publishing, attachments, auth header: <https://docs.ntfy.sh/publish/>
- Known issues (iOS "New message" when the phone cannot reach the server; base-url must equal the app's server):
  <https://docs.ntfy.sh/known-issues/>
- iPhone app: <https://docs.ntfy.sh/subscribe/phone/>; pictures on iOS since 1.7.0:
  <https://github.com/binwiederhier/ntfy/issues/1226>

Cloudflare (read 2026-12-22):

- Create a remotely-managed tunnel, published application routes, Healthy status, website must be on Cloudflare,
  one-level subdomains: <https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/get-started/create-remote-tunnel/>
- Run parameters (`--token`/`TUNNEL_TOKEN`, `--token-file` >= 2025.4.0, `--no-autoupdate`, `--metrics`):
  <https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/configure-tunnels/run-parameters/>
- Metrics server address in containers: <https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/monitor-tunnels/metrics/>
- Origin parameters ("Protect with Access" / `access` with `audTag`):
  <https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/configure-tunnels/cloudflared-parameters/origin-parameters/>
- Access self-hosted application steps: <https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/self-hosted-public-app/>
- Access policy actions (Allow, Bypass not logged, Service Auth): <https://developers.cloudflare.com/cloudflare-one/access-controls/policies/>
- WebSockets on all plans: <https://developers.cloudflare.com/network/websockets/>
- Default cache behaviour (`.jpg` cached by default): <https://developers.cloudflare.com/cache/concepts/default-cache-behavior/>
- Partial (CNAME) setup only on Business and Enterprise: <https://developers.cloudflare.com/dns/zone-setups/partial-setup/>
- Zero Trust free plan ($0, 50 users, Access included, 24 h logs): <https://www.cloudflare.com/plans/sase-zero-trust/>
- Service-specific terms (video through the network): <https://www.cloudflare.com/service-specific-terms-application-services/>
  (not re-read for this plan; read before serving clips through the tunnel)

Local files read: `.claude/work/research_plates_push.md` (question 2); OpenHomeLab `README.md`, `CLAUDE.md`,
`docs/networking-guide.md`, `docs/caddy-reverse-proxy.md`, `docs/port-map.md`, `services/infra/cloudflared/*`,
`services/utilities/ntfy/*` (compose and `.env.example`); `run_openwebui` `CLAUDE.md`, `docs/HEARTH.md`,
`docs/HEARTH_BUILD.md`, `compose/hearth.yaml`, `docker-compose.yaml`, `docs/design/hearth_search_memory_alerts_plan.md`;
`run_ntfy` `docker-compose.yml`, `README.md`, the key names in `ntfy-settings/server.yml`; OpenRingDetector v3
`docker-compose.yml`, `docker-compose.openwebui.yml`, `.env.example`, `ring_detector/services/notify.py`,
`ring_detector/services/status.py`, `ring_detector/api/auth.py`, `ring_detector/api/app.py`, `frontend/nginx.conf`,
`docs/security.md`.

Not verified: ntfy's behaviour when `behind-proxy` is on and the header is missing (section 3.1 test), whether ntfy's
`/file/` links check topic access (section 8 Verify), a readiness endpoint in the pinned cloudflared (section 3.1), and
Cloudflare's menu names drifting after December 2026.

## Owner decisions (2026-12-23)

1. A domain the owner already has; its name stays in git-ignored settings only.
2. Cloudflare ends HTTPS at its edge and could read alert text and pictures; accepted. No Tailscale Funnel.
3. A new tunnel in a new cloudflared container; the 2023 tunnel is not reused.
4. Only ntfy is exposed. ntfy denies all by default, one write token per app, a read-only phone user, its web app off.
5. No app pages are exposed for now; no Cloudflare Access yet.
6. Cut over to the shared setup, then remove the old ring ntfy data and the 2023 run_ntfy folder.
