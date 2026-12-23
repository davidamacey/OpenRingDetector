# Push alerts away from home

Goal: an iPhone gets the alert and its picture anywhere, without a VPN.

## How a self-hosted ntfy reaches iOS

With `upstream-base-url: https://ntfy.sh`, as described in the [ntfy docs](https://docs.ntfy.sh/config/#ios-instant-notifications):

1. Your server sends ntfy.sh a poll request. It holds only the message ID and a SHA-256 hash of the topic URL.
2. ntfy.sh wakes the phone through Firebase and Apple with a generic "New message".
3. The iOS app fetches the real title, text and picture from your server's `base-url`.

So if the phone cannot reach your server, it wakes but shows only "New message" ([known issues](https://docs.ntfy.sh/known-issues/)). `base-url` must match the default server set in the app. A `localhost` address never works on a phone. The iOS app shows picture attachments since version 1.7.0 ([issue 1226](https://github.com/binwiederhier/ntfy/issues/1226)).

The "Open" link in an alert points at the dashboard, so it works away from home only if the dashboard is reachable too. The dashboard needs its own login in front before that.

## Options compared

Prices and limits as published when read on 2026-12-22. Check them before you rely on them.

| Option | Privacy | Cost | Effort |
|---|---|---|---|
| Publish straight to ntfy.sh | ntfy.sh can read the text (kept 12 h) and pictures (kept 3 h). A topic name is a password unless reserved | Free with daily limits (250 messages); paid plans from 5 USD a month | Lowest |
| Cloudflare Tunnel to your ntfy | Cloudflare ends TLS and can see the traffic. ntfy.sh sees only IDs. Messages stay on your server. No router port is opened | Free tunnel; needs a domain with DNS on Cloudflare | Low |
| Reverse proxy with Let's Encrypt | No third party in the path. Your DNS record names your home address | Domain only | Ports 80 and 443 forwarded |
| Tailscale Funnel | Tailscale relays TLS that ends on your machine. The phone needs no Tailscale | Free on all plans; beta, bandwidth limits not stated, a `ts.net` name | Low, no domain |
| Pushover | Optional end-to-end encryption; messages deleted from its servers on delivery | 4.99 USD once per platform after a trial; 10,000 messages a month | A new channel in the app |
| Telegram bot, Home Assistant app, email | Telegram stores bot chats. Home Assistant needs its own remote access. Email is not instant | Free or varies | Not chosen |

The Cloudflare price and domain requirement were not confirmed on the page read.

## Chosen direction

One Cloudflare Tunnel and one self-hosted ntfy, shared by the apps on the home server, with ntfy access control. It keeps messages on your own server, opens no router port and does not reveal the home address. Tailscale Funnel is the same idea without a domain. This is a direction, not yet set up or tested.

Settings it needs on the ntfy side:

| Setting | Value |
|---|---|
| `NTFY_BASE_URL` | the public https address, the same as in the phone app |
| `NTFY_BEHIND_PROXY` | `true` |
| `NTFY_UPSTREAM_BASE_URL` | `https://ntfy.sh`, kept for the native iOS app |
| `NTFY_AUTH_FILE` | a file on the ntfy data volume |
| `NTFY_AUTH_DEFAULT_ACCESS` | `deny-all` |

Then make a read-only user for the phone and a write token for the app (`NTFY_TOKEN`). Keep the tunnel token out of git. Test once on Wi-Fi and once on mobile data.

## Sources

- [ntfy configuration](https://docs.ntfy.sh/config/), [publishing and limits](https://docs.ntfy.sh/publish/), [plans](https://ntfy.sh/#pricing)
- [Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/)
- [Tailscale Funnel](https://tailscale.com/kb/1223/funnel)
- [Pushover pricing](https://pushover.net/pricing), [Pushover API](https://pushover.net/api)
