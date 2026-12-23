---
description: Who can do what, and how to expose OpenRingDetector safely.
---

# Security model

OpenRingDetector is meant for one household on a trusted home network. This page says who can
do what, and which settings change that.

## Who can do what

There are two roles. An **owner** can do everything. A **viewer** can only look: every change they
ask for gets 403, and they cannot read the list of people (it holds their ntfy topics).

| Caller | Without `API_TOKEN` | With `API_TOKEN` |
|---|---|---|
| Anyone who reaches the web app or the API port | Everything: watch clips, change alerts and known people, sign a Ring account in while none is working | Only `/api/health` and the sign-in page |
| A browser signed in with `API_TOKEN` (session cookie) | not needed | Owner |
| A program sending `Authorization: Bearer <API_TOKEN>` | not needed | Owner |
| A program sending `Authorization: Bearer <READ_TOKEN>` (Open WebUI) | Viewer | Viewer |
| A person's own token | not needed (a viewer's token sent by a program still only reads) | Their role, in the browser or as `Authorization: Bearer` |

- `API_TOKEN` is the first owner and always works: it is how you add people, and how you get back
  in. `READ_TOKEN` only ever reads. Give it to Open WebUI.
- The session cookie holds a digest, not a token, and is `HttpOnly` and `SameSite=Lax`.
- Without `API_TOKEN`, the Ring sign-in only works while no sign-in is working, so a visitor
  cannot swap the account. Signing in again then needs `API_TOKEN`.
- The Setup checklist shows a missing `API_TOKEN` as an error when `PUBLIC_URL` is not
  `localhost`, because the app is then reachable from the network. Set it whenever `BIND_ADDR` is
  `0.0.0.0`. People and roles protect nothing without it.

## People and their tokens

Owners add people under **People** on the Setup page.

- Adding someone makes a token of 256 random bits. It is shown once. Only a salted
  [scrypt](https://docs.python.org/3/library/hashlib.html#hashlib.scrypt) hash of it is stored.
- **New token** ends the old token and that person's sessions. **Remove** ends them too.
- A person's browser session is signed with `API_TOKEN`, so the database alone cannot make one, and
  changing `API_TOKEN` signs everyone out.
- A change of role holds from the person's next request.

## Alert buttons

"Mark paid" and "Snooze 1 h" post to `/api/actions`, the one route that changes something without
a sign-in. What it accepts is a token in the request body:

- signed (HMAC-SHA256) with a key made from `API_TOKEN`, so changing `API_TOKEN` voids every
  button that is out;
- good for one action on one visit or one alert, once, until it expires (7 days for "Mark paid",
  1 day for "Snooze 1 h").

Without `API_TOKEN` or an https `PUBLIC_URL`, alerts carry no buttons. Whoever can read your
alerts can press their buttons, which is one more reason to keep the ntfy topic secret.

## Other websites (cross-site requests)

A page on another site, open in the owner's browser, must not change anything here. The one
exception is `/api/actions`, which takes no sign-in and no cookie, only its own token.

- A change (any method but GET and HEAD) carrying `Sec-Fetch-Site` passes only when it is
  `same-origin` or `none`.
- Browsers send `Sec-Fetch-Site` only to HTTPS and localhost addresses, so over plain HTTP on the
  LAN the `Origin` header decides: it must equal the origin of `PUBLIC_URL`, or name the same host
  as the request. `Origin: null` is refused.
- A request with neither header comes from a program (curl, Open WebUI), not a page, and goes on
  to the token check.

Sources: [OWASP CSRF Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Cross-Site_Request_Forgery_Prevention_Cheat_Sheet.html)
("Fetch Metadata headers", "Using Standard Headers to Verify Origin");
[MDN, Sec-Fetch-Site](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Sec-Fetch-Site)
("only included in requests to potentially trustworthy URLs").

## The Host rule (DNS rebinding)

A rebinding page points its own name at this server, so the browser treats it as same-origin.
It still sends its own name in `Host`. The API answers only these names and gives 400 to any
other:

- the host of `PUBLIC_URL` (the address you open the app at; the port does not matter);
- the names and addresses in `ALLOWED_HOSTS` (comma separated, without a port);
- `localhost` and `127.0.0.1` (this machine, the container health check);
- `api` (the web container's proxy) and `ring-detector-api` (Open WebUI's alias on the shared
  Docker network, `http://ring-detector-api:8000`).

If you open the app at a second name or address, for example the LAN address once `PUBLIC_URL` is
an https name, add it to `ALLOWED_HOSTS`. The rule is Starlette's `TrustedHostMiddleware`.

## The ntfy topic is a secret

Anyone who knows `NTFY_TOPIC` and can reach the server can read every alert and its picture. Choose
a long random topic (`openssl rand -hex 16`). The same holds for each person's topic (**Random** on
the People form makes one). The app never writes a topic into the notifications list or the logs,
and the only API answer that holds one is the list of people, which owners alone can read: a refused
send is reported as "ntfy answered 403", an unreachable server as "ntfy cannot be reached
(ConnectError)".

An ntfy server that the internet can reach needs more than a secret topic:

- Refuse everyone by default (ntfy's `auth-default-access: deny-all`), so the topic is no longer the
  only lock.
- Give each app its own user that may only write to its own topics (the house topic and each
  person's), and set that user's token as `NTFY_TOKEN`. It is sent as `Authorization: Bearer`. A leaked token then cannot read alerts.
- Give the phone a user that may only read.
- Keep the token in `.env`, which git ignores. To revoke it, remove it on the ntfy server.

The "Open" link in an alert is sent only when `PUBLIC_URL` is https. Email keeps the link as text.

Source: [ntfy, access control](https://docs.ntfy.sh/config/#access-control).
