---
description: The computer, accounts and space OpenRingDetector needs.
---

# Requirements

- A Linux computer that stays on, with Docker and Docker Compose v2.
- `curl` and `sha256sum` (present on most Linux systems), for the install and the model download.
- `git`, only to install from a clone.
- Internet access.
- A Ring camera or doorbell, and a Ring subscription for the recordings.
- A phone with the [ntfy](https://ntfy.sh) app, or an email account that can send mail.

## Memory and disk

- The worker used about 1.3 GB of memory and the API about 0.3 GB in tests. The database, the web server and ntfy come on top.
- Clips are limited to 100 GB by default. Pictures and the database need some space besides. See [Storage and retention](../configuration/storage.md).

No graphics card is needed. An NVIDIA card can be used: see [Graphics card](../configuration/gpu.md).
