---
description: Run the vision models on an NVIDIA card. Not needed.
---

# Graphics card

Not needed. To run the worker's models on an NVIDIA card, install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html), set this in `.env`, and run `docker compose up -d`:

```bash
COMPOSE_FILE=docker-compose.yml:docker-compose.gpu.yml:docker-compose.prod.yml
```

In a `--build` install, leave `docker-compose.prod.yml` out and run `docker compose up -d --build`.

`GPU_ID` chooses the card (default 0). For Open WebUI as well, add `docker-compose.openwebui.yml` to the same line, before `docker-compose.prod.yml`.

On an RTX 3080 Ti the detector took 20 to 28 ms a picture instead of about 190 ms, with 400 MiB of graphics memory. The other models stay on the processor, so a whole clip gains less than that.
