---
description: The services and what happens to each clip.
---

# How it works

```mermaid
flowchart LR
    C[Ring camera] --> R[Ring cloud]
    R -->|push and history| W[worker]
    W --> A[objects, known cars, wildlife, snow]
    A --> D[(PostgreSQL and clip folder)]
    D --> N[alerts by ntfy or email]
    D --> V[vision model, optional]
    D --> API[API]
    API --> UI[web app]
    API --> O[Open WebUI, optional]
```

1. Ring sends a push message when the camera sees motion. Ring history is also read every few minutes, so a lost push loses nothing.
2. The worker saves the clip and picks up to 12 pictures from it.
3. It finds people, vehicles and animals. It compares vehicles with the ones you named.
4. It updates visits (arrived, left) and sends alerts.
5. If you set up a vision model, it then writes a sentence about the clip and checks for an incident.
6. Each finished day and visit gets its facts, and with a model a few sentences from the clips' descriptions. `DIGEST_HOUR` sends yesterday's in the morning.

The **How it works** page under **Setup** in the app shows the same steps with the models, settings and timings your installation uses.
