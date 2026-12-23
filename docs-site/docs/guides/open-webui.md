---
description: A read-only Open WebUI tool that answers questions about your visits and clips.
---

# Open WebUI tool

A read-only tool lets a model in Open WebUI answer questions such as "was the housekeeper there this week, and did I pay?", "what happened on Saturday?", "any bears lately?" or "what does the driveway look like?". Every event comes with a link that opens it in the app. The same links are sent as [citations](https://docs.openwebui.com/reference/plugins/events-and-ui) under the answer (at most 30 per call), so they are there whatever the model writes.

| Function | Answers |
| --- | --- |
| `house_status` | The newest day told, whether the house is empty or has guests or the owner, who is there now, unpaid visits, snow, today's events. |
| `read_summaries` | What happened on each day, with a link to it. |
| `find_events` | Clips by words, kind and period; pictures that only look like the words are listed apart. |
| `show_event` | One clip, with its picture. |
| `list_visits` | Arrivals, departures and payments, with what happened in a visit; unpaid and current visits of any age. |
| `show_camera` | The last requested picture. |

`show_event` and `show_camera` put the picture into the chat for the person, as a [Rich UI embed](https://docs.openwebui.com/reference/plugins/events-and-ui): a small page with the picture, the camera, the time and, for a clip, its summary. The model gets the text only, not the picture, so it cannot describe more than the text says. If you pasted an earlier copy of the tool, paste it again.

## Set up

1. In `.env`:

   ```bash
   COMPOSE_FILE=docker-compose.yml:docker-compose.openwebui.yml:docker-compose.prod.yml
   OPENWEBUI_NETWORK=<the Docker network of your Open WebUI container>
   API_TOKEN=<openssl rand -hex 24>
   READ_TOKEN=<openssl rand -hex 24>
   PUBLIC_URL=<the address you open the app at; the links use it>
   ```

   `docker network ls` lists the networks. Then run `docker compose up -d`.

2. In Open WebUI, go to Workspace, Tools, the plus button, and paste `integrations/openwebui/ring_detector_tools.py`.
3. Open the tool's settings (the gear) and set `api_key` to the `READ_TOKEN`.
4. Switch the tool on for a model, or in a chat.

In a setup that installs tools from files, copy `ring_detector_tools.py` and `ring_detector_tools.valves.json` and provide `RING_DETECTOR_READ_TOKEN`.
