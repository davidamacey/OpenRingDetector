# OpenRingDetector v3 plan

Goal: watch the Ring camera at a rented vacation home and tell the owner only what matters: the housekeeper
arrived or left (so she gets paid), a bear, snow, an accident. Keep useful footage, drop the rest, and answer
questions about it in the web app and from Open WebUI.

## Decisions

| Question | Decision | Why |
|---|---|---|
| Build on Frigate? | No | Frigate needs a continuous stream. Ring only gives event clips; ring-mqtt says continuous streaming "is not a supported use case ... this includes use with NVR tools like Frigate". Its good ideas are kept: review items, tracked objects, known names, retention by importance. |
| Runtime | ONNX Runtime on CPU, no torch, no VRAM | A few dozen clips a day; seconds per clip on CPU. TensorRT or custom kernels would save nothing a person can notice. `ONNX_DEVICE=cuda` is a switch, not a requirement. |
| Detector | YOLO26s | Found the parked truck in the night clips that YOLO26n missed or doubted. |
| Which car is it | CLIP ViT-B/32 (int8) + HSV colour histogram, ridge classifier trained from taught examples | See the measurements. A plate match overrides it when the plate is readable. |
| Wildlife | YOLO finds an animal, CLIP names it | YOLO called 7 of 10 raccoons "bear". |
| Snow and custom watches | CLIP text prompts against contrast prompts, alert on the change of state | No training. |
| Accidents and summaries | Vision model on a contact sheet, after the alerts are out | CLIP crash prompts scored night porch frames 0.18 to 0.40 and bears up to 0.84, so they are unusable. Local OpenAI-compatible server (Glimmer) first, Claude second, off when neither is set. |
| Queue | Postgres rows claimed with `FOR UPDATE SKIP LOCKED` | Survives restarts; no Redis. |
| Missed pushes | Ring history is read every few minutes | A dropped push loses nothing. |

## Measured before writing (4 local Ring clips, 40 or so public images)

- Alfa vs other cars, best cosine of another car to the Alfa: 0.935. v2 matched at 0.85, so it would have confirmed the wrong car.
- Trained head, held-out frames: Alfa near the porch +1.2, every other car -0.2 or lower. The far view of the Alfa (first second) is not matched; the near frames that follow are.
- Only one clip of the Alfa exists, so this proves separation from the other cars seen here, not from another red SUV.
- Snow prompt: snow photos 0.21 to 0.66 (8 of 10 at or above 0.43), no-snow photos at most 0.10, Ring frames at most 0.22. Threshold 0.4.

## Layout

`ring_detector/` one Python package: `db/` (models, repositories), `vision/` (detector, clip, frames, faces, plates),
`services/` (analysis, visits, watches, notify, describe, retention), `ring_client.py`, `worker.py`, `api/`, `cli.py`.
`frontend/` SvelteKit in the Cropwright style. `integrations/openwebui/` the chat tool.

Standards applied: integer keys inside and UUIDs outside, SQL only in `db/`, cursor paging, query plan test,
thin handlers, types generated from the OpenAPI contract, ruff + mypy + svelte-check gates.

## Visit rules (`services/visits.py`, pure function, table tested)

- No open visit and the car is seen: arrival.
- Open visit, car seen and still there at the end of the clip: extend.
- Open visit older than `MIN_VISIT_MINUTES`, car seen but gone at the end: departure now.
- Car was parked in view and is missing from `DEPARTURE_MISSES` checks in a row (clips or snapshots): departure at the last sighting.
- Nothing for `VISIT_TIMEOUT_HOURS`: departure, marked as a guess.
- Departure opens a payment; reminders repeat until it is marked paid.

## Verification

Unit tests; database tests on a throwaway Postgres; end-to-end run on the real Alfa clip in Docker; browser check of every page.
Not testable here: a live Ring sign-in (needs the owner's password and 2FA code).
