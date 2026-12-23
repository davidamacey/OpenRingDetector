# OpenRingDetector v3 design

Status: built, not released. Open items are listed at the end.

Goal: watch the Ring camera at a rented vacation home and tell the owner only what matters: the housekeeper
arrived or left (so she gets paid), a bear, snow, an accident. Keep useful footage, drop the rest, and answer
questions about it in the web app and from Open WebUI.

## Decisions

| Question | Decision | Why |
|---|---|---|
| Build on Frigate? | No | Frigate needs a continuous stream. Ring only gives event clips; [ring-mqtt](https://github.com/tsightler/ring-mqtt/wiki) says continuous streaming "is not a supported use case ... this includes use with NVR tools like Frigate". Its good ideas are kept: review items, tracked objects, known names, retention by importance. |
| Runtime | ONNX Runtime on CPU, no torch, no VRAM | A few dozen clips a day; seconds per clip on CPU. TensorRT or custom kernels would save nothing a person can notice. `ONNX_DEVICE=cuda` is a switch, not a requirement. |
| Detector | YOLO26s | Found the parked truck in the night clips that YOLO26n missed or doubted. |
| Which car is it | CLIP ViT-B/32 (int8) + HSV colour histogram, ridge classifier trained from taught examples | See the matching rules. A plate match overrides it when the plate is readable. |
| Wildlife | YOLO finds an animal, CLIP names it | YOLO called 7 of 10 raccoons "bear". |
| Snow and custom watches | CLIP text prompts against contrast prompts, alert on the change of state | No training. |
| Accidents and summaries | Vision model on a contact sheet, after the alerts are out | CLIP crash prompts scored night porch frames 0.18 to 0.40 and bears up to 0.84, so they are unusable. Local OpenAI-compatible server first, Claude second, off when neither is set. |
| Queue | Postgres rows claimed with `FOR UPDATE SKIP LOCKED` | Survives restarts; no Redis. |
| Missed pushes | Ring history is read every few minutes | A dropped push loses nothing. |

## Matching rules (`vision/subjects.py`, `services/analysis.py`)

- Features: CLIP image vector plus 0.7 times a hue and saturation histogram of the middle of the crop.
- With counter-examples: class-balanced ridge regression. Other vehicles in the taught picture, and other
  known vehicles, are counter-examples. A crop scores at least `VEHICLE_THRESHOLD` (0.35), and its cosine
  similarity to the nearest example must be 0.70 or more.
- Without counter-examples: cosine similarity of 0.93 or more.
- At least one frame of a clip must reach `VEHICLE_SURE` (0.6). One vehicle per frame gets a given name.
- A plate equal to the known one (one character off if it has five or more) overrides the score.
- Faces (off by default): cosine similarity of `FACE_THRESHOLD` (0.5) or more to any taught example.

## Measured

Early, before writing (4 local Ring clips, about 40 public images):

- Plain CLIP cannot tell the cars apart: the closest other car scored 0.935 against the taught one, and v2
  matched at 0.85.
- Snow prompt: snow photos 0.21 to 0.66, no-snow photos at most 0.10, Ring frames at most 0.22. Threshold 0.4.

On what was built:

- CPU of a busy shared server: a 94 s clip took 7 to 22 s, a short one 2 to 4 s. Worker about 1.3 GB of
  memory, API about 0.3 GB. No graphics memory by default.
- Naming the car once found it in both copies of the one clip that has it and in none of three other clips,
  including a night clip with another truck. Closest other vehicle 0.68 similarity against the floor of 0.70,
  the right car 0.73 or more. The margin is thin until more examples are added.
- YOLO called 7 of 10 raccoon photos a bear, so a CLIP check was added: raccoons 0.02 or less except one at
  0.48, bears 0.25 to 0.98.
- 8 of 10 snow photos passed.
- The bear, snow and accident clips were made from public photos, not real Ring footage.

## Layout

`ring_detector/` one Python package: `db/` (models, repositories), `vision/` (detector, clip, frames, faces, plates),
`services/` (pipeline with watches and retention, analysis, visits, teach, notify, describe, status, storage), `ring_client.py`, `worker.py`, `api/`, `cli.py`.
`frontend/` SvelteKit in the Cropwright style. `integrations/openwebui/` the chat tool.

Standards applied: integer keys inside and UUIDs outside, SQL only in `db/`, cursor paging, query plan test,
thin handlers, types generated from the OpenAPI contract, ruff + mypy + svelte-check gates.

## Visit rules (`services/visits.py`, pure function, table tested)

- No open visit and the car is seen: arrival. Within 10 minutes of a departure, a car seen but gone at the
  end of the clip does not open a new visit (it is driving away).
- Open visit, car seen and still there at the end of the clip (its last two frames): extend.
- Open visit older than `MIN_VISIT_MINUTES` (15), car seen but gone at the end: departure now. A younger
  visit is extended.
- Car was parked in view and is missing from `DEPARTURE_MISSES` (2) checks in a row: departure at the last
  sighting. A check is a clip from that camera, or a snapshot taken every `SNAPSHOT_CHECK_MINUTES` (15).
- A car that parks out of view is not counted as missing.
- Nothing for `VISIT_TIMEOUT_HOURS` (6): departure at the last sighting, worded as a guess.
- A clip older than the last sighting (analysed late) changes nothing.
- A departure opens a payment if the subject has to be paid; reminders repeat every
  `PAYMENT_REMINDER_HOURS` until it is marked paid.
- Teaching a car renames recent detections; it does not create or change past visits.

## Verification

Unit tests; database tests on a throwaway PostgreSQL; end-to-end run on a real clip in Docker; browser check
of every page.

## Open

- A live Ring sign-in, push, history and clip download (needs the owner's password and 2FA code).
- Real vision models; only a stand-in server was used.
- GPU overlay: only the models were measured (detector 20 to 28 ms a picture against about 190 ms,
  400 MiB on an RTX 3080 Ti); a long run with the whole stack is still open.
- Vehicle matching on more clips and other similar cars.
- Wildlife, snow and incidents on real Ring footage.
