# v3.1 plan: the rest of the roadmap

Builds the open items of [product_roadmap.md](product_roadmap.md) section 4 on top of v3.0.0. Five lanes run
in parallel (one worktree each under `.claude/worktrees/`, branch `lane/<name>` from `main`), then one
gated wave and the release round, as in standard 06 and 07.

| Lane | Items | Files it owns | Migration |
|---|---|---|---|
| brief | N5 daily brief: [summaries_plan.md](summaries_plan.md) lanes 3 to 6 (worker, API, web, chat and docs) | `services/summarize.py` (new), `worker/`, `db/summaries.py`, Overview card, `integrations/openwebui/` | none (0101 exists) |
| alerts | N3 better alerts (titles, body, "Open clip" link, description replaces the alert, "Mark paid" and "Snooze 1 h" signed one-use actions); X5 health alerts (no events for N days, clip downloads failing, low battery when Ring reports it) | `services/notify.py`, `services/pipeline.py` trouble checks, a small `api/actions.py` | `0110` (one-use action tokens), down `0109` |
| review | N6 timeline and clip page polish; X4 "Is this the housekeeper?" queue on Known | `frontend/src/routes/timeline`, `events/[uuid]`, `known`, `services/teach.py`, `api/house.py` | none |
| house | X1 house state and stays (Empty, Guests, Owner; by hand, by an unknown car parked over 1 h, or an iCal link); X2 cleaning confirmation and pay log (pictures, length, paid date, CSV export) | `db/` stays, `services/stays.py` (pure rules), Overview, Visits page | `0111`, down `0110` |
| zones | X3 zones (ignore and parking areas drawn on the camera picture); name a vehicle from any clip, also one detection missed (draw a box) | clip page and Setup drawing component, `services/analysis.py` filter, `db/` zones | `0112`, down `0111` |

Rules for every lane: tests first and seen failing; light checks only (unit, contract, lint, types,
hooks on touched files); no database, compose or browser runs in the lane; after an API change
regenerate `frontend/openapi.json` and the types; settings go in `.env.example` and the docs site's
settings page; no personal details. The coordinator renumbers migrations if the chain differs at merge.

Wave: merge each with `--no-ff`, then `scripts/test/round.sh` on the merged head, a browser walk of
every page at 1440 and 390 px, and a live deploy. Release 3.1.0 with `scripts/build-push.sh`.
