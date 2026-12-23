# Shared backbone: clip processing on shared engines

Status: planned, not started. It waits for the OpenProcessor frame engine release. Written 2026-12-23
after the 3.1.0 release.

## Goal

The project's other Open\* apps already run their heavy media work on shared Rust engines. This app
would use the same engines, so that one GPU service does this work for every app and each app stops
loading its own models:

- **OpenProcessor frame engine**: decodes video, picks frames, and runs detection and embeddings.
- **OpenTranscribe engine**: handles clip sound: speech, speakers, and later sound events.

The app keeps everything that is about the house: matching known vehicles, visits, stays, the pay
log, alerts, summaries, and the web app and API. Only the media work moves.

## What runs today, and what moves

| Step | Today | After |
| --- | --- | --- |
| Decode the clip and pick frames | `vision/frames.py` `read_clip()` (OpenCV) | Frame engine |
| Detect objects | `vision/detector.py` `Detector` (YOLO26s, ONNX) | Frame engine |
| Vehicle and scene vectors | `vision/clip.py` image `encode()` (CLIP ViT-B/32 int8) | Frame engine, if it serves the same model; the stored vectors must stay comparable |
| Plates, faces | `vision/` (fast-alpr; SCRFD and ArcFace, off by default) | Stay local at first |
| Turn the results into an `Analysis` | `services/analysis.py` `Analyzer` | Stays: it reads either source |
| Clip sound | Not used | OpenTranscribe engine, optional |

## Plan

1. **Connection point.** Put one interface in front of the media steps, so the `Analyzer` gets frames,
   boxes and vectors from either the local code or an engine client. A setting chooses between them,
   and the local code stays as the fallback. When the engine is set but cannot be reached, the worker
   falls back to the local code and reports this on the System page; it does not drop clips.
2. **Frame engine client.** Build it against the contract OpenProcessor publishes. The API, frame
   format, batching and GPU sharing are still open: their answer is pending. Add timeouts and bounded
   retries, and test the client against a recorded fake.
3. **Side by side.** Run both paths on the same sample of stored clips and compare: the labels found,
   the known-vehicle matches (the housekeeper's car) and the time per clip. Switch only if the matches
   are at least as good. If the engine's CLIP is not the same model, re-embed the known-vehicle
   examples and keep the old vectors until the switch is final.
4. **Clip sound (later).** Use OpenTranscribe's public REST API with an API key. Its internal engine
   gRPC is not a contract for other apps. Short 30–60 s clips suit it well. Speech and speaker counts
   work today. Sound events (bark, doorbell, alarm, crash) are not released yet, so read them as an
   optional field that starts to count once they ship. Still to decide: a shared engine instance, or
   one of this app's own on a GPU.
5. **Release.** The usual round (`scripts/test/round.sh`); the `models` tier also checks the engine
   path. A minor release, with the local path still the default for installs without an engine.

## Standards that apply

- API rules: timeouts and bounds on every engine call; long work stays in the worker, never in a
  request.
- Use the libraries and patterns the engines document; no hand-written protocol code where they ship
  a client.
- Tests: unit tests for the client against a fake, seen failing first. A database-tier test reads
  engine results through the `Analyzer` into stored detections.

## Open questions

- OpenProcessor: the contract, deployment (a shared service or one per app) and the GPU booking. An
  answer was promised after their release run.
- OpenTranscribe: a shared instance, or an engine of this app's own.
