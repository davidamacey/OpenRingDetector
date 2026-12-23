# Model research

What was tried, what was measured, and why each model was chosen. Measured on 2026-12-22 unless a page says otherwise. The sample is small (4 local clips), so read the numbers as a first indication.

| Page | What it answers |
|---|---|
| [Detection and plates](detection-and-plates.md) | Which object detector, and why no licence plate is read on this camera |
| [Cactus Mirage](mirage.md) | Can one small multitask model replace the CPU pipeline? Not now |
| [Remote push](remote-push.md) | How an iPhone gets alerts and pictures away from home without a VPN |

## Current model stack

| Job | Model | Runs on | Notes |
|---|---|---|---|
| Object detection | YOLO26s, ONNX, end-to-end head (`end2end=True`, output `batch x N x 6`, no separate NMS step) | CPU, or GPU with `ONNX_DEVICE=cuda` | See the timings below |
| Vehicle matching | CLIP ViT-B/32 int8, a hue and saturation histogram, class-balanced ridge regression on taught examples | CPU | A readable plate that matches overrides the score |
| Licence plates | fast-alpr: `yolo-v9-t-384-license-plate-end2end` and `cct-xs-v2-global-model` | CPU | A read counts at mean confidence 0.85 or more |
| Faces (off by default) | SCRFD-10G and ArcFace w600k_r50, ONNX | CPU or GPU | Weights are for non-commercial research |
| Clip descriptions | A local vision model on an OpenAI-compatible server, Claude, or OpenAI | Your server or the provider | `LLM_PROVIDER` sets which and in what order |

| Detector timing per frame | Value |
|---|---|
| CPU, in Docker | about 190 ms |
| RTX 3080 Ti, `onnxruntime-gpu` | 20 to 28 ms, with 400 MiB of graphics memory |

Only the models were timed on the GPU. A long run of the whole stack on a GPU is still to be done.

## Description model

The description model gets a contact sheet of 12 frames, after the alerts have gone out. The local server is asked with one forced tool call, because it ignored a JSON schema in `response_format`. Claude and OpenAI hold the answer to a schema themselves.

| Measured on a local server running a model called Glimmer | Value |
|---|---|
| Video input, 20 s of video | 12 to 20 s per answer |
| Input of 20 full-size stills | 27 s per answer |
| Video token rate | 270 tokens per second of video |

Calculated, not measured, for a 94 s clip: about 2,000 input tokens for the contact sheet, about 5,400 for 12 separate frames and about 25,000 for the video. Which input gives the most correct facts is not yet measured. See the [summaries plan](../design/summaries_plan.md).

Sources: [vLLM multimodal inputs](https://docs.vllm.ai/en/latest/features/multimodal_inputs.html), [Claude vision](https://platform.claude.com/docs/en/build-with-claude/vision).
