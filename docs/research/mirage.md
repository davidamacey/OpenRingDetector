# Cactus Mirage against the current pipeline

Verdict: **not now**, measured on 2026-12-22.

## What it is

[Cactus Mirage](https://huggingface.co/Cactus-Compute/mirage) is a small multitask vision model (Apache-2.0, 51.3M parameters, 21.6 MB file). One call returns objects with boxes and masks, text read from the picture, and a scene description. It runs only on the Cactus engine. It gives no image embedding. Its OCR reads Latin script only.

The vendor reports 107 ms on a phone CPU and publishes no detection or OCR benchmarks ([blog](https://cactuscompute.com/blog/mirage)).

Usage telemetry is on by default. Set `CACTUS_TELEMETRY=0` or `DO_NOT_TRACK=1` to turn it off.

## Method

| Item | Value |
|---|---|
| Hardware | 2 x Xeon E5-2680 v3 (AVX2, no AVX-512 or VNNI), 24 cores, 48 threads |
| Load | heavy: load average 84 to 93. Absolute times are pessimistic. Both pipelines ran back to back under the same load |
| Frames | 24 frames at 1920 x 1080, 6 from each of 4 local clips, day and night |
| Mirage | `cactus-compute` 4.4.0, engine 4.2.2, telemetry off |
| Current pipeline | YOLO26s ONNX, CLIP ViT-B/32 int8 and fast-alpr on vehicle crops, ONNX Runtime CPU |

## Speed and memory per frame

| Pipeline | Threads | Mean | Range | Peak memory |
|---|---|---|---|---|
| Mirage, full description | 48 | 6.9 s | 3.5 to 11.5 s | 194 MB |
| Mirage, objects and text only | 48 | 6.4 s | 3.5 to 13.1 s | not recorded |
| Mirage, full description | 4 | 8.1 s | 6.2 to 11.2 s | 194 MB |
| Mirage, objects and text only | 4 | 7.3 s | 6.0 to 8.8 s | not recorded |
| Mirage, form with 4 fields | 4 | not recorded | 3.2 to 6.4 s | not recorded |
| YOLO26s | 4 | 0.27 s | max 0.45 s | 441 MB for all three models |
| CLIP on vehicle crops, added | 4 | 0.14 s | | |
| fast-alpr on vehicle crops, added | 4 | 0.17 s | | |
| YOLO26s | 1 | 0.56 s | | |

Mirage was about 25 to 30 times slower than YOLO26s here. It used less memory. Our guess, not documented anywhere, is that its 2-bit kernels suit ARM better than x86.

## Quality on 24 frames

| Target | YOLO26s | Mirage |
|---|---|---|
| The taught red SUV (6 frames) | 6 of 6, scores 0.74 to 0.94, tight boxes | 4 of 6, scores 0.66 to 0.68. On 2 frames it called a shed roof a red car |
| Background cars | two separate cars in every frame | merged into one box in one clip; found in 3 of 6 frames in another |
| Single person, small or at night | found in all 3 clips with one person | found in none |
| Group of 4 to 5 people at night | found in 4 frames | one frame with 5 boxes, mostly on vehicles |
| Motorcycles | 3 frames | never named |
| False positives | none seen | whole-frame vehicle boxes on 9 frames |
| Box position | tight | about 5% of frame height too high on the SUV |
| Licence plates | none legible, none read | none; the plate field returned the word "plate" |
| Scene description | not its job | often wrong: night clips called daylight |

A form asking for the number of people answered 0 on all 6 frames tried (true counts 1, 1, 5, 0, 1, 0).

## Verdict

- It is far slower than the current pipeline on this CPU.
- It missed people, which matters most for a security camera.
- It cannot replace CLIP for "is this that car": there is no embedding, and "red sports car" does not single out one car.
- For a lighter mode, YOLO26n is the better thing to try.

## When to revisit

- Cactus publishes x86 performance figures or an AVX-512 or VNNI build.
- It publishes detection and OCR benchmarks.
- It exposes an image embedding.

## Sources

- [Model card](https://huggingface.co/Cactus-Compute/mirage)
- [Announcement](https://cactuscompute.com/blog/mirage)
- [Engine repository](https://github.com/cactus-compute/cactus)
- [Python package](https://pypi.org/project/cactus-compute/)
