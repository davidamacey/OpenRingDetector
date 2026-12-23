# Detection and licence plates

## Object detector

The app uses YOLO26s exported to ONNX with `end2end=True`. It was chosen over the smaller YOLO26n because YOLO26s found a parked truck in night clips that YOLO26n missed or doubted. YOLO26n is faster and lighter, but the app loads only `yolo26s.onnx`. A heavier runtime such as TensorRT was not used: a few dozen clips a day take seconds each on a CPU.

| Where | Time per frame |
|---|---|
| CPU, in Docker | about 190 ms |
| RTX 3080 Ti, `onnxruntime-gpu` | 20 to 28 ms, 400 MiB of graphics memory |

The export is converted once from the [Ultralytics](https://docs.ultralytics.com/models/yolo26/) weights (AGPL-3.0) by `scripts/download_models.sh`.

## Plate study

Question: would another detector or reader read plates on this camera?

### Method

| Item | Value |
|---|---|
| Frames | every 12th frame of 4 local clips, 790 frames, day and night |
| Vehicle crops | from YOLO26s (threshold 0.4), only crops 200 px wide or more: 880 crops, median 501 px wide |
| Hardware | server CPU, ONNX Runtime 1.32, 4 threads, no GPU |
| Test | each plate detector on each crop, then each reader on each box found |
| Counted as a read | mean character confidence 0.85 or more, as the app does |

The clips are private and are not published.

### Plate detectors

| Detector | Licence | ms per crop (median) | Crops with a "plate" | Confident reads |
|---|---|---|---|---|
| fast-alpr, YOLOv9-t 384 (in use) | MIT | 51 | 134 (147 boxes) | 0 |
| A public AGPL plate detector, YOLO26n 640, score 0.5022 or more | AGPL-3.0 | 79 | 52 | 0 |

The second detector took 78 ms on a whole frame and found boxes in 9 of 790 frames.

Privately trained plate models, not licensed for redistribution, were also tried. They read nothing either.

### Plate readers

| Reader | Licence | ms per plate (median) |
|---|---|---|
| `cct-xs-v2-global-model` (in use) | MIT | 5.7 to 7.4 |
| `cct-s-v2-global-model` | MIT | 40 to 54 |

### Why nothing was read

The crops were checked by eye.

- At night the infrared light turns a rear plate into a plain white rectangle.
- By day the cars park 15 to 20 m away. A plate is then 18 to 20 px wide, too few pixels to read.
- A car facing the camera showed no front plate.
- The other "plates" were false boxes: tail lights and a deck railing.

The highest reader confidence on any box was 0.83, below the 0.85 gate. No false read got through.

### Verdict

Keep fast-alpr. On this camera the limit is the pixels, not the model, so a switch gains nothing and costs about 1.5 times the detector time.

### When to revisit

- A camera sees plates large: at least about 32 px high, for example one aimed at the parking spot or driveway entrance at bumper height.
- At night, the infrared light does not wash the plate out.
- There is a labelled set of that camera's own plates to compare on. None exists today.

At that point, compare the public AGPL detector and `cct-s-v2-global-model` with the current pair.

## Limits

Four clips, one camera, one site. No plate was readable, so this study cannot rank the readers on accuracy.

## Sources

- [fast-alpr](https://github.com/ankandrew/fast-alpr), [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), [open-image-models](https://github.com/ankandrew/open-image-models)
- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)
