---
description: Teach a car or a person once, then get arrivals, departures and a pay log.
---

# Known visitors

## Name the housekeeper's car

1. Wait for a clip with the car in it. Open it from the **Timeline**.
2. Select the box around the car.
3. Press **A new vehicle**.
4. Give a name, for example `Housekeeper`. Tick **leave and have to be paid** and set the amount. A payment link is optional.
5. Press **Save and learn**.

From the next clip on, you are told when the car arrives and leaves. A reminder comes every 24 hours until you press **Mark paid**.

To recognise a person by face instead, see [Face recognition](faces.md).

## A vehicle with no box

When detection misses a vehicle, open the clip, choose a picture of it and press **Draw a box**. Draw around the vehicle and say which one it is. The clip is not changed: the box is one more example to learn from.

## Ignore the road, count the parking space

Under **Setup**, **Areas on the picture** lets you draw on the camera's newest picture. Where a thing stands is the bottom middle of its box.

- **Ignore:** whatever stands there is dropped before any alert. Use it for a road.
- **Park in:** once a camera has one, a named vehicle starts and keeps a visit only while it stands in such an area. A car that drives past is still named on its clip.

Areas apply to clips analysed after you save them. An alert that looks for words still sees the whole picture.

## Visits in older clips

Visits are also found in older clips that show the car. They are marked as found afterwards, send no alert, and are owed only if you mark them paid. To work all past visits out again from the stored clips, for example after changing a visit setting, run:

```bash
docker compose run --rm worker visits --rebuild
```

It is safe to run again. Recorded payments are kept.

## Pay log

The **Visits** page shows each visit with its arrival and departure pictures, its length and the day it was paid. **Download CSV** gives the same as a file for a spreadsheet: the newest 5000 visits, or only those still to pay when **To pay** is chosen. The API takes the same filters at `/api/visits.csv`, with `subject`, `from`, `to` and `unpaid`.

## Help it learn

- **Add a night example.** The camera has no colour at night, so the car looks different. Open a night clip, select the car and press **This is Housekeeper**.
- If it names the wrong car, select the box, press **Wrong?** and then **Not Housekeeper**.
- A readable licence plate, if you enter one, settles the question.
