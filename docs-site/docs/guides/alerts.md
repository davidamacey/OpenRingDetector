---
description: The built-in alerts and how to add one in words.
---

# Alerts

These are set up on first start. Switch them on or off on the **Alerts** page.

| Alert | On at first | Note |
| --- | --- | --- |
| Bear | yes | Urgent. |
| Snow on the ground | yes | Sent when snow appears, not for every clip. |
| Accident or damage | yes | Works only with a [vision model](descriptions.md). |
| Doorbell | yes | |
| Deer | no | |
| Person | no | |

Arrival and departure alerts are set per vehicle or person, on the **Known** page.

## Wildlife and snow

**Activity**, then **Wildlife and snow**, shows the wild animals the camera saw, by month, with the best pictures of each. Those clips are kept for good.

While the snow alert sees snow, one picture is taken and kept each morning, from `SNOW_PICTURE_HOUR` (8). The page shows them with a line that says whether snow is on the ground; `GET /api/snow` gives the same line. Turning the snow alert off stops the pictures.

## Add one in words

On **Alerts**, press **New alert**, choose **Anything, in words**, and describe the thing, for example `a photo of a delivery van`. Press **Try on past clips** and move the slider until the right clips pass. Then **Save**. Choose **How it looks** for a state of the place, such as standing water. Words work for things that are easy to see. They cannot judge actions, such as someone falling.

## When they are sent

An alert stays quiet for a set time after it fires. Arrival and new-event alerts older than three hours are not sent. Set `DIGEST_HOUR` (0 to 23) for a short daily summary. Alerts go to ntfy and email, as set up at [first start](../getting-started/first-start.md#set-up-alerts-on-your-phone).
