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

## Add one in words

On **Alerts**, press **New alert**, choose **Anything, in words**, and describe the thing, for example `a photo of a delivery van`. Press **Try on past clips** and move the slider until the right clips pass. Then **Save**. Choose **How it looks** for a state of the place, such as standing water. Words work for things that are easy to see. They cannot judge actions, such as someone falling.

## When they are sent

An alert stays quiet for a set time after it fires. Arrival and new-event alerts older than three hours are not sent; an accident found in a clip is still told for two days, with its day. Alerts go to ntfy and email, as set up at [first start](../getting-started/first-start.md#set-up-alerts-on-your-phone).

## The daily brief

Set `DIGEST_HOUR` to a morning hour, for example `8`, to get one alert a day called **Yesterday at the house**. It tells yesterday, then today so far if anything happened since midnight, then the visits still to pay.

Without a [vision model](descriptions.md) it gives the facts: how many clips of what, who came and when, and which alerts fired. With one, a few sentences tell the day instead. If they are not written yet, the alert waits until half past the hour and then sends the facts.

The same days are on the **Overview** and **Timeline** pages.
