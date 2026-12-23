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

## What an alert says

The title says who or what, and where: "Bear at Side", "Housekeeper arrived at Side". The text says what was seen and when. When a [vision model](descriptions.md) has described the clip, the description takes the alert's place, quietly. This works in the Android and web apps of ntfy; [ntfy's documentation](https://docs.ntfy.sh/publish/#updating-deleting-notifications) does not list the iPhone app, where a second entry is to be expected. Email is not sent twice.

## What you can do from an alert

These need `PUBLIC_URL` to be an https address that your phone can reach. A tap opens the clip. The two buttons also need `API_TOKEN`:

- **Mark paid**, on a departure with a payment due and on its reminders. It works for 7 days.
- **Snooze 1 h**, on the alerts above. That alert stays quiet for an hour; the clips are still recorded. A likely accident is told anyway.

Each button works once, from the lock screen, without signing in. Email has no buttons. The buttons have not been tried on an iPhone.

## Health alerts

Each is told once, and again only after the problem has ended and come back.

| Alert | When |
| --- | --- |
| No events for 7 days | Ring is being read and has had nothing for `QUIET_ALERT_DAYS`. It does not yet know whether the house is empty. |
| Low battery | Ring reports a camera's battery at `LOW_BATTERY_PERCENT` or less. Wired cameras report none. |
| Clips are not downloading | Three clips in a row could not be downloaded. |

Losing the Ring sign-in or the connection has its own alert, repeated daily.

## Wildlife and snow

**Activity**, then **Wildlife and snow**, shows the wild animals the camera saw, by month, with the best pictures of each. Those clips are kept for good.

While the snow alert sees snow, one picture is taken and kept each morning, from `SNOW_PICTURE_HOUR` (8). The page shows them with a line that says whether snow is on the ground; `GET /api/snow` gives the same line. Turning the snow alert off stops the pictures.

## Alerts for each person

The house topic (`NTFY_TOPIC`) and `EMAIL_TO` get every alert. An owner can also add people under
**People** on the Setup page, choose which kinds each one gets, and give each their own ntfy topic,
an email address, or both. For example one person gets animals and another the payments to make.
For yourself to get only some kinds, subscribe to your own topic instead of the house topic.

| Kind | What it covers |
| --- | --- |
| Arrivals, Departures | The vehicles and people named on **Known** that are set to tell |
| Payments to make | A departure that leaves a payment open, and the reminders |
| Doorbell | The doorbell alert |
| Accidents and damage | The accident alert |
| Animals and things | Alerts for a thing, such as Bear or Deer, and those written in words |
| How it looks, such as snow | Alerts for a state of the place |
| Problems with the system | For example Ring signed out |
| Daily digest | Needs `DIGEST_HOUR` |
| End-of-stay report | One per stay of guests or the owner; see [the report](house-state.md#end-of-stay-report) |

An alert has to be on to reach anyone, and one that goes only to email stays email for people too.
A person's topic is on the same ntfy server as the house topic, so `NTFY_TOPIC` has to be set. Their
email needs `SMTP_HOST`. Each person signs in with their own token; see
[who can do what](../operations/security.md#who-can-do-what).

## Add one in words

On **Alerts**, press **New alert**, choose **Anything, in words**, and describe the thing, for example `a photo of a delivery van`. Press **Try on past clips** and move the slider until the right clips pass. Then **Save**. Choose **How it looks** for a state of the place, such as standing water. Words work for things that are easy to see. They cannot judge actions, such as someone falling.

## When they are sent

An alert stays quiet for a set time after it fires. Arrival and new-event alerts older than three hours are not sent; an accident found in a clip is still told for two days, with its day. Alerts go to ntfy and email, as set up at [first start](../getting-started/first-start.md#set-up-alerts-on-your-phone).

## The daily brief

Set `DIGEST_HOUR` to a morning hour, for example `8`, to get one alert a day called **Yesterday at the house**. It tells yesterday, then today so far if anything happened since midnight, then the visits still to pay.

Without a [vision model](descriptions.md) it gives the facts: how many clips of what, who came and when, and which alerts fired. With one, a few sentences tell the day instead. If they are not written yet, the alert waits until half past the hour and then sends the facts.

The same days are on the **Overview** and **Timeline** pages.
