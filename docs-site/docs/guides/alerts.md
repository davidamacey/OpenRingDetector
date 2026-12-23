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

An alert has to be on to reach anyone, and one that goes only to email stays email for people too.
A person's topic is on the same ntfy server as the house topic, so `NTFY_TOPIC` has to be set. Their
email needs `SMTP_HOST`. Each person signs in with their own token; see
[who can do what](../operations/security.md#who-can-do-what).

## Add one in words

On **Alerts**, press **New alert**, choose **Anything, in words**, and describe the thing, for example `a photo of a delivery van`. Press **Try on past clips** and move the slider until the right clips pass. Then **Save**. Choose **How it looks** for a state of the place, such as standing water. Words work for things that are easy to see. They cannot judge actions, such as someone falling.

## When they are sent

An alert stays quiet for a set time after it fires. Arrival and new-event alerts older than three hours are not sent. Set `DIGEST_HOUR` (0 to 23) for a short daily summary. Alerts go to ntfy and email, as set up at [first start](../getting-started/first-start.md#set-up-alerts-on-your-phone).
