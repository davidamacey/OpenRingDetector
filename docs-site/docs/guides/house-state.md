---
description: Empty, guests or owner, set by hand, by a parked car or by a booking calendar.
---

# Empty, guests or owner

The **Overview** shows who has the house: **Empty**, **Guests** or **Owner**. It is worked out in this order.

1. **By hand.** Choose a state on the Overview. It holds until a booking of the calendar begins or ends. Without a calendar it holds until you change it. **Automatic** goes back to the two rules below.
2. **The booking calendar.** A booking that covers now means guests. A booking with `owner` in its title means the owner, and wins where two overlap.
3. **An unknown car.** A vehicle you have not named that came and has stood in one spot for over an hour means guests. It takes two clips that show it. The stay ends when a clip shows it driving off, when two clips in a row do not show it, or after a day with no clip of it.

A car that a clip has shown in the same spot for a day or more, with no clip before it without the car, is taken to be part of the view, such as a neighbour's.

## End-of-stay report

When guests or the owner leave, one report is made of the stay. It says when they came and left, which named vehicles and people came meanwhile, which wild animals were seen and which clips showed an accident or damage. These facts are written by code. When a [vision model](descriptions.md) is on, it adds up to two sentences from the clips' descriptions.

The report is one alert, **Guests have left** or **The owner has left**. It waits for the turnover clean: the first visit after the stay of each vehicle or person [paid per visit](known-visitors.md). The alert goes when that visit is over, or after `STAY_REPORT_HOURS` (24), and says whether it is paid. Without such a visit it says so.

The reports are under **Visits**, then **Stays**, where the turnover shows its payment as it is now. The [Open WebUI tool](open-webui.md) reads them too.

- A stay shorter than an hour has no report.
- When a car that made the house Guests leaves and is back within 12 hours, that is one stay. An alert that was already sent is not taken back, and a second one follows for the whole stay.

## Booking calendar

Put the calendar's export link in `.env` as `ICAL_URL` and run `docker compose up -d`. Booking sites and calendar apps call it the iCal, `.ics` or `webcal` link.

- An all-day booking runs from noon on its first day to noon on its check-out day. Entries with times are taken as they are.
- Cancelled entries are ignored. A repeating entry counts on its first date only.
- When the link cannot be read, the bookings read last stay in force.
