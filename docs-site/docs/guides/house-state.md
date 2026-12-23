---
description: Empty, guests or owner, set by hand, by a parked car or by a booking calendar.
---

# Empty, guests or owner

The **Overview** shows who has the house: **Empty**, **Guests** or **Owner**. It is worked out in this order.

1. **By hand.** Choose a state on the Overview. It holds until a booking of the calendar begins or ends. Without a calendar it holds until you change it. **Automatic** goes back to the two rules below.
2. **The booking calendar.** A booking that covers now means guests. A booking with `owner` in its title means the owner, and wins where two overlap.
3. **An unknown car.** A vehicle you have not named that came and has stood in one spot for over an hour means guests. It takes two clips that show it. The stay ends when a clip shows it driving off, when two clips in a row do not show it, or after a day with no clip of it.

A car that a clip has shown in the same spot for a day or more, with no clip before it without the car, is taken to be part of the view, such as a neighbour's.

## Booking calendar

Put the calendar's export link in `.env` as `ICAL_URL` and run `docker compose up -d`. Booking sites and calendar apps call it the iCal, `.ics` or `webcal` link.

- An all-day booking runs from noon on its first day to noon on its check-out day. Entries with times are taken as they are.
- Cancelled entries are ignored. A repeating entry counts on its first date only.
- When the link cannot be read, the bookings read last stay in force.
