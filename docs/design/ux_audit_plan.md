# UX audit and redesign: visits, known, activity

Status: plan, 2026-12-22. Audit of the v3 web app against the owner's feedback, then a build plan in three lanes.
A fresh agent can build from this file alone. Read `docs/design/product_roadmap.md` section 5 (design bar) and
`docs/design/summaries_plan.md` (day and visit summaries) first; this plan uses both and does not repeat them.

The owner said:

- "All the clicks seem to be circling back to the clip or the timeline or the item of interest."
- "Too many clicks, it's like inception, and we do not get more information."
- "The overview image is really large for the root of the page."
- "Look now needs an animation or shimmer while taking the picture."
- Wants visit history and analytics: "when they arrive, a timeline like video, professional, good looking, with
  information."

How the audit was done: the live web app walked read-only in Playwright (every non-GET request blocked), at 1440,
820 and 390 px, with the data there is (one 2023 housekeeper visit from history, the Housekeeper subject, a few
December clips). Screenshots are in `.claude/tmp/ux/` (git-ignored; they show guests, never publish them). Code read:
`frontend/src/routes/**`, `frontend/src/lib/components/**`, `ring_detector/api/*`, `ring_detector/db/{events,people}.py`.

## 0. Findings in one table

| # | Finding | Where | Severity |
|---|---|---|---|
| F1 | There is no visit page. A visit is only a row of text in three places (Visits, the subject page, the clip's known card). Every "more" link on it opens a clip | `routes/visits`, `subject/SubjectVisits.svelte`, `KnownMatch.svelte` | High |
| F2 | The loop: clip → "The visit" → subject page anchor `#visit-…` → "Departure clip" → clip → "The visit" … The owner never reaches a page that shows the whole stay | `KnownMatch.svelte`, `SubjectVisits.svelte` | High |
| F3 | The live stack's API image is older than its web image: `GET /api/subjects/{uuid}` answers 405, so `/known/[uuid]` shows "Method Not Allowed". The subject page is a dead end today | live `ringdetector-api-1` vs `web-1` | High (deploy) |
| F4 | Overview camera tile is 816 × 458 px at 1440 and 100% wide at 390, and with no picture it is an empty grey box with a camera icon. It pushes everything else below the fold on a phone | `routes/+page.svelte` | High |
| F5 | "Look now" gives no feedback beyond the line "Taking a picture" in small grey text; the big picture area does not change | `routes/+page.svelte` | Medium |
| F6 | "Last 24 hours" shows five zeros and links each to an unbounded Timeline filter: "Wildlife 0" opens every wildlife clip ever. Count and list disagree | `routes/+page.svelte` | Medium |
| F7 | "Worth a look" has no time limit: a 2023 clip is the only card | `db/events.notable` | Medium |
| F8 | "2658 clips waiting" chip links to Timeline, which hides waiting clips (`status != 'pending'`). Dead end | `shell/StatusChips.svelte`, `db/events._apply` | Medium |
| F9 | On a clip the nav highlights Timeline and Back says "Timeline" even when opened from Visits by a new tab or link | `navEntries.currentEntry`, `known.backTo` | Low |
| F10 | On the clip, "Who is this?" says "Not recognised yet" right under a card that says the Housekeeper is recognised, and offers two identical buttons "Car" "Car" | `routes/events/[uuid]` | Medium |
| F11 | Repeated information: the subject's "Arrives / Leaves" rules show on the Known card, the subject header and Alerts; visit times are written as text three times; no page shows the departure picture | several | Medium |
| F12 | Visits list: the thumbnail is not a link; only "Arrival" (and "Departure") open clips; a from-history 2023 visit offers "Mark paid" as the primary blue button; paid rows show no paid date; no week or month grouping | `routes/visits` | Medium |
| F13 | Mobile header wraps to two rows (about 200 px) with the waiting chip; the bottom bar covers card content while scrolling | `+layout.svelte`, `StatusChips.svelte` | Medium |
| F14 | The clip page shows the local model's internal name ("Written by …") and "100% match" | `routes/events/[uuid]`, `known.statement` | Low |
| F15 | No day view of the house: no day bar, no marks, no summary; quiet clips fill the Timeline | `routes/timeline` | High (roadmap 2.2) |

How the big products organise it (official help pages):

| Product | How history is organised | Taps to a clip |
|---|---|---|
| Google Home | An all-home Activity tab (camera events mixed with other home events, filters Devices, Events, Date) and, per camera, a Timeline (scrub, white marks per event, Forward/Reverse jumps between events) or an Events list (type, time, duration). An evening Home Brief at the top. [10904254](https://support.google.com/googlehome/answer/10904254), [9691801](https://support.google.com/googlehome/answer/9691801), [15542305](https://support.google.com/googlehome/answer/15542305) | Activity, event: 2 |
| Google familiar faces | Faces are named in history and can be filtered; a "New faces" list asks for names. [9268625](https://support.google.com/googlehome/answer/9268625) | — |
| Ring Event History | One list for all devices from the dashboard History tile, filters by device and event type, an Event Summary button; similar events close in time grouped into one entry with a count. [16fks](https://ring.com/support/articles/16fks/Using-Event-History-Timeline), [ul638](https://ring.com/support/articles/ul638/using-the-ring-app-features-and-functions), [97l0i](https://ring.com/support/articles/97l0i/Ring-Video-Descriptions-Single-Event-Alert-Beta) | History, event: 2 |
| Ring Timeline | Slide past event marks; with 24/7 recording pinch to zoom from minutes to hours. [16fks](https://ring.com/support/articles/16fks/Using-Event-History-Timeline), [wtr7r](https://ring.com/support/articles/wtr7r/24-7-recording-security-cams) | 1-2 then slide |
| Ring Daily Highlights, Video Search | A recap card at the top of History, its clips split Noteworthy and Other; search by words. [5q2t9](https://ring.com/support/articles/5q2t9/daily-highlights), [4l5lb](https://ring.com/support/articles/4l5lb/video-search) | — |
| Ring Familiar Faces | Filter history by a named person or group; a new face offers "Name this person". [z3yhg](https://ring.com/support/articles/z3yhg/familiar-faces) | — |

Lessons: a day is the unit; marks on a bar are how people skim; a group of clips is one entry with a count; a named
person is a filter, not a maze. Neither product has a "visit" (a stay with arrival, departure and pay): no help page
describes one. That page is ours to design, and it is the centre of this plan.

## 1. The owner's eight tasks

| # | Question | Job |
|---|---|---|
| T1 | Was the housekeeper here this week? | Pay and trust |
| T2 | Did I pay for Tuesday? | Pay |
| T3 | When did they arrive and leave? | Pay, look back |
| T4 | What happened at the cabin yesterday? | Look back |
| T5 | Show me the bear | Find |
| T6 | Is anyone there now? | Know now |
| T7 | Teach it this car | Teach |
| T8 | Check the camera | Trust |

## 2. Today's click map

A click is one tap or press that changes the page or opens something. Counted from Overview, with the shortest path.
"Loop" marks where the path returns to a clip or the Timeline instead of an answer.

| Task | Clicks today (shortest) | Count | Loops, dead ends, repeats |
|---|---|---|---|
| T1 this week | Known → Housekeeper card → subject page "Visits this month" and the visit list | 2 | Dead end live (F3: 405). The page counts this month, not this week. Overview "Known 0" → Timeline of clips, not visits (loop) |
| T2 paid Tuesday | Visits → "To pay" | 2 | A paid row says "Paid $150" with no date; no week grouping; Undo only in a toast |
| T3 arrive and leave | Visits → "Arrival" (clip) → Back → "Departure" (clip) | 4 | Loop: on the clip, "The visit" → subject page `#visit` → "Departure clip" → clip. Times are text only; no page shows both pictures |
| T4 yesterday | Timeline → scroll to the day (or "Up to" date field, 2 more) → each clip → Back | 1 + 2 per clip | No day summary, no day bar; quiet clips take most cards. "Last 24 hours" counts are the only digest |
| T5 the bear | Timeline → Wildlife → card → Play | 4 | Overview "Wildlife N" is a 24 h count but opens all wildlife ever (F6) |
| T6 anyone now | Overview "At the house now"; Look now | 0-1 | Only named subjects; a stranger's truck parked is not said. Look now gives almost no feedback (F5) |
| T7 teach a car | Known → "Choose from a clip" (Timeline, vehicles) → card → select the box → "A new vehicle" → Save | 6 | Loop: Known sends you to Timeline. On the clip, "Car" "Car" buttons do not say which car (F10) |
| T8 check camera | Overview battery chip; Setup for health | 0-1 | "2658 clips waiting" opens Timeline, which hides them (F8). Picture age is easy to miss |

Today's navigation, with the loop:

```text
Overview ──► Timeline ──► Clip ◄──────────────┐
   │                        │ "The visit"      │ "Departure clip"
   ├──► Visits ──"Arrival"──┘                  │
   │                        ▼                  │
   └──► Known ──► Subject page (#visit-row) ───┘
                    └─"All clips"──► Timeline (again)
```

## 3. New information architecture

One page, one question. Every list row opens the page that answers its question; a clip is reached from a visit,
a day or a search, and the clip links back to the visit it belongs to.

| Page | Path | The one question it answers |
|---|---|---|
| Overview | `/` | What is going on now, and what needs me? |
| Activity | `/activity?day=YYYY-MM-DD` (`&range=week`) | What happened on this day (or week)? |
| Visits | `/visits` | Who came, when, and is it paid? |
| Visit | `/visits/[uuid]` (new) | How did this one stay go: arrived, left, how long, paid, what happened? |
| Known | `/known` | Who does it know, and who should I teach it? |
| Subject | `/known/[uuid]` | What is this person's or car's pattern and pay history? |
| Timeline | `/timeline` | Find a clip (search, filter, browse) |
| Clip | `/events/[uuid]` | Watch it and correct what it saw |
| Alerts | `/alerts` | What tells me, and how? |
| Setup | `/system` | Is it working? |

### 3.1 Navigation

```text
                         ┌──────────────► Visit /visits/[uuid] ◄─────────┐
                         │ row, "here now",   │ strip of clips            │ "Part of Housekeeper's
                         │ "to pay"           ▼                           │  visit" link
Overview ──► Visits ─────┘               Clip /events/[uuid] ─────────────┘
   │                                        ▲        ▲
   ├──► Activity (day bar, marks) ──mark────┘        │
   │        ▲ "Yesterday", "Today" card              │
   ├──► Known ──► Subject /known/[uuid] ──visit bar──► Visit
   │               (history strip, patterns, pay log)
   └──► Timeline (search, filters) ──card────────────┘
```

Rules:

- A visit, anywhere (Overview, Visits, subject page, clip page), links to `/visits/[uuid]`. Nothing links to
  `/known/[uuid]#visit-…` any more.
- A clip links to its visit when it is inside one, and to the previous and next clip of the same day.
- Activity marks open the clip. Activity visit bars open the visit.
- A subject's name, anywhere, opens the subject page. "All clips" of a subject opens Timeline filtered by it (the
  one intended Timeline link).
- The nav entry for a clip follows where it was opened from (Visits, Activity, Timeline); default Timeline.

Nav entries:

| Width | Entries |
|---|---|
| 1440, 820 (sidebar) | House: Overview, Activity, Visits. Find: Timeline. Teach: Known, Alerts. System: Setup |
| 390 (bottom bar, 5 tabs) | Overview, Activity, Visits, Known, Timeline. Alerts and Setup move to the header (bell and gear icon buttons, 44 px) |

### 3.2 Click counts after the change

| Task | New path from Overview | Before | After |
|---|---|---|---|
| T1 this week | Overview "Known lately" line: "Housekeeper: 2 visits this week, last Tue 10:02 AM" (week strip: 1 tap to subject page) | 2 (dead end live) | 0 (1 for the week strip) |
| T2 paid Tuesday | Visits, grouped by week; the Tuesday row says "Paid Wed 23 Dec, $150" | 2 | 1 |
| T3 arrive and leave | Overview visit row (here now, to pay, known lately) → Visit page with both pictures and times | 4 | 1 |
| T4 yesterday | Overview Today card → "Yesterday" → Activity for that day: summary, day bar, the day's clips | 1 + 2 per clip | 1 |
| T5 the bear | Activity → the wildlife mark (or Worth a look card when it is this week) | 4 | 2 (1 if this week) |
| T6 anyone now | Overview: "At the house now" plus the dated camera tile; Look now with shimmer | 0-1 | 0 (1 to take a picture) |
| T7 teach a car | Known → "Seen lately, not named" crop → name dialog → Save | 6 | 2 + Save |
| T8 check camera | Overview camera tile: picture age, battery, last motion, queue state; Setup from the header | 0-1, queue chip a dead end | 0 (1 for Setup) |

### 3.3 Visit page `/visits/[uuid]` (new)

The destination for a stay. Linked from Visits, Overview, the subject page and the clip page.

```text
1440 ────────────────────────────────────────────────────────────────────────
← Visits                                                      [⋯ Delete]
Housekeeper                                  [To pay $150]  [Pay ↗] [Mark paid]
Tue 22 Dec · arrived 10:02 AM · left 1:40 PM · 3 h 38 min · Side
┌──────────────────────────┐ ┌──────────────────────────┐ ┌───────────────────┐
│ Arrival picture          │ │ Departure picture        │ │ Summary (model)   │
│ 10:02 AM   ▶ clip        │ │ 1:40 PM    ▶ clip        │ │ facts line        │
└──────────────────────────┘ └──────────────────────────┘ │                   │
Stay bar  6 AM ─────────[██████████████]──────────── 6 PM  │ Notes [textarea]  │
          marks ▲ ▲   ▲      ▲  ▲ (clips during the stay)   │ Saved 10:45 AM    │
Clips of this visit (in order)                             │                   │
[thumb 10:02][thumb 10:15][thumb 11:30][thumb 1:38][thumb 1:40] →  │ Paid: not yet │
‹ Previous visit (Fri 18 Dec)                 Next visit ›  └───────────────────┘
```

| Part | Content | Notes |
|---|---|---|
| Header | Subject name (link to subject page), state chip (There now / To pay $x / Paid on date / Record from history), Pay link, Mark paid (primary only when `payment_due`) | From-history visits: "Record only, found in old clips" chip; Mark paid is a secondary button |
| Times line | Day, arrived, left (or "still here"), length, camera; "last seen" wording when the departure was not seen (as `routes/visits` `when()` does now) | One sentence, tabular numbers |
| Two pictures | Arrival and departure pictures (the best frame of each clip), each with time and "Play clip" | A missing departure says "Not seen leaving; last seen 1:20 PM" with the last clip's picture |
| Stay bar | A horizontal bar for the day around the stay (stay ±2 h, at least 6 h wide), the stay as a filled band, each clip in the window as a mark; tap a mark → clip | Same `DayStrip` component as Activity, one lane |
| Clips strip | All clips on the visit's camera from arrival −5 min to departure +5 min, oldest first; ones that show the subject have a green edge; quiet ones dimmed | Horizontal scroll, `w-40` thumbs like `SubjectClips` |
| Summary | `VisitOut.summary` from `summaries_plan.md` when it lands; until then hidden | Facts by code, words by the model |
| Notes | Plain text, 2000 chars, autosaved on blur ("Saved 10:45 AM") | New column `visits.notes` |
| Pay | Amount (editable, `PATCH amount` exists), paid date, Undo | |
| Prev / next | Previous and next visit of the same subject | Keyboard ← → |

At 390: one column in this order: header, times, the two pictures side by side (each 50%), stay bar, clips strip,
pay, notes, summary, prev/next. Mark paid in a sticky footer above the tab bar when the visit is to pay.

### 3.4 Subject page `/known/[uuid]`

| Section | Content |
|---|---|
| Header | As now (`SubjectHeader`), but "Arrives / Leaves" rules fold into one line "Tells you on arrival and departure; reminds you to pay $150" with Edit. They are no longer repeated on the Known card |
| Facts | Last seen, visits this week, visits this month, to pay (as `SubjectFacts`, plus this week) |
| History strip | 8 weeks × 7 days grid, newest week on top. Each day is a 24 h lane (6 AM to 10 PM shown) with the visit as a band, like a video scrubber. Tap a band → Visit page. Week label on the left ("15 Dec"), weekday labels on top. Range switch: 8 weeks / 6 months (6 months shows one cell per day, filled when there was a visit) |
| Patterns | Plain sentences from code: "Usually Tuesday and Friday", "Arrives around 10 AM", "Stays about 3 h 30 min", "4 visits in the last 4 weeks". Shown only with 3 visits or more; else "Patterns show after 3 visits" |
| Analytics | One small bar chart: visits per week, last 12 weeks (one series, so no legend; bars with 4 px rounded tops, 2 px gaps, value on hover). A table view toggle |
| Pay log | Table: date, length, amount, paid on. Month subtotals. "Paid $600 in November, $150 to pay". Paged by cursor ("Older visits") |
| Visits | Removed as a separate list: the pay log is the list, each row opens the Visit page |
| Recent clips | As now (`SubjectClips`), "All clips" → Timeline filtered |
| Examples | As now (`SubjectExamples`) |

### 3.5 Activity `/activity` (new)

The house's day, like Google's Activity and Ring's History, with the day bar Ring's Timeline has.

```text
1440 ────────────────────────────────────────────────────────────────────────
Activity                         [‹] Tuesday, December 22 [›] [Today] [Day|Week]
Summary: "Quiet morning. Housekeeper 10:02 AM to 1:40 PM. A bear at 9:14 PM."
          facts: 14 clips · 1 visit · 1 wildlife                 (summaries_plan)
          12 AM    3     6     9     12 PM   3     6     9    12 AM
Known     ───────────────────[████ Housekeeper ████]────────────────
People    ─────────────●──────────────────●─────────────────────────
Vehicle   ──────────────────────●─●─────────────────────────────────
Wildlife  ────────────────────────────────────────────────────●─────
To check  ──────────────────────────────────────────────────────────
Motion    ─|──|─────|─────────||───────|──────────|─────────────────   (grey ticks)
Clips of the day (oldest first; "8 clips with nothing new" folded into one row)
[row: thumb · 9:14 PM · Wildlife · Bear · summary line]  …
Last 30 days: clips per day by kind (stacked bars, legend, table toggle)
```

- Lanes give identity by position and label; colour only repeats it. Colours (validated with the dataviz skill's
  `validate_palette.js`, dark mode on `surface-1` #141419: all checks pass, worst adjacent CVD ΔE 11.1): People
  `#338ced`, Vehicle `#e76624`, Known `#00a888`, Wildlife `#d28e05`. To check uses the status colour
  `--color-danger` with the triangle icon, never a series colour. Motion only is `--color-fg-3` ticks.
- Marks ≥ 8 px, hit target 44 px tall per lane on touch. Marks closer than 6 px merge into one with a count ("3").
- Hover (pointer) or tap (touch): a tooltip card with the poster at 240 px, time, headline; click or second tap opens
  the clip. Keyboard: Tab to the lane, ← → between marks, Enter opens.
- Week view: 7 rows (days) × 24 h, one lane per day, marks coloured by kind; tap a day label → Day view.
- Day picker: ‹ › skip to the previous or next day that has clips (`previous_day`, `next_day` from the API).
- 390: lanes stack the same way at full width with hour labels every 6 h; the chart shows 14 days; the clip list
  is one column of rows.
- Chart rules (dataviz skill): one axis, recessive grid, thin bars with 2 px surface gaps between stacked segments,
  4 px rounded data ends, a legend because there are several series, a table view, hover tooltip per bar. Text in
  `fg` tokens, never the series colour.

### 3.6 Timeline `/timeline`

Stays the place to find a clip. Changes only:

- Each day heading gets "Open the day" → `/activity?day=…`.
- Within a day, runs of "Nothing new / Motion only" cards fold into one row "6 clips with nothing new, 8:12 AM to
  2:40 PM" that expands in place.
- The "Up to" date field becomes "Go to day".
- The waiting chip (F8) links to Setup's queue line, not here.

### 3.7 Clip page `/events/[uuid]`

Watch and correct. Changes only:

- Under the title: "Part of Housekeeper's visit, Tue 10:02 AM to 1:40 PM" → Visit page (from `EventDetail.visits`).
  Replaces the "The visit" button and the per-box `GET /subjects/{uuid}/visit` call in `KnownMatch`.
- Previous and next clip of the same day (buttons, keys `[` `]`), from `EventDetail.previous` and `.next`.
- "Who is this?" lists only unnamed boxes, each as a crop thumbnail with its label ("Car, left"), not "Car" "Car".
  Its first line drops "Not recognised yet" when a known card is shown above.
- "Written by" says "Local model" or "Claude" (from the provider), never an internal model name.
- Match wording: "Very likely" (≥ 0.9), "Likely" (≥ 0.75), else "Maybe", with the number on hover only.

## 4. Overview

Answers: what is going on now, and what needs me? Order of importance: who is here, what to pay, the camera, today,
worth a look.

### 4.1 Layout

```text
1440 (content 1200 px, 12 columns)
┌ Camera tile (5 col, picture 16:9, max 480 × 270) ┐┌ At the house now (7 col) ─────────────────┐
│ [picture]                                         ││ ● Housekeeper since 10:02 AM, 1 h 20 min ›│
│ Side · Live picture 10:42 AM (3 min ago) · Bat 100%││ Known lately: Housekeeper last Fri, 2 this │
│ [Look now]                     Last motion 9 min  ││ week ›                                    │
└───────────────────────────────────────────────────┘├ To pay (only when there is) ───────────────┤
                                                     │ Housekeeper Fri 18 Dec $150 [Pay][Mark paid]│
                                                     ├ Today ─────────────────────────────────────┤
                                                     │ mini day bar (one lane, coloured marks)    │
                                                     │ 6 clips · 1 visit · 0 wildlife · Yesterday ›│
                                                     └────────────────────────────────────────────┘
Worth a look (last 7 days, 4 cards in one row)                                   Open the timeline ›

820 (two columns 6/6)
[Camera tile]              [At the house now]
                           [To pay]
[Today, full width                              ]
[Worth a look, 3 cards per row                  ]

390 (one column)
[At the house now]
[To pay]                    (only when there is)
[Camera tile: picture full width, 16:9 → about 200 px tall]
[Today]
[Worth a look: horizontal scroll, 1.3 cards visible]
```

- The camera tile is never wider than 480 px at 1440 (`max-w-[30rem]`), and the picture is `aspect-video`.
- No picture: a compact placeholder 16:9 at the same size, text "No picture yet. Look now asks the camera for one."
- Old picture (from a clip older than 24 h): caption "Last clip, Mon 18 Sep 2023" with a `chip-warn` "Old".
- "Last 24 hours" with five zeros is replaced by the Today card. Quiet day wording: "Quiet. Last motion 3 days ago."
- Today counts link to `/activity?day=today` (bounded to the day), not to an unbounded Timeline filter (F6).
- "Worth a look" shows the last 7 days; empty: "Nothing worth a look this week."
- Page header description is removed on Overview (the cards say what they are).

### 4.2 Look now: shimmer and states

| State | Picture area | Caption | Button |
|---|---|---|---|
| Idle | The last picture | "Live picture 10:42 AM (3 min ago)" | "Look now" |
| Asking (≤ 30 s) | The old picture dimmed to 60% with a diagonal shimmer sweeping left to right (1.4 s, linear, infinite) and a small spinner in the corner | "Taking a picture… usually 5 to 10 seconds" with elapsed seconds | "Looking…" disabled, `aria-busy` |
| Arrived | Crossfade 200 ms to the new picture, then a 150 ms white flash at 20% opacity (shutter) | "Live picture, just now" | "Look now" |
| Failed | The old picture, normal | `snapshot_error` in `text-warn-text`, e.g. "The camera did not answer." | "Try again" |
| Slow (> 30 s) | Shimmer stops | "Still waiting for the camera. It may be asleep to save battery." | "Try again" |

- Reduced motion (`prefers-reduced-motion: reduce`, already honoured in `app.css`): no sweep and no flash; the dimmed
  picture with a static "Taking a picture" label.
- Screen readers: an `aria-live="polite"` line says "Taking a picture", then "New picture, 10:45 AM".
- Shimmer is one CSS utility `.shimmer` in `app.css`: a `linear-gradient(100deg, transparent 30%,
  rgb(255 255 255 / 0.08) 50%, transparent 70%)` at `background-size: 200% 100%` animated on
  `background-position`. The same utility is used by `Skeleton.svelte` instead of `animate-pulse`.
- Elapsed time needs `CameraOut.snapshot_requested_at` (section 6).

## 5. Components and states

### 5.1 Components

| Component | New or changed | Used by |
|---|---|---|
| `lib/components/overview/CameraTile.svelte` | New, from the tile in `routes/+page.svelte` | Overview |
| `lib/components/activity/DayStrip.svelte` | New. SVG lanes, marks, bands, tooltip, keyboard. Props: `start`, `end`, `lanes`, `marks`, `bands`, `compact` | Activity, Overview Today, Visit stay bar |
| `lib/components/activity/DayBars.svelte` | New. Stacked bars per day with legend and table toggle | Activity |
| `lib/components/activity/ClipRows.svelte` | New. Compact clip rows with folded quiet runs | Activity, Timeline |
| `lib/components/visit/VisitRow.svelte` | New. One visit row (thumb, who, times, state chip, actions), whole row links to the Visit page. Replaces the three copies in Visits, `SubjectVisits`, Overview | Visits, Overview, subject pay log |
| `lib/components/visit/VisitPictures.svelte` | New. Arrival and departure pictures | Visit page |
| `lib/components/visit/VisitClips.svelte` | New. The clips strip | Visit page |
| `lib/components/visit/VisitNotes.svelte` | New. Notes with autosave | Visit page |
| `lib/components/subject/SubjectHistory.svelte` | New. 8-week strip (uses `DayStrip` per day row) | Subject page |
| `lib/components/subject/SubjectPatterns.svelte` | New. Sentences plus visits-per-week bars | Subject page |
| `lib/components/subject/PayLog.svelte` | New, replaces `SubjectVisits.svelte` | Subject page |
| `VisitActions.svelte` | Changed: Mark paid secondary for from-history visits | All |
| `KnownMatch.svelte` | Changed: no visit fetch, no "The visit" button | Clip page |
| `ui/Skeleton.svelte` | Changed: shapes `strip`, `visit`, `tile`; uses `.shimmer` | All |
| `shell/StatusChips.svelte`, `+layout.svelte`, `navEntries.ts` | Changed: one-row mobile header, 5 tabs, header icons for Alerts and Setup, waiting chip → Setup | Shell |

Use the existing tokens only (`surface`, `surface-2`, `chip-*`, `btn`, `btn-sm`, `text-title`, `text-meta`, `fg-1..3`,
`accent`, `success`, `warn`, `danger`, radii). The four series colours of section 3.5 are added as
`--color-series-1..4` in `app.css`, named by slot, not by meaning.

### 5.2 States and wording

| Place | Loading | Empty | Error |
|---|---|---|---|
| Visit page | `Skeleton shape="visit"`: two 16:9 boxes, a bar, a row of five thumbs, all shimmering | Missing: "This visit is not here. It may have been deleted." + "Open visits" | `ErrorState` with Retry, message from the API |
| Visit clips strip | 5 shimmering thumbs | "No clips were kept for this visit." | Inline `ErrorState` |
| Visit notes | — | Placeholder "Anything to remember, like 'took the spare key'" | "Not saved: {reason}. Your text is still here." |
| Activity day | `Skeleton shape="strip"` | "Nothing on {day}. The camera saw no motion." + "‹ Previous day with clips" | `ErrorState` |
| Activity chart | Grey bars shimmering | "No clips in these 30 days." | `ErrorState` |
| Subject history | Grid with shimmering lanes | "No visits yet. A visit starts the next time {name} arrives." | `ErrorState` |
| Subject patterns | — | "Patterns show after 3 visits." | — |
| Pay log | `Skeleton shape="rows"` | "Nothing to pay for {name} yet." | `ErrorState` |
| Overview Today | Mini strip shimmering | "Quiet. Last motion {ago}." | Card-level `ErrorState` |
| Overview known lately | — | "Nobody you named has come yet." + "Name a car" → Known | — |
| Known, seen lately | Crops shimmering | Hidden | Hidden, logged |

Wording rules (roadmap section 5): plain words, the time a thing happened, one number per line at most, no model
names, no "%" on the main line.

## 6. API additions

All in the existing style: thin handlers in `ring_detector/api/*`, SQL only in `ring_detector/db/*`, response models in
`schemas.py`, mapping in `present.py`. The contract is regenerated in the same commit
(`ringd openapi > frontend/openapi.json && npm run gen:api`; `tests/unit/test_contract.py` checks it).

### 6.1 Endpoints and fields

| Change | Shape | Query and index |
|---|---|---|
| `GET /api/visits/{uuid}` (new) | `VisitDetail`: `VisitOut` + `notes: str`, `arrival_frame: UUID \| null`, `departure_frame: UUID \| null`, `clips: list[VisitClip]`, `previous: UUID \| null`, `next: UUID \| null` | Clips: one range query on the visit's camera, `occurred_at` between arrival −5 min and departure (or now) +5 min, capped at 200 (`clips_more: bool`), via `ix_events_occurred_at_id` (add `ix_events_camera_id_occurred_at` if the plan test shows a filter); `shows_subject` for all of them in one `EXISTS` over `ix_detections_subject_id_event_id`. Prev and next: two single-row keyset queries on `ix_visits_subject_id_arrived_at` |
| `VisitClip` | `uuid, occurred_at, category, headline_labels: dict, subjects: list[str], has_poster, duration_s, shows_subject: bool` | Names in one `subject_names` call for the list |
| `PATCH /api/visits/{uuid}` | Add `notes: str` (max 2000, stripped) | Migration `alembic/versions/0107_visit_notes.py`: `visits.notes text NOT NULL DEFAULT ''` |
| `GET /api/visits` | Add `to` (exclusive end) and `paid: bool \| null` (true: paid only); `VisitOut` gains `notes_preview` (first 80 chars) | Same keyset cursor; `paid=true` uses `ix_visits_arrived_at_id` with a filter, plan test |
| `GET /api/activity?day=YYYY-MM-DD` (new) | `DayActivity`: `day`, `starts_at`, `ends_at` (house time zone from `Settings.tz`, DST-correct), `marks: list[Mark]`, `marks_more: bool`, `visits: list[VisitSpan]`, `counts: dict[Category, int]`, `previous_day`, `next_day` (dates with clips, or null) | Marks: one range scan on `ix_events_occurred_at_id`, cap 500. Visits overlapping the day: `arrived_at < ends_at AND (departed_at IS NULL OR departed_at >= starts_at)` on `ix_visits_arrived_at_id`. Prev/next day: `max(occurred_at) < starts_at` and `min(occurred_at) >= ends_at`, index-only on the same index |
| `Mark` | `uuid, at, category, alert: bool, headline: str, subjects: list[str], has_poster, duration_s` | Headline built in `present.py` from the same rules as `lib/events.headline` (move the rule server-side once, use it in both) |
| `VisitSpan` | `uuid, subject, subject_uuid, arrived_at, departed_at, paid: bool` | — |
| `GET /api/activity/days?from&to` (new) | `list[DayCount]`: `day, counts: dict[Category,int], visits: int`; both dates needed, more than 92 days is 422 | One `GROUP BY date(occurred_at AT TIME ZONE tz), category` over `ix_events_occurred_at_id`; one for visits |
| `GET /api/subjects/{uuid}/stats?weeks=12` (new, 1 to 52) | `SubjectStats`: `per_week: list[{week_start, visits}]`, `usual_weekdays: list[int]`, `usual_arrival: "HH:MM" \| null`, `median_minutes: int \| null`, `per_month: list[{month, visits, paid_total, unpaid_total}]` | Two aggregate queries on `ix_visits_subject_id_arrived_at`; null fields under 3 visits |
| Subject history strip | Uses `GET /api/visits?subject&from&to` with `limit=100` (8 weeks of a cleaner fits; "Older" pages by cursor) | Existing index |
| `GET /api/subjects/{uuid}` | Add `visits_this_week: int` to `SubjectDetail` | Same `visit_totals` query, one more `FILTER` |
| `GET /api/events/{uuid}` | `EventDetail` adds `visits: list[VisitSpan]` (visits of subjects seen in the clip, going on at that time) and `previous`, `next` (same-day neighbours by `(occurred_at, id)`, non-pending) | One query for the visits joined on the clip's detected subject ids; two keyset single-row queries |
| `GET /api/overview` | Adds `known_lately: list[{subject, subject_uuid, last_visit: VisitSpan \| null, visits_this_week}]`, `today: {counts, marks (compact, cap 200), starts_at, ends_at}`; `notable` limited to the last 7 days; drops `last_24_hours` | `known_lately` in one query (`DISTINCT ON (subject_id) … ORDER BY subject_id, arrived_at DESC` on `ix_visits_subject_id_arrived_at`) plus the week counts grouped in one query. `notable` keeps `ix_events_notable` with a time bound |
| `CameraOut` | Adds `snapshot_requested_at: datetime \| null`, `last_motion_at: datetime \| null` | Already on the row / from `latest_pictures` |
| `GET /api/detections/unnamed?kind=vehicle&limit=12` (new) | `list[UnnamedSighting]`: `detection: UUID, event: UUID, at, label, times_seen` for vehicles or people not named, seen in the last 30 days, grouped by look-alike | Reuses `people.recent_vehicles` / `recent_faces` and the existing clustering; one query plus in-memory grouping, capped at 200 rows read |
| Pending clips | The waiting chip links to Setup, where `SystemOut.waiting` is explained with an ETA. No API change | — |

### 6.2 Paging and query rules

- Lists page by cursor: `cursor` is the last row's UUID, keyset on `(time DESC, id DESC)`, `limit` 1 to 100. Never
  `OFFSET`.
- Aggregates take a bounded window: a day (`/activity`), at most 92 days (`/activity/days`), at most 52 weeks
  (`/subjects/{uuid}/stats`). Outside the bound: 422 with a plain message.
- A day is its own page: `previous_day` and `next_day` are the cursor for Activity.
- No query per row: names come from `ev.subject_names` for a whole list; visit clip flags from one `EXISTS` query;
  `known_lately` in one query. A test counts statements (SQLAlchemy `before_cursor_execute`, as `plan()` in
  `tests/db/test_schema.py` already does) and fails if a list endpoint sends more than a fixed number.
- Every new query gets an entry in `QUERIES` in `tests/db/test_schema.py` with the index it must use.
- Times on the wire are UTC with offset; day boundaries are computed with `Settings.tz` on the server and returned,
  so the frontend never guesses DST.

## 7. Build lanes

Use the `lane-waves` skill. Each lane is one agent in its own worktree under `.claude/worktrees/`, light checks only
(ruff, mypy, `npm run check`, vitest for touched files, `pytest tests/unit`); the coordinator merges with `--no-ff`
and runs one test wave (DB tests, full vitest, build, browser check).

Order: A, then C, then B. Lane A merges first (the frontend types come from its contract). Lane C builds
`DayStrip`, which Lane B imports, so B starts once C is merged; B may start its visit list, clip page and shell work
while C runs and add the stay bar and history strip after C lands. The files are disjoint either way. Before Lane A,
rebuild the live API image so the web and API match (F3); that is an ops step for the coordinator, not a lane.

### Lane A: API (Sonnet, first)

Files: `ring_detector/api/{house.py,events.py,schemas.py,present.py}`, new `ring_detector/api/activity.py` (router,
registered in `api/app.py`), `ring_detector/db/{people.py,events.py}`, new `ring_detector/db/activity.py`,
`ring_detector/db/models.py` (`Visit.notes`), `alembic/versions/0107_visit_notes.py`, `tests/db/test_api.py`,
`tests/db/test_schema.py`, new `tests/unit/test_activity.py`, `frontend/openapi.json`,
`frontend/src/lib/api/types.ts` (generated only).

Steps:

1. Migration and model field `notes`; `VisitEdit.notes`.
2. `GET /api/visits/{uuid}` with clips, frames, prev/next; `to` and `paid` filters on the list.
3. `/api/activity` and `/api/activity/days`; day bounds from `Settings.tz`.
4. `/api/subjects/{uuid}/stats`; `visits_this_week`.
5. `EventDetail.visits`, `previous`, `next`.
6. Overview: `known_lately`, `today`, 7-day `notable`, drop `last_24_hours`; `CameraOut` fields.
7. `/api/detections/unnamed`.
8. Regenerate the contract and types.

Tests:

| Test | Proves |
|---|---|
| `tests/unit/test_activity.py` | Day bounds across both DST changes in the house zone; marks merge rule if server-side; headline rule matches the frontend cases |
| `tests/db/test_api.py` | Each new route: shape, 404, 422 for out-of-bound windows, cursor paging returns no duplicates across pages, visit clips window and `shows_subject`, prev/next ordering, notes round trip, overview `known_lately` and 7-day `notable` |
| `tests/db/test_schema.py` `QUERIES` | Each new query uses its index |
| Statement count test in `tests/db/test_api.py` | `/visits`, `/visits/{uuid}`, `/activity`, `/overview` send a fixed number of statements whatever the row count |
| Migration round trip (migration-safety skill) | 0107 upgrades a fresh DB and downgrades |
| `tests/unit/test_contract.py` | Contract regenerated |

### Lane B: visits, subject, clip, shell (Sonnet, third)

Files: new `frontend/src/routes/visits/[uuid]/+page.svelte`, `frontend/src/routes/visits/+page.svelte`,
`frontend/src/routes/known/**`, `frontend/src/routes/events/[uuid]/+page.svelte`,
new `frontend/src/lib/components/visit/*`, `frontend/src/lib/components/subject/*` (new `SubjectHistory`,
`SubjectPatterns`, `PayLog`; delete `SubjectVisits.svelte`), `SubjectCard.svelte`, `KnownMatch.svelte`,
`VisitActions.svelte`, `DetectionPanel.svelte`, `frontend/src/lib/known.ts`, new `frontend/src/lib/visit.ts`,
`frontend/src/lib/navEntries.ts`, `frontend/src/routes/+layout.svelte`, `frontend/src/lib/components/shell/*`, and
their `*.test.ts`.

Imports `DayStrip` from Lane C (props in section 5.1) for the stay bar and the history strip; it does not edit it.

Tests (vitest, logic only):

| File | Cases |
|---|---|
| `lib/visit.test.ts` | `visitState()` → here / to pay / paid / record from history; times sentence (seen leaving, last seen, still here, same-moment history visit); notes save debounce |
| `lib/known.test.ts` | `backTo()` and `currentEntry()` for clips opened from Visits, Visit page, Activity; match wording thresholds |
| `lib/patterns.test.ts` | Pattern sentences: under 3 visits → none; usual weekdays; arrival time rounding |

### Lane C: Overview, Activity, Timeline, charts (Sonnet, second)

Files: `frontend/src/routes/+page.svelte`, new `frontend/src/routes/activity/+page.svelte`,
`frontend/src/routes/timeline/+page.svelte`, new `frontend/src/lib/components/overview/*`,
new `frontend/src/lib/components/activity/*`, `frontend/src/lib/components/EventCard.svelte`,
`frontend/src/lib/components/ui/Skeleton.svelte`, `frontend/src/app.css` (`.shimmer`, `--color-series-1..4`),
new `frontend/src/lib/activity.ts`, `frontend/src/lib/events.ts`, and their `*.test.ts`.

Tests (vitest, logic only):

| File | Cases |
|---|---|
| `lib/activity.test.ts` | Time → x position inside the day's `starts_at`/`ends_at` (including a 23 h and a 25 h day); marks within 6 px merge with a count; quiet runs fold; lane order; keyboard next/previous mark |
| `lib/events.test.ts` | Folded quiet run label; day link |
| `lib/snapshot.test.ts` | Look now state machine: idle → asking → arrived / failed / slow at 30 s |

### Coordinator wave (after merging A, C, B)

1. `pytest -v` (unit and DB), `npm run check`, `npm run lint`, `npm test`, `npm run build`, `npm run unused`.
2. Rebuild the API and web images together; confirm `/api/openapi.json` lists `GET /api/subjects/{uuid}` and the new
   routes.
3. Browser check, read-only, at 390, 820 and 1440 px, with a copy of `.claude/tmp/web2/shot.mjs` (block every
   non-GET request; token read inside the script only). Pages: `/`, `/activity`, `/visits`, a visit, `/known`, a
   subject, `/timeline`, a clip. Check: no horizontal overflow; the Overview camera tile ≤ 480 px wide at 1440; the
   mobile header is one row; nothing hidden under the tab bar; every visit link opens `/visits/[uuid]`; no link to
   `#visit-`. Trigger the shimmer by mocking `snapshot_pending: true` in a routed GET response (no POST).
4. Run axe on each page (roadmap section 5, accessibility).
5. Recount the eight tasks against section 3.2 and record the numbers in the PR.

Standards that apply: database (keyset paging, index and plan test per query, no query per row, SQL in `db/`), API
(thin handlers, bounded windows, generated contract and types), Svelte (runes, `#lib` aliases, Prettier, `npm run
check` as a gate), testing (each new test seen failing first).
