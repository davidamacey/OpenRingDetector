# OpenRingDetector: product review and roadmap

Status: review and plan, 2026-12-22. Nothing here is built yet unless it says "today".
Read with: [v3_plan.md](v3_plan.md) (how it works), [summaries_plan.md](summaries_plan.md) (descriptions,
daily summary), [remote_push_plan.md](remote_push_plan.md) (alerts away from home), [research](../research/README.md).

The product watches one Ring camera at a rented cabin. The owner wants these things:

1. Know when the housekeeper arrives and leaves, so they pay her.
2. Hear about bears, snow and accidents.
3. Keep useful video, within reason, and not every guest unloading a car.
4. "Ring or Google Lens like" understanding of each clip.
5. Fast, light, professional and easy. The family can ask about the cabin in chat (Hearth, Open WebUI).

## 0. Summary

### The three biggest gaps

1. **The core loop is not proven, and the owner cannot see it work.** No live Ring account has been tested
   (README, "Status"). Teaching a car does not rebuild past visits (v3_plan, visit rules), so after the owner
   named the housekeeper on an old clip the Visits page stayed empty and no arrival alert came. The
   screenshots show it: Known says "Last visit: None yet" while the Timeline marks that clip "Known", and
   Visits says "No visits yet". There is no way to replay clips to test the arrival, departure and pay chain.
2. **Alerts do not reach the phone well.** Push away from home needs a VPN today (ntfy is plain `http` on the
   LAN). The alert goes out before the description, so the phone shows "Housekeeper arrived / Side, 6:33 PM"
   and nothing about what happened. There is no action on the alert: "Mark paid", "Not her", "Snooze".
   The leading products send a fast alert and then improve it with a description, and put actions on it.
3. **The app does not know the state of the house.** There are no modes (empty, guests, owner there), no
   guest stays and no zones. So it cannot tell "a stranger at an empty cabin" from "guests unloading", cannot
   say "is anyone there now" beyond named vehicles, and cannot give the turnover and end-of-stay facts a
   rental owner needs. No big product does this either; it is where this app can beat them.

Also large: every setting that matters (vision provider, alert channels, thresholds) lives in `.env` and needs
a restart. The owner asked to choose and test the provider in the web app.

**Top roadmap items, in order** (details in section 4)

| # | Item | Size |
|---|---|---|
| 1 | Replay and rebuild visits: run the visit rules over past clips, alerts held back, to prove the housekeeper loop | M |
| 2 | Push to the iPhone away from home (carry out `remote_push_plan.md`) | M |
| 3 | Better alerts: the description replaces the first alert, clear wording, "Open clip", actions where the phone shows them | M |
| 4 | Settings in the web app: vision provider (local, Claude, OpenAI) with a test button, alert channels, quiet hours | M |
| 5 | Daily brief: yesterday in three sentences, pushed in the morning, on Overview and in chat (`summaries_plan.md`) | M |
| 6 | Timeline and clip page polish: fold quiet clips, previous/next clip, one confidence word, no model ids, screenshot fixes | S |
| 7 | House state: Empty, Guests, Owner, set by hand, by a guest car or by the booking calendar; alerts depend on it | L |
| 8 | Cleaning confirmation and pay log: visit length, arrival and departure pictures, turnover check, CSV export | M |

## 1. What a top-tier product does, by user job

Every claim has its source link. "(excerpt)" means the research saw the claim only in a search excerpt and
did not open the page; check it before quoting it elsewhere.

### 1.1 Know what happened

| What they do | Who | Source |
|---|---|---|
| Alerts by type: person, vehicle, animal, package; known faces named in the alert | Google, Ring, Apple, Arlo, Wyze | [Google 9233159](https://support.google.com/googlehome/answer/9233159), [Ring Smart Alerts](https://ring.com/support/articles/9qnpt/setting-up-smart-alerts), [Apple cameras](https://support.apple.com/guide/iphone/set-up-security-cameras-iph7bc5df9d9/ios), [Arlo Secure features](https://blog.arlo.com/arlo-innovations/arlo-secure-home-security-features/), [Wyze plans](https://www.wyze.com/pages/service-plans) |
| AI text in the alert: Google adds a short description to the push; Ring writes Video Descriptions | Google, Ring | [Gemini for Home cameras](https://support.google.com/googlehome/answer/15542305), [Ring intelligent features](https://ring.com/support/articles/de7qi/intelligent-features) |
| Fast alert first, AI text second: Wyze sends two pushes; Frigate's blueprint replaces the same alert with a better picture | Wyze, Frigate | [Wyze descriptive alerts](https://support.wyze.com/hc/en-us/articles/32838578912411-Descriptive-Alerts-are-giving-me-too-many-notifications) (excerpt), [Frigate HA notifications](https://docs.frigate.video/guides/ha_notifications) |
| Fewer alerts: Ring groups similar alerts (Single Event Alert) and can alert only on unusual events; Apple groups notifications in iOS 27 | Ring, Apple | [Ring intelligent features](https://ring.com/support/articles/de7qi/intelligent-features), [Apple Intelligence cameras](https://support.apple.com/guide/iphone/apple-intelligence-home-cameras-bd2gjv2g9nx0/ios) |
| Rich alerts: animated preview (Ring), zoomed preview and snapshot by email (Google), live view in an expanded iOS alert (Home Assistant) | Ring, Google, HA | [Ring rich notifications](https://ring.com/support/articles/ko6mf/Understanding-Rich-Notifications), [Google 9210305](https://support.google.com/googlehome/answer/9210305), [HA dynamic content](https://companion.home-assistant.io/docs/notifications/dynamic-content) |
| Actions on the alert: siren, call a friend (Arlo); quick actions (Google, preview); about 10 actions on iOS (Home Assistant) | Arlo, Google, HA | [Arlo smart notifications](https://kb.arlo.com/000062927/What-are-Arlo-Smart-Notifications-and-how-do-I-set-them-up-Arlo-Secure-4-0) (excerpt), [Google home updates](https://blog.google/products-and-platforms/devices/google-nest/home-updates/), [HA actionable notifications](https://companion.home-assistant.io/docs/notifications/actionable-notifications) |
| A daily summary: Google's written Home Brief each evening; Ring's Daily Highlights video; Wyze Stories across cameras | Google, Ring, Wyze | [Gemini for Home cameras](https://support.google.com/googlehome/answer/15542305), [Ring intelligent features](https://ring.com/support/articles/de7qi/intelligent-features), [Wyze plans](https://www.wyze.com/pages/service-plans) |

### 1.2 Find something

| What they do | Who | Source |
|---|---|---|
| Search the history in a sentence ("garage door opening", "dog in yard") | Google Ask Home, Ring Video Search, Wyze AI Video Search, Apple (iOS 27), Eufy | [Gemini for Home cameras](https://support.google.com/googlehome/answer/15542305), [Ring intelligent features](https://ring.com/support/articles/de7qi/intelligent-features), [Wyze AI Video Search](https://support.wyze.com/hc/en-us/articles/32577759051547-What-is-AI-Video-Search) (excerpt), [Apple Intelligence cameras](https://support.apple.com/guide/iphone/apple-intelligence-home-cameras-bd2gjv2g9nx0/ios), [Eufy security hub](https://www.eufy.com/security-hub) |
| Local semantic search by text and "Find similar", on the owner's machine | Frigate | [Frigate semantic search](https://docs.frigate.video/configuration/semantic_search) |
| Answers about the house, such as "Is my car in the driveway?" | Google (US, 2026) | [Google 15962877](https://support.google.com/googlehome/answer/15962877) |
| A scrubbable timeline with event-type marks, filters by device and type, an event summary; interval stills between events (Snapshot Capture) | Ring, Google, Apple | [Ring Event History](https://ring.com/support/articles/16fks/Using-Event-History-Timeline), [Ring Snapshot Capture](https://ring.com/support/articles/yq913/Timeline-Security-Snapshots-Using-Snapshot-Capture), [Google zones and timeline](https://support.google.com/googlehome/answer/9207697) |
| Review split into Alerts, Detections and Motion | Frigate | [Frigate review](https://docs.frigate.video/usage/review) |

### 1.3 Trust it

| What they do | Who | Source |
|---|---|---|
| Activity zones (Google 4, Ring 3, Arlo 3 to 5), privacy zones blanked in recordings (Ring 2), required zones that gate alerts (Frigate) | Google, Ring, Arlo, Frigate | [Google 9207697](https://support.google.com/googlehome/answer/9207697), [Ring motion zones](https://ring.com/support/articles/85pqb/Using-Camera-Motion-Zones), [Ring privacy zones](https://ring.com/support/articles/g4e2w/using-privacy-features-in-the-ring-app), [Arlo zones](https://www.arlo.com/en_gb/support/faq/1001908/What-are-activity-zones-and-how-do-I-create-them) (excerpt), [Frigate zones](https://docs.frigate.video/configuration/zones) |
| Object filters by score, size, shape and masks | Frigate | [Frigate object filters](https://docs.frigate.video/configuration/object_filters) |
| Analysis on the home hub; clips and face data end-to-end encrypted | Apple | [Apple camera security](https://support.apple.com/guide/security/camera-security-sec525461d19/web) |
| Local AI on a hub with no monthly fee | Eufy | [Eufy HomeBase 3](https://www.eufy.com/products/t80301d1) |
| Faces off by default, a warning about mistakes, region exclusions | Ring, Google, Frigate | [Ring Familiar Faces](https://ring.com/support/articles/z3yhg/familiar-faces), [Google 9233159](https://support.google.com/googlehome/answer/9233159), [Frigate faces](https://docs.frigate.video/configuration/face_recognition) |

### 1.4 Set up and teach

| What they do | Who | Source |
|---|---|---|
| Name an unknown face once; the library is shared by every camera in the home | Google | [Google 9268625](https://support.google.com/googlehome/answer/9268625) |
| Faces come from people already tagged in Photos | Apple | [Apple cameras](https://support.apple.com/guide/iphone/set-up-security-cameras-iph7bc5df9d9/ios) |
| Known plates with wildcards and fuzzy matching | Frigate | [Frigate LPR](https://docs.frigate.video/configuration/license_plate_recognition) |
| Users correct wrong descriptions | Ring | [MakeUseOf on Ring alerts](https://www.makeuseof.com/ring-detailed-alerts-ai/) |

### 1.5 Share with family

| What they do | Who | Source |
|---|---|---|
| Each household member chooses their own face alerts | Google | [Google 9268625](https://support.google.com/googlehome/answer/9268625) |
| Notifications depend on time and on whether people are home | Apple | [Apple cameras](https://support.apple.com/guide/iphone/set-up-security-cameras-iph7bc5df9d9/ios) |
| Presence from phones and the router | Home Assistant | [HA person](https://www.home-assistant.io/integrations/person/) |

### 1.6 Handle the house

| What they do | Who | Source |
|---|---|---|
| Modes (Disarmed, Home, Away) decide per camera whether it records and alerts | Ring | [Ring Modes](https://ring.com/support/articles/p0klz/Controlling-Your-Ring-Devices-with-Modes) |
| Nothing found for rental stays, turnovers or paying a cleaner in any of these products | all | (searched; none) |

### 1.7 What users praise and complain about

| Praise | Source |
|---|---|
| A description makes the alert clear without opening the clip | [MakeUseOf on Ring](https://www.makeuseof.com/ring-detailed-alerts-ai/), [Wyze forum](https://forums.wyze.com/t/wyze-cam-unlimited-pro-issues-and-experience-so-far/321873) |
| Gemini alerts are more specific than "person detected" and tell wildlife from threats | [TechBuzz](https://www.techbuzz.ai/articles/google-s-gemini-home-ai-gets-creepy-watching-families) |
| Local analysis and privacy (Apple), no fee (Eufy), free and local (Frigate) | [How-To Geek](https://www.howtogeek.com/873252/why-you-should-use-apple-homekit-secure-video/), [TechRadar](https://www.techradar.com/seasonal-sales/the-top-5-subscription-free-home-security-cameras-tested-and-recommended-by-home-tech-experts) (excerpt), [Frigate discussion 14654](https://github.com/blakeblackshear/frigate/discussions/14654) |
| Semantic search and AI vehicle descriptions are useful | [Frigate discussion 14654](https://github.com/blakeblackshear/frigate/discussions/14654) |

| Complaint | Source | Lesson for this app |
|---|---|---|
| AI summaries invent events; a dog called a deer; a raccoon called a cat | [TechBuzz](https://www.techbuzz.ai/articles/google-s-gemini-home-ai-gets-creepy-watching-families), [Digital Trends](https://www.digitaltrends.com/home/googles-new-home-ai-keeps-seeing-things-literally/), [MakeUseOf](https://www.makeuseof.com/ring-detailed-alerts-ai/) | Facts by code, words by the model; always one tap to the clip |
| Frigate's default descriptions over-guess intent such as theft | [Frigate discussion 14654](https://github.com/blakeblackshear/frigate/discussions/14654) | The prompt says what was seen, not why |
| Faces confused or missed, especially far away | [9to5Google](https://9to5google.com/2026/05/06/google-home-nest-cam-familiar-faces-improvements/), [Eufy community](https://community.eufy.com/t/face-recognition-inaccuracy-every-new-visitor-misidentified/5632296), [Wyze forum](https://forums.wyze.com/t/status-of-friendly-faces/280406?page=2), [Frigate discussion 19652](https://github.com/blakeblackshear/frigate/discussions/19652) | Confirm and correct steps; vehicles over faces at a cabin |
| "Ignore known faces" fails because the alert leaves before recognition ends | [Eufy community](https://community.eufy.com/t/hb3-ignore-notifications-feature-not-working-for-recognized-faces-people/3752640) | This app already waits for the clip; keep matching before the alert |
| Descriptions arrive late, or ignore the type filters | [Wyze forum 341165](https://forums.wyze.com/t/descriptive-alert-issues/341165), [Wyze forum 321873](https://forums.wyze.com/t/wyze-cam-unlimited-pro-issues-and-experience-so-far/321873) | Update the first alert; never a second loud alert |
| Notification and live-view delay | [Ring community](https://community.ring.com/conversations/ring-video-doorbells/ring-doorbell-and-camera-delays/663600a3168e5500c478b424) | Say in the alert when it happened, not when it was sent |
| Paywalls and price rises; AI only in top tiers | [Ring plans](https://ring.com/plans), [Arlo plans](https://ca.arlo.com/en-ca/arlosecure.html), [Wyze forum 343772](https://forums.wyze.com/t/wyze-50-price-increase-for-cam-plus/343772), [Apple 108047](https://support.apple.com/en-us/108047) | Local and free is the pitch; still needs Ring's own recording plan |
| Outages lose alerts and clips | [9to5Mac](https://9to5mac.com/2026/03/18/homekit-secure-video-hits-24-hour-outage-as-downtime-continues/) | Health alerts (X5); history backstop exists |
| "Local" claims that were not true: Eufy sent thumbnails to the cloud and lacked end-to-end encryption | [MacRumors 2022](https://www.macrumors.com/2022/11/29/eufy-camera-cloud-uploads-no-user-consent), [MacRumors 2023](https://www.macrumors.com/2023/01/31/anker-eufy-camera-security) | State exactly what leaves the house: ntfy.sh wake-ups, cloud model calls |
| Self-hosted tools need config files and hardware; Home Assistant blueprints confuse | [PromptQuorum on Frigate](https://www.promptquorum.com/power-local-llm/frigate-review), [HA community](https://community.home-assistant.io/t/llm-vision-let-home-assistant-see/729241?page=30) | Settings in the web app (N4) |
| On iOS, alerts with no action dropped their picture in one Home Assistant release | [HA iOS issue 5988](https://github.com/home-assistant/iOS/issues/5988) | Test pictures and actions on a real iPhone |

### 1.8 Patterns

- Type alerts, zones, a timeline and named faces are the baseline.
- Descriptions and search in sentences are the new standard, sold in the top paid tiers.
- The trend is fewer, better alerts: grouping, unusual-only, a fast alert later improved.
- The weak point is trust: wrong labels, invented summaries, faces mixed up. Showing the clip and taking
  corrections is what keeps users.
- Privacy and no subscription are real selling points, and "local" claims get checked.
- Nobody serves the rental host: stays, turnovers, cleaners and vendors.

On iPhone, ntfy's docs do not say whether action buttons or inline pictures work
([ntfy publishing](https://docs.ntfy.sh/publish/)); the Home Assistant ntfy page says some, such as action
buttons, may not be available on iOS ([HA ntfy](https://www.home-assistant.io/actions/ntfy.publish/)). This has
to be tested on the owner's phone.

## 2. OpenRingDetector against that bar

Each row: what the best products do (section 1), what this app does today (file or page), the gap, and why the
user cares.

### 2.1 Know what happened

| Topic | Best products | Here today | Gap | User value |
|---|---|---|---|---|
| Alerts worth having | Person, vehicle, animal, package types; activity zones; known faces and cars | Watches: bear (with a CLIP second check), snow (on change of state), accident (vision model), doorbell; deer and person off (`services/pipeline.py`, Alerts page). Arrival and departure per named vehicle (Known page). Cooldown per watch; alerts older than 3 h are dropped | No zones, no "unknown vehicle at an empty cabin", no rule that depends on whether guests are there | Fewer, truer alerts; each buzz is worth reading |
| Rich alert | Picture in the alert; AI text in or after the alert; actions such as siren, call a friend, snooze | ntfy with a picture, an "Open" link and the payment link (`services/notify.py`); email with the picture. The description is written after the alert and never sent | No description in the alert; no "Mark paid", "Not her", "Snooze"; on iPhone the ntfy app's support for pictures and actions is unclear (section 1) | Know what happened from the lock screen, act in one tap |
| Summary | Google's daily Home Brief; Wyze Stories across cameras | `DIGEST_HOUR` sends counts: "12 clips in 24 hours, 2 wildlife. 1 visit to pay" (`pipeline.digest`). The `summaries` table and its queries exist (`db/summaries.py`); nothing writes them yet | No written day, no summary per visit | One message a day replaces scrolling |

### 2.2 Find something

| Topic | Best products | Here today | Gap | User value |
|---|---|---|---|---|
| Search in words | Ring and Google search by sentence; Wyze AI Video Search; Frigate semantic search with "Find similar" | Timeline search: words matched to pictures with CLIP, plus labels, names, alerts and an exact phrase in descriptions (`api/events.py`, `q`). "Find similar" on a selected box (clip page) | Descriptions are not searched as text; pictures that only "look like" the words are mixed in (the chat tool separates them, the web page does not) | "Red truck Tuesday" finds it first time |
| By vehicle or person | Filter by familiar face, by type | Filter by named vehicle ("Clips" on a Known card) and by category chips (Timeline) | Good. No list of unknown vehicles seen more than once | See every visit of one car |
| Timeline | A day bar to scrub, events as marks, quick play | Cards grouped by day, newest first; an "Up to" date picker; a video player on the clip page while the clip is stored | No day bar; "Nothing new / Motion only" cards fill the page; no previous/next on the clip page | Skim a day in seconds |

### 2.3 Trust it

| Topic | Best products | Here today | Gap | User value |
|---|---|---|---|---|
| Few false alarms | Zones, required zones, size and score filters, cooldowns, timed mute | Bear second check; snow only on change; a vehicle match needs one frame at 0.6 and a similarity floor of 0.70 (`vision/subjects.py`) | Measured margin is thin: the closest other vehicle scored 0.68 against the 0.70 floor (README, "Status"). No zone to ignore the road. No "wrong alert" button | Alerts the owner does not learn to ignore |
| Privacy | Apple: analysis on the home hub, end-to-end encrypted video. Eufy lost trust over cloud thumbnails | Runs on the owner's server; a cloud model only when a key is set; the README says what goes to Anthropic | The provider is chosen in `.env`; the app does not show what leaves the house where the choice is made. With faces on, a vector is kept for every clear face (README) | The owner, and guests, can trust it |
| Reliability and health | Offline and battery alerts, status in the app | Setup checklist (`services/status.py`), "Watching" chip, Ring history read every 5 min as a backstop, a trouble alert when Ring signs out or has been unreachable for 6 h (`worker.py`), battery on Overview | No low battery alert; no "no events for N days" at an empty cabin; the chip does not say when the last event came; never run against a live Ring account | An empty cabin is still watched; silence means quiet, not broken |

### 2.4 Set it up and teach it

| Topic | Best products | Here today | Gap | User value |
|---|---|---|---|---|
| Onboarding | Guided setup in the phone app, good defaults | README with 8 steps, `.env` editing, Ring sign-in in the web app, Setup checklist | Provider, alert channels and thresholds need `.env` and a restart; no first-run path in the app | A family member could set it up |
| Zones | Draw activity zones on the picture | None | No zones, no "parking spot" area for visits | Ignore the road; know a car is parked, not passing |
| Naming and feedback | Familiar faces ask "who is this?"; Apple uses the Photos library; users complain when there is no confirm/correct step (Eufy) | Select a box, "Name this vehicle", "Correct", "Not Housekeeper", "A new vehicle", advice to add a night example (clip page, `services/teach.py`) | Nothing asks the owner to confirm borderline matches; a Known card says "1 example" with no nudge to add more | The match gets surer every week |

### 2.5 Share with family

| Topic | Best products | Here today | Gap | User value |
|---|---|---|---|---|
| Roles | Household members with owner or viewer rights; each sets their own alerts | One `API_TOKEN` for everything, one `READ_TOKEN` for Open WebUI (`docs/security.md`); one ntfy topic for all | No person accounts, no per-person alerts | The spouse gets bears, the owner gets pay reminders |
| Chat | Google "Ask Home" in Gemini | Read-only Open WebUI tool: `house_status`, `find_events`, `show_event`, `list_visits`, `show_camera`, with linked citations (`integrations/openwebui/`) | Ahead of most products. It does not read summaries, stays or pay logs yet | The family asks "did anyone come today?" in Hearth |

### 2.6 Handle the house

| Topic | Best products | Here today | Gap | User value |
|---|---|---|---|---|
| Modes | Ring Modes (Disarmed, Home, Away); home and away in Google and Arlo | None | Every rule is always on | Person alerts only when the cabin should be empty |
| Rentals | Nothing for stays or cleaners | Visits with a pay amount; a reminder every 24 h until "Mark paid" (Visits page, `services/visits.py`) | No guest stay, no turnover check, no pay log export | The one thing no big product does |

## 3. Ideas for a rental cabin that big products do not do

| Idea | What the owner gets | How, with what exists |
|---|---|---|
| Guest stay detection | "Guests arrived 4:12 PM, 2 cars." and "Guests left 10:40 AM." | An unknown car parked over 1 h opens a stay; the parked cars gone at the morning check close it. Optional: the listing's iCal link sets the expected dates; Airbnb exports one ([Airbnb help 99](https://www.airbnb.com/help/article/99)) |
| Turnover check | "Checkout 10 AM. The cleaner has not come. Next guests 4 PM." | Stay end, next booking and the housekeeper's visits. One alert at a set hour before the next check-in |
| Cleaning confirmation and pay log | Each clean: arrived, left, how long, a picture at arrival and at departure, paid or not; a CSV for the books | Visits and payments exist; add the two pictures and an export |
| "Is anyone there now?" | One line on Overview and in chat: "Empty since Sunday 10:40 AM" or "Guests, 2 cars, since Friday" | Open visits, open stay, last motion, and "Look now" (a fresh snapshot, exists) |
| Vendors | Snow plough, propane, trash, pest control logged and paid if wanted | Each is a named vehicle with its own pay rule; the plough visit also says "drive cleared" |
| Wildlife log | Bears and deer by month, the best picture of each, kept for good | The wildlife category exists; add a log page and a "best of" keep rule |
| Snow and road for guests | A morning picture and one line, "Snow on the drive at 7 AM, not ploughed yet", to forward to arriving guests | The snow watch exists; add "Look now" at a set hour while snow is on, and a share link to one picture |
| End-of-stay report | Arrival, departure, cars, anything that set off an alert, the cleaning after | From the stay, visits and alerts; facts by code, worded by the model if one is on |
| Empty-house watch | With no stay open: person and unknown-car alerts on, urgent at night | Depends on house state |
| Guest privacy by default | During a stay: no person alerts, routine clips kept 3 days, faces off | Depends on house state. Airbnb bans indoor cameras and requires exterior cameras to be disclosed ([Airbnb help 3061](https://www.airbnb.com/help/article/3061), [Airbnb news](https://news.airbnb.com/an-update-on-our-policy-on-security-cameras)); Setup can show that reminder |
| Camera health at an empty cabin | "Battery 15%." "No motion for 4 days: is the camera on?" | Battery is read today; add the alerts |

Left out on purpose: counting guests or judging behaviour (parties, occupancy limits). It is a privacy trap, the
camera sees one side of the house, and night detection is not accurate enough.

## 4. Roadmap

Rules for every item: light models on the CPU; local first; a cloud model only when the owner switches it on;
no continuous video (Ring clips only); a public repo (no addresses, domains or tokens in code or docs); a test
that fails before the change; API types generated from the OpenAPI contract; SQL only in `db/`; cursor paging;
`npm run check` and `npm run build`; a browser check at 390, 820 and 1440 px.

### Now (next 1-2 weeks of agent work)

| # | Item | User value | Size | Touches | Depends on | How we test |
|---|---|---|---|---|---|---|
| N1 | **Replay and rebuild visits.** `import --replay` runs clips in time order through the visit rules with alerts held back. A "Rebuild visits" button on a Known card does the same for that vehicle over the last N days. Rebuilt visits are marked as rebuilt | See today, on old clips, that the housekeeper loop works | M | worker, `services/visits.py`, `db/`, Known and Visits pages, API | none | Table tests for replay order and held alerts; a database test that teach-then-rebuild gives one visit with arrival and departure; browser check of Visits |
| N2 | **Push to the iPhone away from home.** Carry out `remote_push_plan.md`: one Cloudflare Tunnel and one ntfy with auth for the house, ntfy.sh only for the wake-up | Alerts with pictures on cellular, no VPN | M | compose overlay, `.env.example`, Setup checklist | the owner's domain on Cloudflare; owner steps in that plan | The plan's checks; "Send a test" arrives on cellular with the picture; Setup warns on `http` |
| N3 | **Better alerts.** Titles say who or what and where ("Bear at Side"); the body says what was seen; "Open clip" deep link; the description replaces the alert when ready (ntfy sequence id, `summaries_plan.md` decision 5); "Mark paid" and "Snooze 1 h" as ntfy `http` actions with a signed one-use link | Know what happened and act from the lock screen | M | `services/notify.py`, `services/pipeline.py`, a small signed-action route in `api/` | N2 for links that work away from home | Unit tests for wording and action headers; signed links expire and work once; test on a real iPhone and record what shows, because iOS support for ntfy actions and inline pictures is not documented |
| N4 | **Settings in the web app.** Vision provider order (local, Claude, OpenAI) with "Test" (one stored frame, shows the answer and the time taken) and a line on what each sends out of the house; alert channels with "Send a test"; quiet hours. Stored in the database. Keys stay in `.env` and show only as "set" | Choose and check the model without editing files or restarting | M | `api/settings.py`, `db/` (migration), a Settings page, `services/describe.py` reads the stored order | none | API tests: the read token cannot change it, a key is never returned; describe test with a stand-in server; browser check |
| N5 | **Daily brief.** Build `summaries_plan.md`: facts by code, three sentences by the model if one is on; pushed at `DIGEST_HOUR`; a card on Overview; `house_status` in chat reads it | One morning message instead of scrolling | M | worker, `pipeline.digest`, `db/summaries.py`, Overview, chat tool | N4 helps, not required | The plan's tests: facts with no model, text with a stand-in, a stopped model waits |
| N6 | **Timeline and clip page polish.** Fold runs of quiet clips into one row ("5 quiet clips, 10:02 to 11:40"); previous/next on the clip page; one confidence word ("sure", "likely") instead of "94% sure" and "93% alike"; no internal model names; the Overview picture says how old it is; the fixes in section 5 | It reads like a product | S | frontend only | none | Component tests for folding and wording; the design-rule scan test; screenshots at 3 widths |

### Next (after Now, about a month)

| # | Item | User value | Size | Touches | Depends on | How we test |
|---|---|---|---|---|---|---|
| X1 | **House state and stays.** Empty, Guests, Owner. Set by hand, by an unknown car parked over 1 h, or from the iCal link. Alerts and retention depend on it | The right alerts at an empty cabin, quiet during a stay | L | `db/` (stays, migration), a pure stay-rules function in `services/`, Overview, Alerts, chat tool | N1 | Table tests like the visit rules; iCal parsing with a fixture; replay of real clips |
| X2 | **Cleaning confirmation and pay log.** Arrival and departure pictures, visit length, paid date, CSV export, turnover alert | Pay the right amount and keep a record | M | Visits page, `db/`, API | X1 for the turnover alert | Database tests; CSV golden file; browser check |
| X3 | **Zones.** Draw areas on the camera picture: "ignore" (the road) and "parking" (where visits count) | Fewer false alarms; parked versus passing | M | clip page or Setup, `db/`, a detection filter in `services/analysis.py` | none | Unit tests for point-in-polygon; replay before and after on the same clips |
| X4 | **"Is this the housekeeper?" review.** Matches between the floor and "sure" go to a short queue on Known; one tap adds a positive or negative example | The match gets surer every week | M | `services/teach.py`, Known page, API | none | A confirmed example moves the score; margin measured before and after on stored clips |
| X5 | **Health alerts.** Low battery; no events for N days while empty; clip downloads failing. Ring sign-in lost already exists | Silence means quiet, not broken | S | worker, `pipeline.trouble` | X1 for "while empty" | Unit tests with a fake clock |
| X6 | **Family roles and routing.** Named users with owner or viewer rights; each picks alert kinds and a topic | Each person gets their own alerts | M | `api/auth.py`, `db/`, Settings | N2, N4 | Auth tests per role; update `docs/security.md` |
| X7 | **Chat tool v2.** Reads the brief, stays, pay log and wildlife log; answers "is anyone there now" in one line | Real answers in Hearth | S | `integrations/openwebui/` | N5, X1, X2 | Tool tests against a stand-in API; one chat by hand |
| X8 | **Wildlife log and snow report.** Bears and deer by month with the best pictures; a morning snow picture while snow is on | A record worth keeping; a note for guests | S | frontend, keep rule in `services/pipeline.py` | none | Component tests; replay of the public-photo clips |

### Later

| # | Item | User value | Size | Notes |
|---|---|---|---|---|
| L1 | Search descriptions as text (Postgres full text), then by meaning (a small sentence embedding in pgvector) | "Someone carrying a ladder" finds it | M | Needs descriptions on most clips (N4, N5) |
| L2 | End-of-stay report | One message per stay for the records | M | X1, X2, N5 |
| L3 | Light theme that follows the phone | Readable in daylight | S | Dark only today (`app.css`, `color-scheme: dark`) |
| L4 | Web Push from the installed web app as a second channel | Native-looking alerts with no ntfy app | M | iOS 16.4 and later, Home Screen apps only ([WebKit](https://webkit.org/blog/13878/web-push-for-web-apps-on-ios-and-ipados/)); Frigate does the same and needs HTTPS ([Frigate notifications](https://docs.frigate.video/configuration/notifications)); actions reported not to work on iOS ([Apple forum](https://developer.apple.com/forums/thread/726793)) |
| L5 | A "fast" detector option (YOLO26n) and a measured GPU run of the whole stack | A lighter box, same results | S | `docs/research/detection-and-plates.md`; Cactus Mirage rejected for now (`docs/research/mirage.md`) |
| L6 | Faces with weights whose licence allows this use | Name family members without research-only weights | M | InsightFace weights are non-commercial (README) |
| L7 | Plates, only with a second camera that sees plates at bumper height | A plate settles which car | S | `docs/research/detection-and-plates.md`, "When to revisit" |
| L8 | More cameras and a second property | Same product, more places | L | The camera table exists; the UI assumes one camera |

```text
N1 replay   ──► X1 house state ──► X2 pay log ──► L2 end-of-stay
N2 push     ──► N3 alerts ──► X6 roles
N4 settings ──► N5 brief ──► X7 chat v2
```

## 5. Design bar

What Google Home and Apple Home do well, as rules for this app, and where the screenshots of 2026-12-22 fall
short (all pages at 390, 820 and 1440 px).

| Quality | The bar | Where the app falls short |
|---|---|---|
| Speed | Overview paints in under 1 s; small pictures first; nothing waits on the model | Fine on the LAN. Quiet clips cost scrolling on Timeline |
| Clarity | One idea per card, plain words, one number at most | The clip page shows "Car, 94% sure" and "93% alike" side by side. The local model's internal name shows on Alerts, Setup and the clip page ("Written by ...") |
| Freshness | Every picture says how old it is | Overview's large picture is a clip from 2023 under "No live picture yet". Say "Last clip, 18 Sep 2023" or show a placeholder until "Look now" |
| Empty states | Say why it is empty and the one next step | Good on Visits and Alerts. Visits does not offer to rebuild visits after naming a car (N1). "Last 24 hours" shows five zeros; say "Quiet. Last motion 3 days ago." |
| Alert wording | Title: who or what, and where. Body: what they did. No jargon | Titles are good ("Housekeeper arrived"). Bodies are only "Side, 6:33 PM"; descriptions never reach the phone (N3) |
| Teaching | Ask, do not wait to be told; confirm in one tap | "Correct" and "Not Housekeeper" exist but only when the owner opens a clip (X4) |
| Accessibility | 44 px touch targets, visible focus, labels on icon buttons, contrast 4.5:1, reduced motion | Reduced motion is honoured (`app.css`). Category badges, "Kept" and the date field are small on desktop; grey secondary text on near-black looks low in contrast. Run an automated audit (axe) per page |
| Mobile first | Bottom tabs, one column, actions in thumb reach, nothing hidden by the tab bar | Bottom tabs exist. On the clip page "Keep" sits above the picture; the tab bar covers part of a card while scrolling; give the page bottom padding equal to the bar |
| Dark and light | Both, following the system | Dark only. The desktop sidebar background stops at the first screen height on long pages (Timeline, Alerts) |
| Motion | Short and purposeful: a new clip slides in, a sheet rises | Little motion, which is fine. Add a gentle arrival for a new clip on Overview and Timeline |
| Trust cues | Say what leaves the house next to the switch that sends it | Only in the README (N4) |

## 6. Sources

Product sources are linked where they are used in section 1. Checked on 2026-12-22. Pages marked "(excerpt)"
were seen only in search results. Not reachable: arlo.com (US), Reddit, The Verge, CNET, PCMag. Prices change
often; none is quoted here.

Other sources:
[Airbnb help 99, calendar sync](https://www.airbnb.com/help/article/99),
[Airbnb help 3061, cameras](https://www.airbnb.com/help/article/3061),
[Airbnb news, camera policy](https://news.airbnb.com/an-update-on-our-policy-on-security-cameras),
[ntfy publishing](https://docs.ntfy.sh/publish/),
[HA ntfy publish](https://www.home-assistant.io/actions/ntfy.publish/),
[WebKit, Web Push for Web Apps on iOS](https://webkit.org/blog/13878/web-push-for-web-apps-on-ios-and-ipados/),
[Apple developer forum, web push actions](https://developer.apple.com/forums/thread/726793),
[Frigate notifications](https://docs.frigate.video/configuration/notifications).

Not verified: whether Apple's camera notifications carry a snapshot (no official page found); Arlo's current
US tiers; the accuracy of Apple's new descriptions.
