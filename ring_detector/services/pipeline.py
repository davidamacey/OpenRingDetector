"""What happens to an event: store the analysis, move visits along, queue the alerts."""

from __future__ import annotations

import logging
from collections.abc import Collection
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Any

import cv2
import numpy as np
from sqlalchemy.orm import Session

from ring_detector.config import Settings
from ring_detector.db import alerts, people, summaries, users
from ring_detector.db import events as ev
from ring_detector.db.models import Detection, Event, Frame, Stay, Subject, Visit, Watch
from ring_detector.services import describe as desc
from ring_detector.services import (
    describers,
    past_visits,
    routing,
    stay_report,
    summarize,
    wildlife,
    wording,
)
from ring_detector.services.analysis import WILD, Analysis
from ring_detector.services.days import clock_time, now
from ring_detector.services.storage import Archive
from ring_detector.services.timing import rounded
from ring_detector.services.visits import Decision, Look, OpenVisit, Rules, decide, timed_out
from ring_detector.vision.clip import TextEncoder, softmax_first
from ring_detector.vision.frames import contact_sheet, encode_jpeg

log = logging.getLogger(__name__)

IMPORTANT = {"incident", "wildlife", "known"}
REPLACEABLE = timedelta(minutes=30)  # an older alert has been read
LATE_INCIDENT = timedelta(hours=48)  # an accident found this late is still told
FRAME_WIDTH = 1280
SCENE_CONTRAST = [
    "a photo of a porch and a driveway",
    "a photo of a driveway at night",
    "a photo of parked cars",
]
THING_CONTRAST = [
    *SCENE_CONTRAST,
    "a photo of a person",
    "a photo of a car",
    "a photo of a tree",
    "a photo of an animal",
]
TAGS = {"bear": "bear", "deer": "deer", "raccoon": "raccoon", "person": "bust_in_silhouette"}


def categorize(
    labels: dict[str, int], known: bool, vehicle_moved: bool, incident: str | None
) -> str:
    if incident in ("possible", "likely"):
        return "incident"
    if set(labels) & WILD:
        return "wildlife"
    if known:
        return "known"
    if "person" in labels:
        return "person"
    if vehicle_moved:
        return "vehicle"
    if set(labels) & {"dog", "cat", "bird", "squirrel"}:
        return "animal"
    return "quiet"


def scene_score(vectors: np.ndarray, texts: np.ndarray) -> float:
    """A state of the place shows in most frames, so take the median."""
    return float(np.median([softmax_first(v, texts) for v in vectors]))


def thing_score(vectors: np.ndarray, texts: np.ndarray) -> float:
    return max((softmax_first(v, texts) for v in vectors), default=0.0)


def watch_texts(watch: Watch, text: TextEncoder) -> np.ndarray:
    default = SCENE_CONTRAST if watch.kind == "scene" else THING_CONTRAST
    return text.encode([watch.prompt, *(watch.contrast or default)])


def span(delta: timedelta) -> str:
    minutes = max(0, int(delta.total_seconds() // 60))
    hours, minutes = divmod(minutes, 60)
    if not hours:
        return f"{minutes} min"
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


class Pipeline:
    def __init__(self, settings: Settings, archive: Archive) -> None:
        self._settings = settings
        self._archive = archive

    # --- One analysed event ---

    def record(self, db: Session, event: Event, analysis: Analysis, text: TextEncoder) -> None:
        self._store(db, event, analysis)
        self._visits(db, event, analysis)
        fired = self._watches(db, event, analysis, text)
        event.important = event.important or fired or event.category in IMPORTANT
        event.status, event.error = "done", None
        event.attempts, event.next_try_at = 0, now()  # now they count descriptions
        # An old clip in which nobody came is not worth the vision model's time.
        worth = (
            analysis.anyone
            or self._settings.backfill_describe_quiet
            or not self._stale(event.occurred_at)
        )
        can_describe = worth and bool(describers.ready(db, self._settings))
        event.describe_status = "pending" if can_describe else "none"
        summaries.reopen(db, event.occurred_at)

    def _store(self, db: Session, event: Event, analysis: Analysis) -> None:
        event.duration_s = analysis.duration_s
        s = self._settings
        event.processing = {
            "stages_ms": rounded(analysis.stages_ms),
            "plates_tried": analysis.plates_tried,
            "thresholds": {
                "detector": s.detector_threshold,
                "vehicle": s.vehicle_threshold,
                "vehicle_sure": s.vehicle_sure,
                "face": s.face_threshold,
            },
        }
        event.labels = dict(analysis.labels)
        event.category = categorize(
            analysis.labels, bool(analysis.subject_ids()), analysis.vehicle_moved, None
        )
        rows = []
        for i, seen in enumerate(analysis.frames):
            path = self._archive.frame(event.occurred_at, event.uuid, i)
            self._archive.write(path, encode_jpeg(seen.image, 84, FRAME_WIDTH))
            h, w = seen.image.shape[:2]
            rows.append(
                Frame(
                    event_id=event.id,
                    t_s=seen.t_s,
                    path=path,
                    width=w,
                    height=h,
                    embedding=seen.embedding,
                )
            )
        db.add_all(rows)
        db.flush()
        event.poster_frame_id = rows[analysis.poster].id
        for row, seen in zip(rows, analysis.frames, strict=True):
            for f in seen.found:
                b = f.box
                db.add(
                    Detection(
                        event_id=event.id,
                        frame_id=row.id,
                        label=f.label,
                        score=f.score,
                        x=b.x1 / row.width,
                        y=b.y1 / row.height,
                        w=(b.x2 - b.x1) / row.width,
                        h=(b.y2 - b.y1) / row.height,
                        embedding=f.embedding,
                        color=f.color,
                        face=f.face,
                        plate=f.plate,
                        subject_id=f.subject_id,
                        subject_score=f.subject_score,
                        counts_for_visits=f.counts,
                    )
                )
        db.flush()

    # --- Visits ---

    def _visits(self, db: Session, event: Event, analysis: Analysis) -> None:
        # Old clips come newest first, after the new ones: they cannot tell who is here now, only
        # who came then.
        if self._stale(event.occurred_at):
            past_visits.rebuild(
                db, Rules.of(self._settings), analysis.subject_ids(), event.occurred_at
            )
            return
        seen = analysis.visiting_ids()
        open_here = {v.subject_id for v in people.open_visits(db) if v.camera_id == event.camera_id}
        for subject in people.subjects(db):
            if subject.id in seen or subject.id in open_here:
                look = Look(event.occurred_at, subject.id in seen, analysis.at_end(subject.id))
                self.look(db, subject, event.camera_id, look, event)

    def look(
        self, db: Session, subject: Subject, camera_id: int, look: Look, event: Event | None
    ) -> Decision:
        visit = people.open_visit(db, subject.id)
        state = (
            OpenVisit(visit.arrived_at, visit.last_seen_at, visit.parked, visit.misses)
            if visit
            else None
        )
        decision = decide(
            state, look, Rules.of(self._settings), people.last_departure(db, subject.id)
        )
        if decision.action == "arrive":
            visit = Visit(
                subject_id=subject.id,
                camera_id=camera_id,
                arrived_at=look.at,
                last_seen_at=look.at,
                parked=decision.parked,
                arrival_event_id=event.id if event else None,
            )
            db.add(visit)
            db.flush()
            if subject.notify_arrival:
                self._tell_arrival(db, subject, visit, event)
        elif visit and decision.action == "extend":
            visit.last_seen_at, visit.parked, visit.misses = look.at, decision.parked, 0
            if look.at_end:  # only a camera that sees it parked can miss it
                visit.camera_id = camera_id
        elif visit and decision.action == "depart":
            self.depart(db, visit, decision.departed_at or look.at, decision.reason, event, look.at)
        elif visit:
            visit.misses = decision.misses
        return decision

    def depart(
        self,
        db: Session,
        visit: Visit,
        at: datetime,
        reason: str,
        event: Event | None,
        noticed: datetime | None = None,
    ) -> None:
        subject = visit.subject
        visit.departed_at, visit.departure_reason = at, reason
        visit.departure_event_id = event.id if event else None
        if visit.paid_at is None:
            visit.payment_due = subject.pay_on_departure and not self._billed(db, visit)
        owed = visit.payment_due and visit.paid_at is None
        if owed and visit.amount is None:
            visit.amount = subject.pay_amount
        visit.reminded_at = now()
        db.flush()
        summarize.add_visit(db, visit)
        summaries.reopen(db, visit.arrived_at)  # its day now knows when it ended
        if not subject.notify_departure and not owed:
            return
        about = ["departure"] if subject.notify_departure else []
        about += ["payment"] if owed else []
        guess = {"timeout": "probably left", "gone": "has left"}.get(reason, "left")
        if noticed and noticed - at > timedelta(minutes=5):
            body = (
                f"Arrived {self._clock(visit.arrived_at)}, last seen {self._clock(at)}, "
                f"gone by {self._clock(noticed)}."
            )
        else:
            body = f"Here {span(at - visit.arrived_at)}, until {self._clock(at)}."
        if owed:
            body += f" Time to pay{self._amount(visit)}."
        self._queue(
            db,
            f"visit:{visit.uuid}:departed",
            kinds=about,
            title=f"{subject.name} {guess} {visit.camera.name}",
            body=body,
            priority="high",
            tags="moneybag" if owed else "wave",
            link=self._link("visits"),
            action_label="Pay" if subject.pay_url and owed else "",
            action_url=subject.pay_url if owed else "",
            buttons=[f"paid:{visit.uuid}"] if owed else [],
            event=event,
        )

    def _billed(self, db: Session, visit: Visit) -> bool:
        """Going out for supplies, or a car lost from view for a while, is still one day's work."""
        day = visit.arrived_at.astimezone(self._settings.tz).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return people.has_payment(db, visit, day, day + timedelta(days=1))

    def _tell_arrival(
        self, db: Session, subject: Subject, visit: Visit, event: Event | None
    ) -> None:
        if self._stale(visit.arrived_at):
            return
        self._queue(
            db,
            f"visit:{visit.uuid}:arrived",
            kinds=["arrival"],
            title=f"{subject.name} arrived at {visit.camera.name}",
            body=self._said(event.labels if event else {}, visit.arrived_at),
            priority="high",
            tags="white_check_mark",
            link=self._event_link(event),
            event=event,
        )

    def sweep(self, db: Session, now: datetime, *, complete: bool = True) -> None:
        """Visits nobody saw end, and payments still open.

        While clips are missing (`complete` is false) one of them may show the car, so a visit ends
        only after a day without a sighting."""
        limits = Rules.of(self._settings)
        patient = replace(limits, timeout=max(limits.timeout, timedelta(hours=24)))
        for visit in people.open_visits(db):
            state = OpenVisit(visit.arrived_at, visit.last_seen_at, visit.parked, visit.misses)
            if timed_out(state, now, limits if complete else patient):
                self.depart(db, visit, visit.last_seen_at, "timeout", None)
        every = timedelta(hours=self._settings.payment_reminder_hours)
        for visit in people.visits(db, unpaid=True, limit=50):
            last = visit.reminded_at or visit.departed_at
            if last is None or now - last < every:
                continue
            visit.reminded_at = now
            subject = visit.subject
            day = visit.arrived_at.astimezone(self._settings.tz)
            self._queue(
                db,
                f"visit:{visit.uuid}:remind:{now:%Y%m%d%H}",
                kinds=["payment"],
                title=f"Not paid yet: {subject.name}",
                body=f"Visit on {day:%a %-d %b}{self._amount(visit, ', ')}. "
                "Mark it paid to stop this.",
                priority="high",
                tags="moneybag",
                link=self._link("visits"),
                action_label="Pay" if subject.pay_url else "",
                action_url=subject.pay_url,
                buttons=[f"paid:{visit.uuid}"],
            )

    def stay_ended(self, db: Session, stay: Stay) -> None:
        """Someone left and the house wants turning over. Its report is sent by `stay_reports`."""
        log.info("A stay is over: %s since %s", stay.state, stay.starts_at)
        stay_report.begin(db, stay)

    def stay_reports(self, db: Session, now: datetime) -> None:
        """One alert per stay, once its turnover clean is done or has been waited for."""
        told = bool(describers.ready(db, self._settings))
        for notice in stay_report.due(db, self._settings, now, told):
            self._queue(
                db,
                notice.key,
                kinds=["stay"],
                title=notice.title,
                body=notice.body,
                tags="house",
                link=self._link("visits?show=stays"),
            )

    # --- Watches ---

    def _watches(self, db: Session, event: Event, analysis: Analysis, text: TextEncoder) -> bool:
        frames = np.stack([s.embedding for s in analysis.frames])
        crops = [f.embedding for s in analysis.frames for f in s.found]
        everything = np.concatenate([frames, np.stack(crops)]) if crops else frames
        best: dict[str, float] = {}
        for f in (f for s in analysis.frames for f in s.found):
            best[f.label] = max(best.get(f.label, 0), f.score)

        fired = False
        for watch in alerts.watches(db, enabled_only=True):
            if watch.kind == "scene":
                if self._stale(event.occurred_at):
                    continue  # it says what the place looks like now
                score = scene_score(frames, watch_texts(watch, text))
                was_on = watch.scene_on
                # Leaving needs a clear drop, so a borderline scene does not flap.
                watch.scene_on = score >= watch.threshold * (0.5 if was_on else 1.0)
                hit = watch.scene_on and not was_on
            elif watch.kind == "object":
                score = (
                    thing_score(everything, watch_texts(watch, text))
                    if watch.prompt
                    else best.get(watch.label, 0.0)
                )
                hit = score >= watch.threshold
            else:
                continue  # incidents come from the description, the doorbell from the push
            if hit:
                fired |= self.fire(db, watch, event, watch.name, self.what(event))
        return fired

    def fire(
        self,
        db: Session,
        watch: Watch,
        event: Event,
        title: str,
        body: str,
        priority: str | None = None,
        always: bool = False,
        within: timedelta = ev.STALE,
    ) -> bool:
        last = watch.last_fired_at
        if (
            not always
            and last
            and abs(event.occurred_at - last) < timedelta(minutes=watch.cooldown_minutes)
        ):
            return False
        watch.last_fired_at = max(last or event.occurred_at, event.occurred_at)
        event.alerts = list(dict.fromkeys([*(event.alerts or []), watch.name]))
        snoozed = not always and watch.snoozed_until and now() < watch.snoozed_until
        if not snoozed and now() - event.occurred_at <= within:
            self._queue(
                db,
                f"event:{event.uuid}:watch:{watch.uuid}",
                kinds=[watch.kind],
                title=f"{title} at {event.camera.name}",
                body=body,
                priority=priority or watch.priority,
                tags=TAGS.get(watch.label, "warning" if watch.priority == "urgent" else "camera"),
                link=self._event_link(event),
                event=event,
                only=watch.channels,
                buttons=[] if always else [f"snooze:{watch.uuid}"],
            )
        return True

    def ding(self, db: Session, event: Event) -> None:
        for watch in alerts.watches(db, enabled_only=True):
            if watch.kind == "ding":
                rang = f"Someone rang at {self._clock(event.occurred_at)}."
                self.fire(db, watch, event, "Doorbell", rang)

    # --- Descriptions ---

    def sheet(self, event: Event) -> bytes | None:
        frames = []
        for frame in event.frames:
            image = cv2.imread(str(self._archive.path(frame.path))) if frame.path else None
            if image is not None:
                frames.append((f"{frame.t_s:.0f}s", image))
        return contact_sheet(frames) if frames else None

    def notes(self, db: Session, event: Event) -> str:
        names = ev.subject_names(db, [event.id]).get(event.id, [])
        parts = [f"{n} {label}" for label, n in event.labels.items()] or ["nothing detected"]
        return ", ".join([*parts, *(f"known: {n}" for n in names)])

    def described(
        self,
        db: Session,
        event: Event,
        text: desc.Description,
        by: str,
        took_ms: float | None = None,
    ) -> None:
        event.summary, event.described_by = text.summary.strip(), by
        if took_ms is not None:
            done = event.processing or {}
            stages = {**done.get("stages_ms", {}), "describe": round(took_ms, 1)}
            event.processing = {**done, "stages_ms": stages}
        event.incident, event.describe_status = text.incident, "done"
        summaries.reopen(db, event.occurred_at)
        if event.summary:
            self._replace_alerts(db, event, event.summary)  # before an incident adds its own
        if text.incident == "none":
            if event.category == "incident":
                known = bool(ev.subject_names(db, [event.id]))
                event.category = categorize(event.labels, known, False, None)
            return
        event.category, event.important = "incident", True
        reason = text.incident_reason or text.summary
        if self._stale(event.occurred_at):
            day = event.occurred_at.astimezone(self._settings.tz)
            reason = f"{day:%a %-d %b}, {self._clock(event.occurred_at)}: {reason}"
        for watch in alerts.watches(db, enabled_only=True):
            if watch.kind == "incident":
                sure = text.incident == "likely"
                self.fire(
                    db,
                    watch,
                    event,
                    "Accident or damage" if sure else "Please check this clip",
                    reason,
                    None if sure else "high",
                    always=sure,  # a "possible" just before must not silence it
                    within=LATE_INCIDENT,
                )

    def _replace_alerts(self, db: Session, event: Event, summary: str) -> None:
        """The description takes the place of the alerts just sent about the clip, quietly.

        ntfy only: a second email would help nobody."""
        names = set(event.alerts or [])
        sent = [f"event:{event.uuid}:watch:{w.uuid}" for w in alerts.watches(db) if w.name in names]
        sent += [f"visit:{v.uuid}:arrived" for v in people.visits_begun_in(db, event)]
        # Each person's copy too: their key ends in their own recipient key.
        ends = [r.key for r in self._recipients(db, routing.KINDS, ["ntfy"])]
        keys = [f"{key}:{end}" for key in sent for end in ends]
        updates = []
        for row in alerts.by_keys(db, keys, now() - REPLACEABLE) if keys else []:
            if row.status == "failed":
                continue
            if row.status == "pending":
                row.body = summary
                if not row.attempts:
                    continue  # it has not left yet
            updates.append(
                {
                    "channel": row.channel,
                    "user_id": row.user_id,
                    "dedupe_key": f"{row.dedupe_key}:described",
                    "event_id": event.id,
                    "title": row.title,
                    "body": summary,
                    "priority": "low",
                    "tags": row.tags,
                    "link": row.link,
                    "action_label": row.action_label,
                    "action_url": row.action_url,
                    "buttons": row.buttons,
                    "replaces": row.uuid,
                }
            )
        alerts.enqueue(db, updates)

    # --- Trouble ---

    def health(self, db: Session, key: str, problem: tuple[str, str] | None) -> None:
        """A problem (title and body) is told when it starts, and forgotten when it is over."""
        name = f"health:{key}"
        state = alerts.get_state(db, name)
        since = state.value.get("since") if state else None
        if problem is None:
            if since:
                alerts.set_state(db, name, {})
        elif not since:
            since = now().isoformat()
            alerts.set_state(db, name, {"since": since})
            self._alarm(db, f"{name}:{since}", *problem)

    def trouble(self, db: Session, title: str, body: str) -> None:
        """Once a day while it lasts: nobody looks at the System page of a quiet house."""
        day = now().astimezone(self._settings.tz)
        self._alarm(db, f"trouble:{title}:{day:%Y%m%d}", title, body)

    def _alarm(self, db: Session, key: str, title: str, body: str) -> None:
        self._queue(
            db,
            key,
            kinds=["trouble"],
            title=title,
            body=body,
            priority="high",
            tags="warning",
            link=self._link("system"),
        )

    # --- Digest ---

    def digest(self, db: Session, now: datetime) -> None:
        """The daily brief: yesterday told, today so far and what is owed."""
        told = bool(describers.ready(db, self._settings))
        body = summarize.digest(db, self._settings, now, told)
        if body is None:
            return  # the next upkeep tries again
        day = now.astimezone(self._settings.tz)
        self._queue(
            db,
            f"digest:{day:%Y%m%d}",
            kinds=["digest"],
            title="Yesterday at the house",
            body=body,
            tags="house",
            link=self._link(""),
        )

    # --- Helpers ---

    def _queue(
        self,
        db: Session,
        key: str,
        *,
        kinds: Collection[str],
        event: Event | None = None,
        only: Collection[str] | None = None,
        **message: Any,
    ) -> None:
        rows = [
            {
                "channel": r.channel,
                "user_id": r.user_id,
                "dedupe_key": f"{key}:{r.key}",
                "event_id": event.id if event else None,
                **message,
            }
            for r in self._recipients(db, kinds, only)
        ]
        if not rows:
            log.warning("No notification channel for: %s", message.get("title"))
        alerts.enqueue(db, rows)

    def _recipients(
        self, db: Session, kinds: Collection[str], only: Collection[str] | None
    ) -> list[routing.Recipient]:
        return routing.recipients(self._settings, users.everyone(db), kinds, only)

    def what(self, event: Event) -> str:
        return self._said(event.labels, event.occurred_at)

    def _said(self, labels: dict[str, int], at: datetime) -> str:
        return ", ".join(filter(None, [wording.seen(labels), self._clock(at)]))

    def _clock(self, at: datetime) -> str:
        return clock_time(at, self._settings.tz)

    def _stale(self, at: datetime) -> bool:
        return now() - at > ev.STALE

    def _amount(self, visit: Visit, before: str = " ") -> str:
        return f"{before}${visit.amount:,.2f}" if visit.amount is not None else ""

    def _link(self, page: str) -> str:
        return f"{self._settings.public_url.rstrip('/')}/{page}"

    def _event_link(self, event: Event | None) -> str:
        return self._link(f"events/{event.uuid}") if event else self._link("")


def forget_footage(archive: Archive, event: Event) -> int:
    """Removes the clip and every frame but the poster. The record stays."""
    freed = event.clip_bytes
    if event.clip_path:
        archive.remove(event.clip_path)
    event.clip_path, event.clip_bytes = None, 0
    for frame in event.frames:
        if frame.path and frame.id != event.poster_frame_id:
            archive.remove(frame.path)
            frame.path = None
    return freed


def apply_retention(db: Session, settings: Settings, archive: Archive, now: datetime) -> int:
    """Old footage goes first; then, over the size limit, the oldest routine footage.

    Each month's best wildlife clips stay. They are important, so the size limit leaves them."""
    important = now - timedelta(days=settings.keep_important_days)
    old = ev.expired(
        db,
        now - timedelta(days=settings.keep_routine_days),
        important,
        200,
        keep=wildlife.kept(db, settings.timezone, important),
    )
    gone = [e.id for e in old]
    freed = sum(forget_footage(archive, e) for e in old)
    db.flush()
    over = ev.clip_bytes(db) - int(settings.archive_max_gb * 1e9)
    for event in ev.oldest_footage(db, 200) if over > 0 else []:
        if over <= 0:
            break
        size = forget_footage(archive, event)
        over, freed = over - size, freed + size
        gone.append(event.id)
    if gone:
        ev.forget_strangers(db, gone)
    return freed
