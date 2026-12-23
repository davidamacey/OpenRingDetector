"""
title: Ring Detector
description: Ask who is at the house, who came and was paid, how the last stay went, what animals passed and what the camera sees.
version: 2.0.0
"""

# An Open WebUI workspace tool:
# https://docs.openwebui.com/features/extensibility/plugin/tools/
# It runs inside Open WebUI, so it imports only what Open WebUI ships. It only reads.

import base64
import html
import re
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from functools import partial
from uuid import UUID
from zoneinfo import ZoneInfo

import httpx
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

CATEGORIES = ("incident", "wildlife", "known", "person", "vehicle", "animal", "quiet")
# The same words the app's search takes as one label.
SINGULAR = {"people": "person", "persons": "person", "foxes": "fox", "buses": "bus"}


# Labels and kinds whose plural is not an added "s".
PLURALS = {"person": "people", "bus": "buses", "fox": "foxes"}
SAME = {"deer", "wildlife", "known", "quiet"}
MAX_CITATIONS = 30
PAY_LINES = 20
# The frame cannot be measured from the chat, so the page reports its own height.
PAGE = """<!doctype html>
<meta charset="utf-8">
<style>
:root {{ color-scheme: light dark }}
body {{ margin: 0; font-family: system-ui, sans-serif; color: #1f2328; background: #fff }}
@media (prefers-color-scheme: dark) {{ body {{ color: #e6e6e6; background: #171717 }} }}
figure {{ margin: 0 }}
img {{ display: block; max-width: 100%; height: auto; border-radius: 6px }}
figcaption {{ padding: 6px 2px; font-size: 0.85em }}
</style>
<figure><img src="{src}" alt="{alt}"><figcaption>{caption}</figcaption></figure>
<script>
const report = () => parent.postMessage(
  {{ type: "iframe:height", height: document.documentElement.scrollHeight }}, "*");
addEventListener("load", report);
addEventListener("resize", report);
</script>
"""


class _ToolError(Exception):
    """A problem to tell the user, in one sentence."""


class Tools:
    class Valves(BaseModel):
        base_url: str = Field(
            "http://ring-detector-api:8000",
            description="Ring Detector API as Open WebUI reaches it",
        )
        api_key: str = Field("", description="Ring Detector READ_TOKEN (empty when it has none)")
        timeout_s: int = Field(30, description="Seconds to wait for one request")

    def __init__(self):
        self.valves = self.Valves()

    async def who_is_there(self, __event_emitter__=None) -> str:
        """
        Whether anyone is at the house right now, in one line: guests, the owner or nobody, who is
        there by name, and the last motion. Use it for "is anyone there?".
        """

        async def work(api):
            view = await api.json("/api/overview")
            here = ", ".join(
                f"{v['subject']} since {api.when(v['arrived_at'])}" for v in view["here_now"]
            )
            anyone = here or view["house"]["state"] != "empty"
            last = view["last_event_at"]
            said = [
                "Yes." if anyone else "Not as far as the camera knows.",
                _house(api, view["house"]),
                f"Named there now: {here}." if here else "Nobody known by name is there.",
                f"Last motion: {api.when(last)}." if last else "No motion is stored.",
            ]
            return " ".join(said)

        return await self._run("Looking at the house", work, __event_emitter__)

    async def house_status(self, __event_emitter__=None) -> str:
        """
        What is going on at the house right now: the newest day summary, whether it is empty or has
        guests or the owner, who is there, unpaid visits, snow, today's events and the latest notable
        events.
        """

        async def work(api):
            view = await api.json("/api/overview")
            lines = [_summary(view["summary"])] if view["summary"] else []
            lines.append(f"It is {api.when(datetime.now(UTC))} at the house.")
            here = [f"{v['subject']} (since {api.when(v['arrived_at'])})" for v in view["here_now"]]
            lines.append("There now: " + (", ".join(here) or "nobody known") + ".")
            lines.append(_house(api, view["house"]))
            if view["scenes"]:
                lines.append("True now: " + ", ".join(view["scenes"]) + ".")
            for visit in view["to_pay"]:
                lines.append("Not paid yet: " + _visit(api, visit))
            counts = [_count(n, c) for c, n in view["today"]["counts"].items()]
            lines.append("Events today: " + (", ".join(counts) or "none") + ".")
            if view["last_event_at"]:
                lines.append(f"Last motion: {api.when(view['last_event_at'])}.")
            if view["notable"]:
                lines.append("Latest notable events:")
                api.shown = view["notable"][:6]
                lines += [_event(api, e) for e in api.shown]
            return "\n".join(lines)

        return await self._run("Looking at the house", work, __event_emitter__)

    async def read_summaries(self, days: int = 7, __event_emitter__=None) -> str:
        """
        What happened at the house, day by day, told in a few sentences. Use it for questions such as
        "what happened on Saturday?" or "anything unusual this week?". Today is not told yet.
        :param days: How many finished days to read, 1 to 92.
        """

        async def work(api):
            back = min(max(int(days), 1), 92)
            today = api._local(datetime.now(UTC)).date()
            span = {"from": today - timedelta(days=back), "to": today - timedelta(days=1)}
            found = await api.json("/api/summaries", {k: v.isoformat() for k, v in span.items()})
            if not found:
                return f"No summaries for the last {_count(back, 'day')}."
            web = api.web.rstrip("/")
            return "\n".join(
                [
                    "What happened, newest day first:",
                    *(f"- {_summary(s)} [Open]({web}/activity?day={s['day']})" for s in found),
                ]
            )

        return await self._run("Reading the summaries", work, __event_emitter__)

    async def find_events(
        self,
        query: str = "",
        category: str = "",
        days: int = 7,
        limit: int = 10,
        __event_emitter__=None,
    ) -> str:
        """
        Find camera events at the house, for example bears, a delivery van, or everything today.
        :param query: What to look for, in a few English words ("bear", "red car", "ladder"). Empty lists the newest.
        :param category: Optional, one of: incident, wildlife, known, person, vehicle, animal, quiet.
        :param days: How many days to look back, 1 to 365.
        :param limit: How many events, 1 to 30.
        """

        async def work(api):
            if category and category not in CATEGORIES:
                raise _ToolError("The category must be one of: " + ", ".join(CATEGORIES) + ".")
            back = min(max(int(days), 1), 365)
            params = {
                "from": (datetime.now(UTC) - timedelta(days=back)).isoformat(),
                "limit": min(max(int(limit), 1), 30),
            }
            words = query.strip()[:200]
            if words:
                params["q"] = words
            if category:
                params["category"] = category
            events = (await api.json("/api/events", params))["items"]
            if not events:
                return f"No matching events in the last {_count(back, 'day')}."
            api.shown = events
            if not words:
                return "\n".join(
                    [
                        f"{_count(len(events), 'event')}, newest first:",
                        *(_event(api, e) for e in events),
                    ]
                )
            return "\n".join(_found(api, events, words))

        return await self._run("Searching the camera events", work, __event_emitter__)

    async def show_event(self, event_id: str, __event_emitter__=None):
        """
        Show one camera event with its picture and details.
        :param event_id: The id of the event, as find_events or house_status gave it.
        """

        async def work(api):
            event = await api.json(f"/api/events/{_uuid(event_id)}")
            plates = {
                d["plate"] for f in event["frames"] for d in f["detections"] if d.get("plate")
            }
            api.shown = [event]
            text = _event(api, event)
            if plates:
                text += "\nLicence plates read: " + ", ".join(sorted(plates))
            if event.get("incident") in ("possible", "likely"):
                text += f"\nAccident or damage: {event['incident']}."
            if not event["has_poster"]:
                return text
            picture = await api.picture(f"/api/events/{event['uuid']}/poster", {"w": 1024})
            if not picture:
                return text
            summary = _clean(event["summary"], 300)
            return _embed(picture, event["camera"], api.when(event["occurred_at"]), summary), text

        return await self._run("Opening the event", work, __event_emitter__)

    async def list_visits(
        self, who: str = "", days: int = 30, unpaid_only: bool = False, __event_emitter__=None
    ) -> str:
        """
        When known people and vehicles, such as a regular helper, arrived and left, how long they stayed, and whether
        they were paid.
        :param who: Part of the name, for example "Sam". Empty means everybody.
        :param days: How many days to look back, 1 to 365. Unpaid and current visits are listed however old.
        :param unpaid_only: Only visits that still have to be paid.
        """

        async def work(api):
            back = min(max(int(days), 1), 365)
            start = datetime.now(UTC) - timedelta(days=back)
            known = await _who(api, who)
            read = partial(_visits, api, known)

            visits = await read({"from": start.isoformat(), "unpaid": unpaid_only})
            # What is owed or still there counts however long ago it began, as in house_status.
            older = await read({"unpaid": True})
            if not unpaid_only:
                here = (await api.json("/api/overview"))["here_now"]
                older += [v for v in here if known is None or v["subject_uuid"] in known]
            listed = {v["uuid"] for v in visits}
            older = list({v["uuid"]: v for v in older if v["uuid"] not in listed}.values())
            if not visits and not older:
                kind = "unpaid " if unpaid_only else ""
                return f"No {kind}visits in the last {_count(back, 'day')}."
            lines = [f"- {_visit(api, v)}{_happened(v)}" for v in visits]
            if older:
                why = "not paid" if unpaid_only else "not paid or still there"
                lines.append(f"Older than {_count(back, 'day')}, listed because {why}:")
                older.sort(key=lambda v: datetime.fromisoformat(v["arrived_at"]), reverse=True)
                lines += [f"- {_visit(api, v)}{_happened(v)}" for v in older]
            return "\n".join(lines)

        return await self._run("Reading the visits", work, __event_emitter__)

    async def pay_log(self, who: str = "", days: int = 90, __event_emitter__=None) -> str:
        """
        The pay log with totals: what is still to pay, however old, and what was paid. Use it for
        "how much do I owe?" or "what did I pay the cleaner this month?".
        :param who: Part of the name, for example "Sam". Empty means everybody.
        :param days: How many days of paid visits to add up, 1 to 365.
        """

        async def work(api):
            back = min(max(int(days), 1), 365)
            start = datetime.now(UTC) - timedelta(days=back)
            known = await _who(api, who)
            owed = await _visits(api, known, {"unpaid": True})
            paid = await _visits(api, known, {"paid": True, "from": start.isoformat()})
            span = _count(back, "day")
            if not owed and not paid:
                return f"Nothing to pay, and nothing paid in the last {span}."
            return "\n".join(
                [
                    *_total(api, "Still to pay", owed),
                    *_total(api, f"Paid in the last {span}", paid),
                ]
            )

        return await self._run("Reading the pay log", work, __event_emitter__)

    async def read_stays(self, count: int = 3, __event_emitter__=None) -> str:
        """
        Who has the house now, and the end-of-stay reports of past stays, newest first: dates, who
        came, wildlife, incidents, and the turnover clean with whether it is paid.
        :param count: How many past stays, 1 to 12.
        """

        async def work(api):
            house = _house(api, (await api.json("/api/overview"))["house"])
            limit = min(max(int(count), 1), 12)
            stays = (await api.json("/api/stays", {"limit": limit}))["items"]
            if not stays:
                return f"Now: {house} No stay has ended yet."
            told = (_stay(api, s) for s in stays)
            return "\n".join([f"Now: {house}", "Past stays, newest first:", *told])

        return await self._run("Reading the stays", work, __event_emitter__)

    async def wildlife_log(self, months: int = 3, __event_emitter__=None) -> str:
        """
        The wild animals seen, month by month, with the best clip of each. Use it for "any bears
        this year?". Pass an id to show_event to see the picture.
        :param months: How many months that had animals, 1 to 12.
        """

        async def work(api):
            limit = min(max(int(months), 1), 12)
            found = (await api.json("/api/wildlife", {"limit": limit}))["items"]
            if not found:
                return "No wild animal is in the log."
            lines = []
            for month in found:
                name = date.fromisoformat(month["month"] + "-01").strftime("%B %Y")
                seen = ", ".join(
                    f"{s['label']} in {_count(s['clips'], 'clip')}" for s in month["species"]
                )
                lines.append(f"{name}: {seen}.")
                lines += [_best(api, s) for s in month["species"] if s["best"]]
            return "\n".join(lines)

        return await self._run("Reading the wildlife log", work, __event_emitter__)

    async def snow_report(self, __event_emitter__=None):
        """
        Whether there is snow on the ground, with the newest morning picture of it.
        """

        async def work(api):
            report = await api.json("/api/snow", {"limit": 1})
            if not report["items"]:
                return report["line"]
            newest = report["items"][0]
            taken = api.when(newest["at"])
            text = f"{report['line']} Newest snow picture: {newest['camera']}, {taken}."
            picture = await api.picture(f"/api/snow/{newest['uuid']}/picture")
            return (_embed(picture, newest["camera"], taken), text) if picture else text

        return await self._run("Looking for snow", work, __event_emitter__)

    async def show_camera(self, camera: str = "", __event_emitter__=None):
        """
        Show the last picture taken on request by a camera at the house. It may be old: the text says when it was taken.
        :param camera: Part of the camera's name. Empty means the first camera.
        """

        async def work(api):
            cameras = await api.json("/api/cameras")
            wanted = [c for c in cameras if camera.strip().lower() in c["name"].lower()]
            if not wanted:
                names = ", ".join(c["name"] for c in cameras) or "none"
                return f"No such camera. Cameras: {names}."
            chosen = wanted[0]
            if not chosen["snapshot_at"]:
                return (
                    f"No picture was requested from {chosen['name']} yet. "
                    f"Open {api.web} and press Look now, or ask for the newest event."
                )
            taken = api.when(chosen["snapshot_at"])
            text = f"{chosen['name']}, picture taken {taken}."
            picture = await api.picture(f"/api/cameras/{chosen['uuid']}/snapshot")
            return (_embed(picture, chosen["name"], taken), text) if picture else text

        return await self._run("Fetching the picture", work, __event_emitter__)

    async def _run(self, status, work, emitter):
        await _emit(emitter, status, done=False)
        try:
            async with _Api(self.valves) as api:
                result = await work(api)
                await _cite(emitter, api)
        except _ToolError as err:
            result = str(err)
        await _emit(emitter, "Done", done=True)
        return result


class _Api:
    def __init__(self, valves):
        headers = {"Authorization": f"Bearer {valves.api_key}"} if valves.api_key else {}
        self._client = httpx.AsyncClient(
            base_url=valves.base_url.rstrip("/"), headers=headers, timeout=valves.timeout_s
        )
        self.web = ""
        self.shown = []  # the events in the answer, to be cited
        self._zone = UTC

    async def __aenter__(self):
        try:
            system = await self.json("/api/system")
        except BaseException:
            await self._client.aclose()
            raise
        self.web = system["public_url"]
        self._zone = ZoneInfo(system["timezone"])
        return self

    async def __aexit__(self, *_):
        await self._client.aclose()

    async def _get(self, path, params=None):
        try:
            response = await self._client.get(path, params=params)
        except httpx.HTTPError as err:
            raise _ToolError("Ring Detector cannot be reached. Is it running?") from err
        if response.status_code == 401:
            raise _ToolError("Ring Detector refused the token: check api_key in the tool settings.")
        if response.status_code == 404:
            raise _ToolError("That does not exist, or its picture is no longer stored.")
        if response.is_error:
            raise _ToolError(f"Ring Detector answered with an error ({response.status_code}).")
        return response

    async def json(self, path, params=None):
        try:
            return (await self._get(path, params)).json()
        except ValueError as err:
            raise _ToolError("The answer is not from Ring Detector: check base_url.") from err

    async def picture(self, path, params=None):
        """A data URI, or None when there is no picture to be had."""
        try:
            response = await self._get(path, params)
        except _ToolError:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(response.content).decode()

    def when(self, at):
        return self._local(at).strftime("%a %b %d %Y, %I:%M %p").replace(", 0", ", ")

    def title(self, event):
        at = self._local(event["occurred_at"]).strftime("%a %b %d %I:%M %p").replace(" 0", " ")
        return f"{_clean(event['camera'], 60)}, {at}"

    def _local(self, at):
        at = datetime.fromisoformat(at) if isinstance(at, str) else at
        return at.astimezone(self._zone)


def _embed(picture, camera, taken, summary=""):
    """
    A page Open WebUI frames in the chat, so that the person sees the picture:
    https://docs.openwebui.com/reference/plugins/events-and-ui
    """
    caption = f"{camera}, {taken}"
    page = PAGE.format(
        src=html.escape(picture),
        alt=html.escape(f"Picture from {caption}"),
        caption="<br>".join(html.escape(line) for line in (caption, summary) if line),
    )
    return HTMLResponse(page, headers={"Content-Disposition": "inline"})


def _uuid(value):
    try:
        return str(UUID(value.strip()))
    except (ValueError, AttributeError) as err:
        raise _ToolError(
            "That is not an event id. Use find_events to get the id of an event."
        ) from err


def _house(api, house):
    said = {
        "empty": "The house is empty",
        "guests": "Guests are at the house",
        "owner": "The owner is at the house",
    }[house["state"]]
    how = {"manual": "set by hand", "car": "a parked car", "ical": "the booking calendar"}
    facts = [how[house["source"]]] if house["source"] in how else []
    if house["since"]:
        facts.append(f"since {api.when(house['since'])}")
    if house["until"]:
        facts.append(f"booked until {api.when(house['until'])}")
    return said + (f" ({', '.join(facts)})" if facts else "") + "."


async def _who(api, who):
    """The subjects with this in their name; None is everybody."""
    if not who.strip():
        return None
    subjects = await api.json("/api/subjects")
    matches = [s for s in subjects if who.strip().lower() in s["name"].lower()]
    if not matches:
        names = ", ".join(s["name"] for s in subjects) or "nobody yet"
        raise _ToolError(f'Nobody called "{_clean(who, 60)}" is known. Known: {names}.')
    return [s["uuid"] for s in matches[:5]]


async def _visits(api, known, params):
    found = []
    for subject in known or [None]:
        only = {"subject": subject} if subject else {}
        page = await api.json("/api/visits", params | only | {"limit": 100})
        found += page["items"]
    return found


def _total(api, title, visits):
    amount = sum((Decimal(v["amount"]) for v in visits if v["amount"]), Decimal(0))
    lines = [f"{title}: ${amount:,.2f} for {_count(len(visits), 'visit')}."]
    lines += [f"- {_visit(api, v)}" for v in visits[:PAY_LINES]]
    if len(visits) > PAY_LINES:
        lines.append(f"The other visits are in the app: {api.web.rstrip('/')}/visits")
    return lines


def _stay(api, stay):
    told = " ".join(_clean(part, 900) for part in (stay["text"], stay["facts"]) if part)
    turnover = " ".join(_visit(api, v) for v in stay["turnover"])
    return f"- {told} " + (f"Turnover: {turnover}" if turnover else "No paid visit after it.")


def _best(api, species):
    shot = species["best"][0]
    url = f"{api.web.rstrip('/')}/events/{shot['event']}"
    at = api.when(shot["at"])
    return f"- Best {species['label']}: {at} [Open]({url}) (id {shot['event']})"


def _clean(text, limit):
    """One line without links or Markdown: a sign held up to the camera ends in the description."""
    text = re.sub(r"\b(?:\w+://|www\.)\S+", "(link removed)", text or "")
    return re.sub(r"[\s\[\]<>`#|*]+", " ", text).strip()[:limit]


def _summary(summary):
    """A told day: the model's sentences when there are any, and the facts."""
    day = date.fromisoformat(summary["day"]).strftime("%a %b %d %Y")
    told = " ".join(_clean(part, 900) for part in (summary["text"], summary["facts"]) if part)
    return f"{day}: {told}"


def _happened(visit):
    """A space and what happened in the visit, when a model has told it."""
    return f" {_clean(visit['summary'], 900)}" if visit["summary"] else ""


def _event(api, event):
    return f"- {_line(api, event)} [Open]({event['url']}) (id {event['uuid']})"


def _line(api, event):
    seen = ", ".join(_count(n, label) for label, n in event["labels"].items())
    parts = [", ".join(event["subjects"]), ", ".join(event["alerts"]), seen]
    what = "; ".join(p for p in parts if p) or "motion only"
    line = f"{api.when(event['occurred_at'])}, {event['camera']}: {what}."
    if event["summary"]:
        line += f" {_clean(event['summary'], 300)}"
    return line


def _found(api, events, words):
    """The search also returns pictures that merely look like the words: say which those are."""
    said = f'"{_clean(words, 60)}"'
    sure = [e for e in events if _says(e, words)]
    alike = [e for e in events if e not in sure]
    lines = []
    if sure:
        lines.append(f"{_count(len(sure), 'event')} labelled, named or described as {said}:")
        lines += [_event(api, e) for e in sure]
    if alike:
        none = f"No event is labelled, named or described as {said}. "
        start = f"{len(alike)} more" if sure else f"{none}{len(alike)}"
        looks, them = ("only looks", "it") if len(alike) == 1 else ("only look", "them")
        lines.append(f"{start} {looks} similar in the pictures. Do not count {them} as {said}:")
        lines += [_event(api, e) for e in alike]
    return lines


def _count(n, word):
    if n == 1 or word in SAME:
        return f"{n} {word}"
    return f"{n} {PLURALS.get(word, word + 's')}"


def _says(event, words):
    word = words.lower()
    if {word, SINGULAR.get(word, word.removesuffix("s"))} & set(event["labels"]):
        return True
    texts = [*event["subjects"], *event["alerts"], event["summary"] or ""]
    return any(word in text.lower() for text in texts)


def _visit(api, visit):
    text = f"{visit['subject']} arrived {api.when(visit['arrived_at'])}"
    if visit["departed_at"]:
        seen = visit["departure_reason"] in ("gone", "timeout")
        if seen and not visit["minutes"]:
            text = f"{visit['subject']} seen once at {api.when(visit['arrived_at'])}, departure not seen"
        else:
            text += f", {'last seen' if seen else 'left'} {api.when(visit['departed_at'])}"
            text += f" ({_count(visit['minutes'], 'minute')})"
    else:
        text += ", still there"
    amount = f" ${visit['amount']}" if visit["amount"] else ""
    if visit["paid_at"]:
        text += f"; paid{amount} {api.when(visit['paid_at'])}"
    elif visit["payment_due"]:
        text += f"; not paid yet{amount}"
    return text + "."


async def _cite(emitter, api):
    """A source under the answer links each event, whatever the model writes."""
    if not emitter:
        return
    for event in [e for e in api.shown if e["url"]][:MAX_CITATIONS]:
        url, name = event["url"], api.title(event)
        data = {
            "document": [_line(api, event)],
            "metadata": [{"source": url, "name": name}],
            "source": {"name": name, "url": url},
        }
        await emitter({"type": "citation", "data": data})


async def _emit(emitter, description, *, done):
    if emitter:
        await emitter({"type": "status", "data": {"description": description, "done": done}})
