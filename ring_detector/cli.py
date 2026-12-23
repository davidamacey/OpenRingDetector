"""`ringd`: migrate, worker, api, auth, import, history, visits, healthcheck, openapi."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import logging
import shutil
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from ring_detector.config import get_settings
from ring_detector.services.days import now

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

MAX_HISTORY_DAYS = 180
MAX_SAMPLE = 5000


def main() -> None:
    parser = argparse.ArgumentParser(prog="ringd", description="Ring camera monitoring")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="create or upgrade the database")
    commands.add_parser("worker", help="listen to Ring, analyse clips, send alerts")
    api = commands.add_parser("api", help="serve the HTTP API")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8000)
    commands.add_parser("auth", help="sign in to Ring")
    load = commands.add_parser("import", help="add video files as events")
    load.add_argument("files", nargs="+", type=Path)
    load.add_argument("--camera", default="Imported")
    load.add_argument(
        "--at",
        type=datetime.fromisoformat,
        help="when they were recorded (default: each file's own date)",
    )
    past = commands.add_parser("history", help="have the worker read Ring's history further back")
    history = past.add_mutually_exclusive_group(required=True)
    history.add_argument(
        "--days", type=_up_to(MAX_HISTORY_DAYS), help=f"how far back, 1 to {MAX_HISTORY_DAYS}"
    )
    history.add_argument(
        "--resume",
        action="store_true",
        help="work on every waiting event now, with all its tries (after it was put off)",
    )
    past.add_argument(
        "--sample",
        type=_up_to(MAX_SAMPLE),
        metavar="N",
        help=f"with --resume: only N of them (1 to {MAX_SAMPLE}), picked at random, as evenly "
        "over the calendar months as they go; the others stay put off",
    )
    visits = commands.add_parser("visits", help="work on the visits")
    visits.add_argument(
        "--rebuild",
        action="store_true",
        required=True,
        help="put the past visits together again from the stored clips (safe to repeat)",
    )
    commands.add_parser("healthcheck", help="fail when the worker has stopped")
    commands.add_parser("openapi", help="print the API contract")
    args = parser.parse_args()
    if args.command == "history" and args.sample and not args.resume:
        parser.error("--sample goes with --resume")

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.command == "migrate":
        from ring_detector.db.migrate import migrate

        migrate()
    elif args.command == "worker":
        from ring_detector.worker import Worker

        _need_folders(get_settings().archive_dir, get_settings().ring_token_path.parent)
        asyncio.run(Worker(get_settings()).run())
    elif args.command == "api":
        import uvicorn

        from ring_detector.api.app import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port, access_log=False)
    elif args.command == "auth":
        asyncio.run(_auth())
    elif args.command == "history" and args.resume:
        _resume(args.sample)
    elif args.command == "history":
        _ask_history(args.days)
    elif args.command == "visits":
        _rebuild_visits()
    elif args.command == "healthcheck":
        from ring_detector.db.session import session_scope
        from ring_detector.services.status import worker_alive

        with session_scope() as db:
            sys.exit(not worker_alive(db))
    elif args.command == "import":
        _import(args.files, args.camera, args.at)
    else:
        from ring_detector.api.app import create_app

        json.dump(create_app().openapi(), sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")


def _up_to(most: int) -> Callable[[str], int]:
    def number(value: str) -> int:
        n = int(value)
        if not 1 <= n <= most:
            raise argparse.ArgumentTypeError(f"from 1 to {most}")
        return n

    return number


def _ask_history(days: int) -> None:
    """The worker reads it: its Ring session is the only one, and a second could end it."""
    from ring_detector.db import alerts
    from ring_detector.db.session import session_scope

    since = now() - timedelta(days=days)
    with session_scope() as db:
        alerts.set_state(db, "history_request", {"since": since.isoformat()})
    sys.stdout.write(
        f"The worker reads Ring's history back to {since:%Y-%m-%d} within "
        f"{get_settings().history_minutes} minutes. Its log says how many events it found.\n"
    )


def _resume(sample: int | None) -> None:
    from ring_detector.db import events as ev
    from ring_detector.db.session import session_scope

    months = ""
    with session_scope() as db:
        if sample:
            released = ev.release_sample(db, now(), sample, get_settings().timezone)
            n = sum(released.values())
            months = ", ".join(f"{month}: {count}" for month, count in released.items())
        else:
            n = ev.release_parked(db, now())
        since = _read_history_again(db)
    first = (
        f"The worker first reads Ring's history back to {since:%Y-%m-%d}, within "
        f"{get_settings().history_minutes} minutes. "
        if since
        else ""
    )
    by_month = f" ({months})" if months else ""
    sys.stdout.write(
        f"{n} waiting event{'' if n == 1 else 's'} released{by_month}. {first}"
        "It takes new motion first, "
        "then the old clips at the backfill's pace; the System page shows how far it is.\n"
    )


def _read_history_again(db: Session) -> datetime | None:
    """Asks for a read back to the oldest waiting event that no read listed, and says how far.

    The worker gives such an event up when the last read went back far enough. That read can be
    older than the event's release, or than the rows kept on events, so its note is replaced."""
    from ring_detector.db import alerts
    from ring_detector.db import events as ev

    oldest = ev.oldest_unlisted(db)
    if oldest is None:
        return None
    since = oldest - timedelta(minutes=1)
    asked = alerts.get_state(db, "history_request")
    if asked and "since" in asked.value:  # not read yet: keep it, if it goes further back
        since = min(since, datetime.fromisoformat(asked.value["since"]))
    alerts.set_state(db, "history_request", {"since": since.isoformat()})
    return since


def _rebuild_visits() -> None:
    from ring_detector.db.session import session_scope
    from ring_detector.services import past_visits
    from ring_detector.services.visits import Rules

    with session_scope() as db:
        n = past_visits.rebuild(db, Rules.of(get_settings()))
    sys.stdout.write(f"{n} past visit{'' if n == 1 else 's'} from the stored clips.\n")


def _need_folders(*folders: Path) -> None:
    from ring_detector.services.storage import NotWritable, need_folders

    try:
        need_folders(*folders)
    except NotWritable as err:
        sys.exit(str(err))


async def _auth() -> None:
    from ring_doorbell import AuthenticationError, Requires2FAError

    from ring_detector.ring_client import sign_in

    settings = get_settings()
    _need_folders(settings.ring_token_path.parent)
    email = input("Ring email: ").strip()
    password = getpass.getpass("Ring password (not stored): ")
    try:
        try:
            await sign_in(settings, email, password, None)
        except Requires2FAError:
            code = input("Code Ring sent you: ").strip()
            await sign_in(settings, email, password, code)
    except AuthenticationError as err:
        sys.exit(f"Ring refused the sign-in: {err}")
    sys.stdout.write("Signed in. The worker connects in a few seconds.\n")


def _import(files: list[Path], camera_name: str, at: datetime | None) -> None:
    from ring_detector.db import events as ev
    from ring_detector.db.models import Event
    from ring_detector.db.session import session_scope
    from ring_detector.services.storage import Archive

    settings = get_settings()
    archive = Archive(settings)
    for file in files:
        when = at or datetime.fromtimestamp(file.stat().st_mtime, UTC)
        if when.tzinfo is None:
            when = when.replace(tzinfo=settings.tz)
        with session_scope() as db:
            camera = ev.upsert_camera(db, None, camera_name)
            event = Event(camera_id=camera.id, kind="motion", occurred_at=when)
            db.add(event)
            db.flush()
            event.clip_path = archive.clip(camera.name, when, event.uuid)
            target = archive.path(event.clip_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
            event.clip_bytes = target.stat().st_size
        logging.getLogger(__name__).info("Added %s as event %s", file.name, event.uuid)


if __name__ == "__main__":
    main()
