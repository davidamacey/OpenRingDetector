"""The owner signs in to Ring from the web app. Nothing typed is kept, logged or repeated."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from math import ceil
from threading import Lock
from time import monotonic
from typing import Literal

from ring_doorbell import AuthenticationError, Requires2FAError, RingError

from ring_detector import ring_client
from ring_detector.config import Settings
from ring_detector.db import alerts
from ring_detector.db.session import session_scope
from ring_detector.services import status

log = logging.getLogger(__name__)

TRIES = 8  # a sign-in with a code takes two
WINDOW_S = 15 * 60


class Refused(Exception):
    """Wrong email, password or code."""


class NotAllowed(Exception):
    """Without API_TOKEN, a sign-in that works is not replaced."""


class Unreachable(Exception):
    """Ring gave no answer, or none that can be used."""


class NotSaved(Exception):
    """Ring agreed, but the token could not be written."""


class TooManyTries(Exception):
    def __init__(self, message: str, wait_s: int) -> None:
        super().__init__(message)
        self.wait_s = wait_s


class Limit:
    """Ring locks an account after repeated wrong passwords, so only a few tries get there."""

    def __init__(self) -> None:
        self._tries: deque[float] = deque()
        self._lock = Lock()

    def take(self) -> None:
        with self._lock:
            now = monotonic()
            while self._tries and now - self._tries[0] >= WINDOW_S:
                self._tries.popleft()
            if len(self._tries) >= TRIES:
                wait = ceil(self._tries[0] + WINDOW_S - now)
                raise TooManyTries(
                    f"Too many tries. Ring locks accounts, so wait {ceil(wait / 60)} min.", wait
                )
            self._tries.append(now)


def sign_in(
    settings: Settings, limit: Limit, email: str, password: str, code: str | None
) -> Literal["signed_in", "code_needed"]:
    if settings.api_token is None:
        with session_scope() as db:
            if status.ring_step(db, settings) not in ("sign_in", "sign_in_again"):
                raise NotAllowed(
                    "Ring is signed in already. To replace that from here, set API_TOKEN in .env, "
                    "so that only you can."
                )
    limit.take()
    try:
        asyncio.run(ring_client.sign_in(settings, email, password, code))
    except Requires2FAError:
        return "code_needed"
    except AuthenticationError as err:
        # Ring's own words are left out: nobody promises that they do not repeat the input.
        raise Refused(
            "Ring did not accept the code. Check it, or start again for a new one."
            if code
            else "Ring did not accept this email and password."
        ) from err
    except RingError as err:
        cause = err.__cause__
        log.warning("Ring sign-in: %s from %s", type(err).__name__, type(cause).__name__)
        if getattr(cause, "status", None) == 429:
            raise TooManyTries("Ring asks to wait. Try again in 15 minutes.", WINDOW_S) from err
        raise Unreachable("Ring cannot be reached. Try again in a minute.") from err
    except OSError as err:
        log.warning("The Ring sign-in could not be saved: %s", err)
        raise NotSaved(
            "Ring accepted the sign-in, but it could not be saved. The tokens folder has to belong "
            "to the user the app runs as."
        ) from err
    with session_scope() as db:
        alerts.set_state(db, "ring", {"state": "connecting"})
    log.info("Signed in to Ring from the web app")
    return "signed_in"
