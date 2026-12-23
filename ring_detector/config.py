"""Settings, read once from the environment or `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


def _names(listed: str) -> list[str]:
    """A comma-separated list in order, without repeats."""
    return list(dict.fromkeys(n.strip().lower() for n in listed.split(",") if n.strip()))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # Database
    db_host: str = "localhost"
    db_port: int = 9550
    db_name: str = "ring"
    db_user: str = "postgres"
    db_password: SecretStr = SecretStr("")  # no password works until one is set

    # App
    timezone: str = "America/New_York"
    public_url: str = "http://localhost:9554"
    api_token: SecretStr | None = None
    read_token: SecretStr | None = None
    allowed_hosts: str = ""  # comma-separated names the API answers to besides PUBLIC_URL's

    # Ring
    ring_token_path: Path = Path("tokens/token.cache")
    ring_fcm_credentials_path: Path = Path("tokens/fcm_credentials.json")
    ring_camera_name: str = ""  # comma-separated names; empty means every camera
    history_minutes: int = 5
    clip_wait_minutes: int = 10
    snapshot_check_minutes: int = 15
    # Old clips (`ringd history`): seconds between their calls to Ring, clips fetched ahead of the
    # analysis, and whether the quiet ones are described too.
    backfill_gap_s: float = 3.0
    backfill_ahead: Annotated[int, Field(ge=1)] = 2
    backfill_describe_quiet: bool = False

    # Files
    archive_dir: Path = Path("archive")
    models_dir: Path = Path("models")
    keep_routine_days: int = 14
    keep_important_days: int = 365
    archive_max_gb: float = 100.0

    # Vision
    onnx_device: Literal["cpu", "cuda"] = "cpu"
    onnx_threads: int = 4
    max_frames: int = 12
    detector_threshold: float = 0.4
    vehicle_threshold: float = 0.35
    vehicle_sure: float = 0.6  # at least one frame of the clip has to reach this
    read_plates: bool = True
    face_recognition: bool = False
    face_threshold: float = 0.5

    # Visits
    min_visit_minutes: int = 15
    departure_misses: int = 2
    visit_timeout_hours: float = 6.0
    payment_reminder_hours: float = 24.0

    # House state: a booking calendar's iCal link. It holds a secret of its own.
    ical_url: SecretStr | None = None

    # Notifications
    ntfy_url: str = ""
    ntfy_token: SecretStr | None = None
    ntfy_base_url: str = ""  # the address the phone uses
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: SecretStr | None = None
    email_from: str = ""
    email_to: str = ""
    digest_hour: int | None = None
    # How long the end-of-stay report waits for the turnover clean.
    stay_report_hours: int = Field(default=24, ge=0, le=168)
    # Health alerts; 0 turns one off.
    quiet_alert_days: Annotated[int, Field(ge=0)] = 7
    low_battery_percent: Annotated[int, Field(ge=0, le=100)] = 20
    # While the snow alert sees snow, one picture is kept each morning from this hour.
    snow_picture_hour: Annotated[int, Field(ge=0, le=23)] = 8  # light enough in winter

    # Descriptions. Empty llm_provider asks every one set up: local, claude, openai
    llm_provider: str = ""
    vlm_url: str = ""
    vlm_model: str = ""
    vlm_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-haiku-5-5"
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-6-luna"

    @field_validator("llm_provider")
    @classmethod
    def known_providers(cls, value: str) -> str:
        unknown = set(_names(value)) - {"local", "claude", "openai"}
        if unknown:
            raise ValueError(f"unknown: {', '.join(sorted(unknown))}; use local, claude or openai")
        return value

    @property
    def database_url(self) -> URL:
        return URL.create(
            "postgresql+psycopg",
            self.db_user,
            self.db_password.get_secret_value(),
            self.db_host,
            self.db_port,
            self.db_name,
        )

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    @property
    def camera_names(self) -> set[str]:
        return {n.strip() for n in self.ring_camera_name.split(",") if n.strip()}

    @property
    def extra_hosts(self) -> list[str]:
        return _names(self.allowed_hosts)

    @property
    def llm_providers(self) -> list[str]:
        return _names(self.llm_provider)

    @property
    def email_enabled(self) -> bool:
        return bool(self.smtp_host and self.email_to)


@lru_cache
def get_settings() -> Settings:
    return Settings()
