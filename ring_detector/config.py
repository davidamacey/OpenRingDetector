"""Settings, read once from the environment or `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    # Database
    db_host: str = "localhost"
    db_port: int = 9550
    db_name: str = "ring"
    db_user: str = "postgres"
    db_password: SecretStr = SecretStr("postgres")

    # App
    timezone: str = "America/New_York"
    public_url: str = "http://localhost:9554"
    api_token: SecretStr | None = None
    read_token: SecretStr | None = None

    # Ring
    ring_token_path: Path = Path("tokens/token.cache")
    ring_fcm_credentials_path: Path = Path("tokens/fcm_credentials.json")
    ring_camera_name: str = ""  # comma-separated names; empty means every camera
    history_minutes: int = 5
    clip_wait_minutes: int = 10
    snapshot_check_minutes: int = 15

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

    # Notifications
    ntfy_url: str = ""
    ntfy_token: SecretStr | None = None
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: SecretStr | None = None
    email_from: str = ""
    email_to: str = ""
    digest_hour: int | None = None

    # Descriptions: an OpenAI-compatible vision server first, then Claude
    vlm_url: str = ""
    vlm_model: str = ""
    vlm_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-haiku-5-5"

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
    def email_enabled(self) -> bool:
        return bool(self.smtp_host and self.email_to)


@lru_cache
def get_settings() -> Settings:
    return Settings()
