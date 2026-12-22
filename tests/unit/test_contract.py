import json
from pathlib import Path

from ring_detector.api.app import create_app


def test_the_checked_in_contract_is_current() -> None:
    """Regenerate with: ringd openapi > frontend/openapi.json && npm run gen:api"""
    saved = json.loads(Path("frontend/openapi.json").read_text())
    assert create_app().openapi() == saved
