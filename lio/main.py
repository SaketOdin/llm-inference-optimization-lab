"""ASGI entrypoint: ``uvicorn lio.main:app``."""

from __future__ import annotations

from lio.api import create_app
from lio.config import get_settings
from lio.observability import configure_logging

configure_logging(get_settings().env)
app = create_app()
