from dataclasses import dataclass, field

import httpx

from .config import Settings
from .config import settings as default_settings
from .models import JobPosting


@dataclass
class Deps:
    """Injected into every agent run via RunContext. No globals, easy to fake in tests."""

    http: httpx.AsyncClient
    resume: str = ""
    posting: JobPosting | None = None
    settings: Settings = field(default_factory=lambda: default_settings)
