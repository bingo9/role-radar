"""Public entry point: posting + resume -> FitReport."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, replace

import httpx
from pydantic_ai import RunUsage, UsageLimits

from .agents import extractor_agent, fit_agent
from .config import Settings
from .config import settings as default_settings
from .deps import Deps
from .models import FitReport, JobPosting


@dataclass
class AnalysisResult:
    posting: JobPosting
    report: FitReport
    usage: RunUsage


async def analyze(
    job: str,
    resume: str,
    *,
    http: httpx.AsyncClient | None = None,
    settings: Settings | None = None,
) -> AnalysisResult:
    """`job` is either a URL or the raw posting text."""
    settings = settings or default_settings
    usage = RunUsage()
    limits = UsageLimits(request_limit=15)

    client_cm = httpx.AsyncClient(headers={"User-Agent": "role-radar/0.1"}) if http is None else nullcontext(http)
    async with client_cm as client:
        deps = Deps(http=client, resume=resume, settings=settings)

        prompt = (
            f"Extract the job posting at this URL: {job}"
            if job.startswith(("http://", "https://"))
            else f"Extract this job posting:\n<posting>\n{job}\n</posting>"
        )
        extracted = await extractor_agent.run(prompt, deps=deps, model=settings.model, usage=usage, usage_limits=limits)

        deps = replace(deps, posting=extracted.output)
        analysed = await fit_agent.run(
            "Produce the fit report.", deps=deps, model=settings.model, usage=usage, usage_limits=limits
        )

    return AnalysisResult(posting=extracted.output, report=analysed.output, usage=usage)
