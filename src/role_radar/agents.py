"""The three agents and how they cooperate.

    extractor_agent  --(JobPosting)-->  fit_agent  --tool call-->  writer_agent
                                            |
                                   output validators (ModelRetry)

Agents are defined without a model; the model is chosen per run from Settings,
so switching providers is a config change and tests can `override()` freely.
"""

from __future__ import annotations

import json

from pydantic_ai import Agent, ModelRetry, RunContext

from .deps import Deps
from .models import FitReport, JobPosting, TailoredBullets
from .tools import fetch_page_text, is_grounded, normalize

# --------------------------------------------------------------------------- extractor
extractor_agent = Agent(
    deps_type=Deps,
    output_type=JobPosting,
    name="extractor",
    instructions=(
        "You extract structured data from job postings. "
        "If given a URL, call `fetch_job_posting` first. "
        "Use short canonical skill names. Only include skills the posting actually mentions."
    ),
)


@extractor_agent.tool
async def fetch_job_posting(ctx: RunContext[Deps], url: str) -> str:
    """Download a job posting and return its visible text."""
    return await fetch_page_text(ctx.deps.http, url, ctx.deps.settings.max_posting_chars)


# --------------------------------------------------------------------------- writer
writer_agent = Agent(
    deps_type=Deps,
    output_type=TailoredBullets,
    name="writer",
    instructions=(
        "You rewrite resume bullets to target a specific role. "
        "Never invent experience, employers, or numbers that are not in the resume. "
        "Lead with impact, use the posting's vocabulary where it is honest to do so."
    ),
)


@writer_agent.instructions
def _writer_resume(ctx: RunContext[Deps]) -> str:
    return f"Candidate resume:\n<resume>\n{ctx.deps.resume}\n</resume>"


# --------------------------------------------------------------------------- fit analyst
fit_agent = Agent(
    deps_type=Deps,
    output_type=FitReport,
    name="fit_analyst",
    retries=3,
    instructions=(
        "You are a candid technical recruiter. Compare the candidate's resume to the job posting. "
        "Every SkillMatch.evidence MUST be copied verbatim from the resume. "
        "Every required skill must appear in either `matches` or `gaps`. "
        "Call `draft_tailored_bullets` once to get the tailored_bullets."
    ),
)


@fit_agent.instructions
def _fit_context(ctx: RunContext[Deps]) -> str:
    posting = ctx.deps.posting.model_dump_json(indent=2) if ctx.deps.posting else "(none)"
    return f"Job posting:\n<posting>\n{posting}\n</posting>\n\nResume:\n<resume>\n{ctx.deps.resume}\n</resume>"


@fit_agent.tool
async def draft_tailored_bullets(ctx: RunContext[Deps], focus_skills: list[str]) -> list[str]:
    """Delegate to the writer agent: produce resume bullets emphasising `focus_skills`."""
    posting = ctx.deps.posting
    result = await writer_agent.run(
        f"Target role: {posting.title if posting else 'unknown'}.\n"
        f"Emphasise: {json.dumps(focus_skills)}.\nWrite 3-6 bullets.",
        deps=ctx.deps,
        model=ctx.deps.settings.writer_model,
        usage=ctx.usage,  # roll sub-agent token usage into the parent run
    )
    return result.output.bullets


@fit_agent.output_validator
def evidence_is_grounded(ctx: RunContext[Deps], report: FitReport) -> FitReport:
    """Reject hallucinated evidence: every quote must actually exist in the resume."""
    bad = [m.skill for m in report.matches if not is_grounded(m.evidence, ctx.deps.resume)]
    if bad:
        raise ModelRetry(
            f"The evidence for {bad} is not a verbatim quote from the resume. "
            "Copy the exact text, or move the skill to `gaps`."
        )
    return report


@fit_agent.output_validator
def required_skills_covered(ctx: RunContext[Deps], report: FitReport) -> FitReport:
    """Every required skill must be accounted for, as a match or a gap."""
    if not ctx.deps.posting:
        return report
    covered = {normalize(s.skill) for s in [*report.matches, *report.gaps]}
    missing = [s for s in ctx.deps.posting.required_skills if normalize(s) not in covered]
    if missing:
        raise ModelRetry(f"These required skills are missing from both matches and gaps: {missing}")
    return report
