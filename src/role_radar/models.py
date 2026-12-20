"""Typed domain models. These are the contract between the LLM and the rest of the app."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Seniority = Literal["intern", "junior", "mid", "senior", "staff", "principal", "unknown"]


class JobPosting(BaseModel):
    """Structured view of a job posting, produced by the extractor agent."""

    title: str
    company: str | None = None
    seniority: Seniority = "unknown"
    location: str | None = None
    remote: bool | None = Field(default=None, description="True if remote, False if on-site, None if unclear")
    required_skills: list[str] = Field(description="Hard requirements, as short skill names (e.g. 'Python', 'RAG')")
    nice_to_have_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list, description="Key responsibilities, one short line each")


class SkillMatch(BaseModel):
    skill: str
    evidence: str = Field(
        description="A VERBATIM quote copied from the resume that proves this skill. Never paraphrase."
    )
    strength: Literal["strong", "partial"]


class SkillGap(BaseModel):
    skill: str
    required: bool = Field(description="True if this was a required skill, False if nice-to-have")
    suggestion: str = Field(description="One concrete way the candidate could close or address this gap")


class FitReport(BaseModel):
    """The final, user-facing analysis."""

    job_title: str
    company: str | None = None
    fit_score: int = Field(ge=0, le=100, description="Overall fit, 0-100")
    summary: str = Field(description="2-3 sentence honest assessment")
    matches: list[SkillMatch]
    gaps: list[SkillGap]
    tailored_bullets: list[str] = Field(max_length=6, description="Resume bullets rewritten for this role")
    cover_note: str = Field(description="A short (<120 words) note to the hiring manager")


class TailoredBullets(BaseModel):
    bullets: list[str] = Field(min_length=1, max_length=6)
