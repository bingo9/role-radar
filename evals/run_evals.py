"""Quality evals for the full pipeline, using pydantic-evals.

Run (calls real models, needs an API key):
    uv run python evals/run_evals.py
    ROLE_RADAR_MODEL=openai:gpt-5.2 uv run python evals/run_evals.py   # compare models

Grow `CASES` to ~10 labeled posting/resume pairs and paste the report into the README.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel
from pydantic_evals import Case, Dataset
from pydantic_evals.evaluators import Evaluator, EvaluatorContext

from role_radar import FitReport, analyze
from role_radar.tools import is_grounded, normalize

EXAMPLES = Path(__file__).parent.parent / "examples"


class EvalInput(BaseModel):
    job: str
    resume: str


class EvalMeta(BaseModel):
    score_range: tuple[int, int]  # human-labeled acceptable fit_score band
    must_flag_gaps: list[str] = []  # skills a good report MUST list as gaps


@dataclass
class EvidenceGrounded(Evaluator[EvalInput, FitReport, EvalMeta]):
    """Fraction of matches whose evidence is a verbatim resume quote (1.0 = no hallucinated quotes)."""

    def evaluate(self, ctx: EvaluatorContext[EvalInput, FitReport, EvalMeta]) -> float:
        matches = ctx.output.matches
        if not matches:
            return 1.0
        return sum(is_grounded(m.evidence, ctx.inputs.resume) for m in matches) / len(matches)


@dataclass
class ScoreInRange(Evaluator[EvalInput, FitReport, EvalMeta]):
    def evaluate(self, ctx: EvaluatorContext[EvalInput, FitReport, EvalMeta]) -> bool:
        lo, hi = ctx.metadata.score_range
        return lo <= ctx.output.fit_score <= hi


@dataclass
class FlagsKnownGaps(Evaluator[EvalInput, FitReport, EvalMeta]):
    def evaluate(self, ctx: EvaluatorContext[EvalInput, FitReport, EvalMeta]) -> float:
        expected = {normalize(s) for s in ctx.metadata.must_flag_gaps}
        if not expected:
            return 1.0
        found = {normalize(g.skill) for g in ctx.output.gaps}
        return len(expected & found) / len(expected)


CASES = [
    Case(
        name="ai_engineer_partial_fit",
        inputs=EvalInput(
            job=(EXAMPLES / "posting_ai_engineer.txt").read_text(),
            resume=(EXAMPLES / "resume.md").read_text(),
        ),
        metadata=EvalMeta(score_range=(55, 85), must_flag_gaps=["Kubernetes"]),
    ),
    # TODO: add a strong-fit case, a clear mismatch (e.g. iOS role), and a senior/junior mismatch.
]

dataset = Dataset[EvalInput, FitReport, EvalMeta](
    name="role_radar_fit",
    cases=CASES,
    evaluators=[EvidenceGrounded(), ScoreInRange(), FlagsKnownGaps()],
)


async def task(inp: EvalInput) -> FitReport:
    return (await analyze(inp.job, inp.resume)).report


if __name__ == "__main__":
    load_dotenv()
    report = asyncio.run(dataset.evaluate(task, max_concurrency=4))
    report.print(include_input=False, include_output=False)
