"""`role-radar analyze --job <url|file> --resume <file>`"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from dotenv import load_dotenv

from .config import Settings
from .pipeline import analyze


def _read_job(value: str) -> str:
    if value.startswith(("http://", "https://")):
        return value
    return Path(value).read_text()


def _print_report(result) -> None:
    r = result.report
    print(f"\n{r.job_title} @ {r.company or '?'}  -  fit {r.fit_score}/100\n")
    print(r.summary, "\n")
    print("Matches:")
    for m in r.matches:
        print(f'  [{m.strength:7}] {m.skill}: "{m.evidence}"')
    print("\nGaps:")
    for g in r.gaps:
        print(f"  [{'required' if g.required else 'nice':8}] {g.skill}: {g.suggestion}")
    print("\nTailored bullets:")
    for b in r.tailored_bullets:
        print(f"  - {b}")
    print(f"\nCover note:\n{r.cover_note}\n")
    u = result.usage
    print(f"[{u.requests} requests, {u.input_tokens} in / {u.output_tokens} out tokens]")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="role-radar", description="Analyze job fit with PydanticAI agents.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--job", required=True, help="Job posting URL or path to a text file")
    a.add_argument("--resume", required=True, type=Path, help="Path to resume (.txt / .md)")
    a.add_argument("--model", help="Override model, e.g. openai:gpt-5.2")
    a.add_argument("--json", action="store_true", help="Print raw JSON report")
    args = parser.parse_args(argv)
    load_dotenv()  # exports ANTHROPIC_API_KEY etc. for the model providers

    settings = Settings()
    if args.model:
        settings = settings.model_copy(update={"model": args.model})
    if settings.logfire:
        import logfire  # optional extra: `uv sync --extra observability`

        logfire.configure(service_name="role-radar")
        logfire.instrument_pydantic_ai()
        logfire.instrument_httpx()

    result = asyncio.run(analyze(_read_job(args.job), args.resume.read_text(), settings=settings))
    if args.json:
        sys.stdout.write(result.report.model_dump_json(indent=2) + "\n")
    else:
        _print_report(result)
