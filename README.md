# Role Radar

![CI](https://github.com/YOUR_USER/role-radar/actions/workflows/ci.yml/badge.svg)

A job-fit analyzer built with [PydanticAI](https://ai.pydantic.dev). You give it a job posting (URL or text) and a resume. It returns a **typed, grounded** fit report: matched skills with verbatim evidence, gaps with suggestions, tailored resume bullets and a short cover note.

> **Demo:** _coming soon_ · **Eval results:** [below](#evals)

## Why it's built this way

| Concern | Approach |
|---|---|
| **Typed outputs** | Every agent returns a Pydantic model (`JobPosting`, `FitReport`). There is no string parsing. |
| **Hallucination control** | Output validators raise `ModelRetry` when a "match" quotes text that isn't in the resume, or when a required skill is unaccounted for. The model has to fix its answer. |
| **Multi-agent** | `extractor` → `fit_analyst`, which delegates to a cheaper `writer` agent through a tool. Token usage rolls up into one `RunUsage`. |
| **Dependency injection** | The HTTP client, resume and settings flow through `RunContext[Deps]`, with no globals. |
| **Model-agnostic** | Agents carry no model. Switching provider is a config change (`ROLE_RADAR_MODEL=openai:...`). |
| **Testable** | The suite uses `TestModel` / `FunctionModel` and sets `ALLOW_MODEL_REQUESTS = False`, so CI needs **no API key**. |
| **Measured** | A `pydantic-evals` suite scores evidence grounding, score calibration and gap recall. |

## Architecture

```
 job URL/text ──▶ extractor_agent ──(JobPosting)──▶ fit_agent ──▶ FitReport
                   └─ tool: fetch_job_posting        ├─ tool: draft_tailored_bullets ──▶ writer_agent
                                                     └─ validators: evidence_is_grounded,
                                                                    required_skills_covered  (ModelRetry)
```

```
src/role_radar/
  models.py     # Pydantic schemas: the LLM contract
  agents.py     # extractor / fit_analyst / writer, tools, output validators
  pipeline.py   # analyze(job, resume) -> AnalysisResult
  tools.py      # LLM-free helpers (HTML→text, grounding check)
  deps.py       # Deps dataclass injected via RunContext
  config.py     # env-driven settings
  cli.py
tests/          # deterministic agent tests, no network
evals/          # pydantic-evals quality suite (real models)
```

## Quickstart

```bash
uv sync
cp .env.example .env            # add ANTHROPIC_API_KEY (or another provider's key)
uv run role-radar analyze --job examples/posting_ai_engineer.txt --resume examples/resume.md
uv run role-radar analyze --job https://example.com/jobs/123 --resume my_resume.md --json
uv run role-radar analyze --job ... --resume ... --model openai:gpt-5.2
```

Tests and lint (no API key needed):

```bash
uv run pytest -q
uv run ruff check .
```

## Evals

```bash
uv run python evals/run_evals.py
```

| Model | EvidenceGrounded | ScoreInRange | FlagsKnownGaps | Avg latency | Avg cost |
|---|---|---|---|---|---|
| _fill in_ | | | | | |

_Add before/after numbers here, e.g. grounding with and without the `evidence_is_grounded` validator._

## Observability

```bash
uv sync --extra observability && uv run logfire auth
ROLE_RADAR_LOGFIRE=true uv run role-radar analyze ...
```

_Screenshot of a Logfire trace goes here._

## Roadmap

- [x] **Weekend 1:** agents, validators, delegation, CLI, tests, eval skeleton
- [ ] **Weekend 2:** FastAPI with streamed partial `FitReport` (SSE), Next.js UI, Postgres history (`docker compose up db`)
- [ ] **Weekend 3:** pgvector retrieval of best past bullets, 10+ eval cases, Logfire, deployment
- [ ] **Bonus:** expose `analyze` as an MCP server; PDF resume parsing
