"""Agent behaviour tests using TestModel / FunctionModel: no network, no API key, deterministic."""

from pydantic_ai import ModelMessage, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from role_radar.agents import extractor_agent, fit_agent, writer_agent
from role_radar.deps import Deps
from role_radar.pipeline import analyze


def _report(evidence: str, bullets: list[str] | None = None) -> dict:
    return {
        "job_title": "AI Engineer",
        "company": "Acme",
        "fit_score": 72,
        "summary": "Strong Python/RAG background, no Kubernetes.",
        "matches": [
            {"skill": "Python", "evidence": evidence, "strength": "strong"},
            {"skill": "RAG", "evidence": "Built a RAG pipeline in Python", "strength": "strong"},
        ],
        "gaps": [{"skill": "Kubernetes", "required": True, "suggestion": "Deploy a side project to k8s."}],
        "tailored_bullets": bullets or ["Built a RAG pipeline."],
        "cover_note": "Hi!",
    }


def _parts(messages: list[ModelMessage]):
    return [p for m in messages for p in getattr(m, "parts", [])]


async def test_extractor_returns_typed_posting(http):
    with extractor_agent.override(model=TestModel(call_tools=[])):
        result = await extractor_agent.run("Extract: AI Engineer, Python", deps=Deps(http=http))
    assert result.output.title  # a valid, schema-conformant JobPosting


async def test_extractor_fetches_url_with_tool(http):
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [p for p in _parts(messages) if isinstance(p, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("fetch_job_posting", {"url": "https://jobs.example.com/1"})])
        assert "Python, RAG" in returns[-1].content  # the agent saw the fetched page
        args = {"title": "AI Engineer", "required_skills": ["Python", "RAG"]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    with extractor_agent.override(model=FunctionModel(model)):
        result = await extractor_agent.run("https://jobs.example.com/1", deps=Deps(http=http))
    assert result.output.required_skills == ["Python", "RAG"]


async def test_validator_forces_retry_on_hallucinated_evidence(http, resume, posting):
    """First answer invents a quote -> ModelRetry -> second answer uses a real quote."""
    calls = 0

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        evidence = "10 years of Python at Google" if calls == 1 else "Built a RAG pipeline in Python with FastAPI"
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, _report(evidence))])

    with fit_agent.override(model=FunctionModel(model)):
        result = await fit_agent.run("go", deps=Deps(http=http, resume=resume, posting=posting))

    assert calls == 2
    # The validator's ModelRetry message is fed back to the model on the 2nd request.
    feedback = [str(getattr(p, "content", "")) for p in _parts(result.all_messages())]
    assert any("not a verbatim quote" in f for f in feedback)
    assert result.output.matches[0].evidence.startswith("Built a RAG pipeline")


async def test_validator_requires_all_required_skills_covered(http, resume, posting):
    calls = 0

    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal calls
        calls += 1
        report = _report("Built a RAG pipeline in Python")
        if calls == 1:
            report["gaps"] = []  # forgot Kubernetes
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, report)])

    with fit_agent.override(model=FunctionModel(model)):
        await fit_agent.run("go", deps=Deps(http=http, resume=resume, posting=posting))
    assert calls == 2


async def test_fit_agent_delegates_to_writer_and_rolls_up_usage(http, resume, posting):
    def model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        returns = [p for p in _parts(messages) if isinstance(p, ToolReturnPart)]
        if not returns:
            return ModelResponse(parts=[ToolCallPart("draft_tailored_bullets", {"focus_skills": ["RAG"]})])
        report = _report("Built a RAG pipeline in Python", bullets=returns[-1].content)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, report)])

    writer = TestModel(custom_output_args={"bullets": ["Architected a production RAG system."]})
    with fit_agent.override(model=FunctionModel(model)), writer_agent.override(model=writer):
        result = await fit_agent.run("go", deps=Deps(http=http, resume=resume, posting=posting))

    assert result.output.tailored_bullets == ["Architected a production RAG system."]
    assert result.usage.requests == 3  # 2 fit-agent requests + 1 writer request


async def test_pipeline_end_to_end(http, resume):
    with (
        extractor_agent.override(
            model=TestModel(call_tools=[], custom_output_args={"title": "AI Engineer", "required_skills": ["Python"]})
        ),
        fit_agent.override(
            model=TestModel(call_tools=[], custom_output_args=_report("Built a RAG pipeline in Python"))
        ),
    ):
        result = await analyze("AI Engineer. Requires Python.", resume, http=http)
    assert result.report.fit_score == 72
    assert result.usage.requests == 2
