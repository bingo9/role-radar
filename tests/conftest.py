import httpx
import pytest
from pydantic_ai import models

from role_radar.models import JobPosting

# Hard guarantee: the test suite never calls a real LLM (and never needs an API key).
models.ALLOW_MODEL_REQUESTS = False

RESUME = """\
Jane Doe - Software Engineer
- Built a RAG pipeline in Python with FastAPI and pgvector serving 10k queries/day.
- Shipped a Next.js dashboard used by 40 internal analysts.
- Wrote CI/CD pipelines in GitHub Actions; cut deploy time by 60%.
"""


@pytest.fixture
def resume() -> str:
    return RESUME


@pytest.fixture
def posting() -> JobPosting:
    return JobPosting(
        title="AI Engineer",
        company="Acme",
        seniority="mid",
        required_skills=["Python", "RAG", "Kubernetes"],
        nice_to_have_skills=["Next.js"],
    )


@pytest.fixture
async def http():
    """An httpx client whose every request is answered by a fake job page."""

    def handler(request: httpx.Request) -> httpx.Response:
        html = "<html><head><style>x{}</style></head><body><h1>AI Engineer</h1><p>Python, RAG</p></body></html>"
        return httpx.Response(200, text=html, headers={"content-type": "text/html"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        yield client
