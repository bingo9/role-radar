from role_radar.tools import fetch_page_text, html_to_text, is_grounded


def test_html_to_text_drops_scripts_and_styles():
    html = "<head><title>t</title></head><body><script>bad()</script><p>Hello</p><style>.x{}</style><p>World</p></body>"
    assert html_to_text(html) == "Hello\nWorld"


def test_is_grounded_tolerates_formatting(resume):
    assert is_grounded("built a RAG pipeline in python with FastAPI", resume)
    assert is_grounded("  “Shipped a Next.js dashboard”. ", resume)


def test_is_grounded_rejects_paraphrase(resume):
    assert not is_grounded("Built retrieval systems in Python", resume)
    assert not is_grounded("", resume)


async def test_fetch_page_text(http):
    text = await fetch_page_text(http, "https://jobs.example.com/1", max_chars=1000)
    assert text == "AI Engineer\nPython, RAG"
