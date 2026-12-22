import httpx
import openai
from rest_framework.test import APIRequestFactory

from summarizer.views import SummarizeView

factory = APIRequestFactory()


def _post(view, body: bytes, path: str = "/api/summarize"):
    request = factory.post(path, data=body, content_type="text/plain")
    response = view(request)
    response.render()
    return response


def test_summarize_returns_generated_plain_text() -> None:
    def fake_summarizer(ticket: str, *, model=None) -> str:
        assert ticket == "The checkout page returns a 500 error."
        return "Checkout is failing with a server error.\nThe issue blocks purchases."

    view = SummarizeView.as_view(summarizer=fake_summarizer)
    response = _post(view, b"The checkout page returns a 500 error.")

    assert response.status_code == 200
    assert response["Content-Type"].startswith("text/plain")
    assert response.content.decode() == (
        "Checkout is failing with a server error.\nThe issue blocks purchases."
    )


def test_summarize_rejects_empty_ticket() -> None:
    def unused_summarizer(ticket: str, *, model=None) -> str:
        raise AssertionError("summarizer should not be called")

    view = SummarizeView.as_view(summarizer=unused_summarizer)
    response = _post(view, b"   ")

    assert response.status_code == 400
    assert response.content.decode() == "Ticket text is required."


def test_summarize_rejects_invalid_utf8() -> None:
    view = SummarizeView.as_view(summarizer=lambda t, model=None: "unused")
    response = _post(view, b"\xff\xfe\xfa")

    assert response.status_code == 400
    assert response.content.decode() == "Ticket text must be valid UTF-8."


def test_summarize_returns_500_when_summarizer_fails() -> None:
    def broken_summarizer(ticket: str, *, model=None) -> str:
        raise RuntimeError("boom")

    view = SummarizeView.as_view(summarizer=broken_summarizer)
    response = _post(view, b"Printer is offline.")

    assert response.status_code == 500
    assert response.content.decode() == "Unable to summarize the ticket."


def test_url_is_wired(client) -> None:
    # Goes through the real URLconf; empty body never reaches OpenAI.
    response = client.post("/api/summarize", data="", content_type="text/plain")
    assert response.status_code == 400


def test_model_query_param_is_passed_to_summarizer() -> None:
    seen = {}

    def fake_summarizer(ticket: str, *, model=None) -> str:
        seen["model"] = model
        return "ok"

    view = SummarizeView.as_view(summarizer=fake_summarizer)
    response = _post(view, b"Printer is offline.", "/api/summarize?model=gpt-4.1-mini")

    assert response.status_code == 200
    assert seen["model"] == "gpt-4.1-mini"


def test_no_model_param_passes_none() -> None:
    seen = {}

    def fake_summarizer(ticket: str, *, model=None) -> str:
        seen["model"] = model
        return "ok"

    view = SummarizeView.as_view(summarizer=fake_summarizer)
    _post(view, b"Printer is offline.", "/api/summarize?model=%20")

    assert seen["model"] is None


def test_unknown_model_returns_400() -> None:
    def fake_summarizer(ticket: str, *, model=None) -> str:
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        raise openai.NotFoundError(
            "model not found",
            response=httpx.Response(404, request=request),
            body=None,
        )

    view = SummarizeView.as_view(summarizer=fake_summarizer)
    response = _post(view, b"Printer is offline.", "/api/summarize?model=nope")

    assert response.status_code == 400
    assert response.content.decode() == (
        "Model 'nope' was not found or you do not have access to it."
    )
