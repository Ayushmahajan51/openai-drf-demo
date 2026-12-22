from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from rest_framework.test import APIRequestFactory

from summarizer import services
from summarizer.views import STREAM_INTERRUPTED, ChatView


def delta(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="response.output_text.delta", delta=text)


class FakeStream:
    """Stands in for the object returned by responses.create(stream=True)."""

    def __init__(self, events: list[SimpleNamespace]) -> None:
        self.events = events
        self.closed = False

    def __enter__(self) -> "FakeStream":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.closed = True

    def __iter__(self):
        return iter(self.events)


class FakeResponses:
    """Records every request; reply N streams as the pieces 'answer ', 'N'."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.streams: list[FakeStream] = []

    def create(self, **request: Any) -> FakeStream:
        # copy input so later history appends don't change what we recorded
        self.requests.append({**request, "input": list(request["input"])})
        n = len(self.requests)
        stream = FakeStream([
            SimpleNamespace(type="response.created"),
            delta("answer "),
            delta(str(n)),
            SimpleNamespace(type="response.completed"),
        ])
        self.streams.append(stream)
        return stream


def fake_client(responses: Any) -> Any:
    return SimpleNamespace(responses=responses)


@pytest.fixture(autouse=True)
def empty_history():
    services.clear_history()
    yield
    services.clear_history()


# --- service ---------------------------------------------------------------

def test_stream_yields_pieces_in_order() -> None:
    responses = FakeResponses()

    pieces = list(services.chat_stream("hi", client=fake_client(responses), model="m"))

    assert pieces == ["answer ", "1"]
    request = responses.requests[0]
    assert request["stream"] is True
    assert request["store"] is False
    assert request["instructions"] == services.SYSTEM_PROMPT
    assert responses.streams[0].closed


def test_history_saved_after_full_stream() -> None:
    responses = FakeResponses()
    client = fake_client(responses)

    assert services.chat("My order #4521 is late.", client=client, model="m") == "answer 1"
    services.chat("What was my order number?", client=client, model="m")

    assert responses.requests[1]["input"] == [
        {"role": "user", "content": "My order #4521 is late."},
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": "What was my order number?"},
    ]


def test_disconnect_midway_saves_nothing_and_releases_lock() -> None:
    responses = FakeResponses()
    chunks = services.chat_stream("hi", client=fake_client(responses))

    assert next(chunks) == "answer "
    chunks.close()  # what Django does when the browser goes away

    assert services._history == []
    assert responses.streams[0].closed
    assert services._history_lock.acquire(blocking=False)  # lock was released
    services._history_lock.release()


def test_error_event_raises() -> None:
    class ErrorResponses:
        def create(self, **request: Any) -> FakeStream:
            return FakeStream([delta("par"), SimpleNamespace(type="error")])

    with pytest.raises(RuntimeError, match="stream failed"):
        list(services.chat_stream("hi", client=fake_client(ErrorResponses())))

    assert services._history == []


def test_failed_call_does_not_change_history() -> None:
    class Boom:
        def create(self, **request: Any):
            raise RuntimeError("api down")

    with pytest.raises(RuntimeError):
        services.chat("hello", client=fake_client(Boom()))

    assert services._history == []


def test_clear_history() -> None:
    services.chat("hi", client=fake_client(FakeResponses()))
    assert services._history

    services.clear_history()

    assert services._history == []


# --- view ------------------------------------------------------------------

factory = APIRequestFactory()


def _post(streamer, body: bytes = b"hi", path: str = "/api/chat"):
    view = ChatView.as_view(chat_streamer=streamer)
    return view(factory.post(path, data=body, content_type="text/plain"))


def _body(response) -> str:
    if response.streaming:
        return b"".join(response.streaming_content).decode()
    response.render()
    return response.content.decode()


def test_view_streams_plain_text() -> None:
    seen = {}

    def streamer(message, *, model=None):
        seen["args"] = (message, model)
        yield "Hello"
        yield ", world"

    response = _post(streamer, b"hi", "/api/chat?model=gpt-4.1-mini")

    assert response.status_code == 200
    assert response.streaming
    assert response["Content-Type"] == "text/plain; charset=utf-8"
    assert _body(response) == "Hello, world"
    assert seen["args"] == ("hi", "gpt-4.1-mini")


def test_view_rejects_empty_prompt() -> None:
    def streamer(message, *, model=None):
        raise AssertionError("should not be called")
        yield  # pragma: no cover

    response = _post(streamer, b"   ")

    assert response.status_code == 400
    assert _body(response) == "Prompt is required."


def test_view_returns_500_when_openai_fails_before_streaming() -> None:
    def streamer(message, *, model=None):
        raise RuntimeError("bad key")
        yield  # pragma: no cover

    response = _post(streamer)

    assert response.status_code == 500
    assert not response.streaming
    assert _body(response) == "Unable to get a reply from OpenAI."


def test_view_unknown_model_returns_400() -> None:
    def streamer(message, *, model=None):
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        raise openai.NotFoundError(
            "no model", response=httpx.Response(404, request=request), body=None
        )
        yield  # pragma: no cover

    response = _post(streamer, b"hi", "/api/chat?model=nope")

    assert response.status_code == 400
    assert "nope" in _body(response)


def test_view_mid_stream_failure_appends_notice() -> None:
    def streamer(message, *, model=None):
        yield "Partial"
        raise RuntimeError("connection dropped")

    response = _post(streamer)

    assert response.status_code == 200
    assert _body(response) == "Partial" + STREAM_INTERRUPTED


def test_view_empty_reply() -> None:
    def streamer(message, *, model=None):
        return
        yield  # pragma: no cover

    response = _post(streamer)

    assert response.status_code == 200
    assert _body(response) == ""


def test_delete_endpoint_clears_history() -> None:
    services._history.append({"role": "user", "content": "old"})

    response = ChatView.as_view()(factory.delete("/api/chat"))

    assert response.status_code == 204
    assert services._history == []


def test_chat_page_served(client) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response["Content-Type"].startswith("text/html")
    html = b"".join(response.streaming_content).decode()
    assert "Tomato Support" in html
    assert 'const API_URL = "/api/chat"' in html
