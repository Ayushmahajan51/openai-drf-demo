from types import SimpleNamespace
from typing import Any

import pytest

from summarizer.services import summarize_ticket


class FakeResponses:
    def __init__(self, output_text: str = "Line one.\nLine two.") -> None:
        self.output_text = output_text
        self.request: dict[str, Any] | None = None

    def create(self, **request: Any) -> SimpleNamespace:
        self.request = request
        return SimpleNamespace(output_text=self.output_text)


def test_summarize_sends_expected_prompt_and_model() -> None:
    responses = FakeResponses()
    client = SimpleNamespace(responses=responses)

    result = summarize_ticket(
        "Printer is offline.", client=client, model="test-model"  # type: ignore[arg-type]
    )

    assert result == "Line one.\nLine two."
    assert responses.request == {
        "model": "test-model",
        "input": "Summarize this support ticket in 2 lines : \n\nPrinter is offline.",
        "store": False,
    }


def test_summarize_uses_model_from_settings(settings) -> None:
    settings.OPENAI_MODEL = "settings-model"
    responses = FakeResponses()

    summarize_ticket("x", client=SimpleNamespace(responses=responses))  # type: ignore[arg-type]

    assert responses.request["model"] == "settings-model"


def test_summarize_raises_on_empty_output() -> None:
    client = SimpleNamespace(responses=FakeResponses(output_text=""))

    with pytest.raises(RuntimeError, match="empty summary"):
        summarize_ticket("x", client=client)  # type: ignore[arg-type]
