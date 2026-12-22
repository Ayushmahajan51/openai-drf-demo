import json
from types import SimpleNamespace
from typing import Any

import pytest
from rest_framework.test import APIRequestFactory

from summarizer.agent import Agent, AgentStepLimitError
from summarizer.views import AgentView


def tool_call(call_id: str, name: str, **arguments: Any) -> SimpleNamespace:
    return SimpleNamespace(
        type="function_call", call_id=call_id, name=name, arguments=json.dumps(arguments)
    )


def needs_tools(*calls: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(output=list(calls), output_text="")


def final(text: str) -> SimpleNamespace:
    return SimpleNamespace(output=[SimpleNamespace(type="message")], output_text=text)


class ScriptedResponses:
    """Fake client.responses that replays scripted replies and records requests."""

    def __init__(self, *replies: SimpleNamespace) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def create(self, **request: Any) -> SimpleNamespace:
        self.requests.append({**request, "input": list(request["input"])})
        return self.replies.pop(0)


def make_agent(**overrides: Any) -> Agent:
    def calc(operation: str, a: float, b: float) -> float:
        if b == 0:
            raise ValueError("Cannot divide by 0")
        return a * b if operation == "multiply" else a / b

    options = dict(
        name="test",
        system_prompt="SYSTEM",
        tools=[{"type": "function", "name": "calculate"}],
        functions={"calculate": calc},
        max_steps=5,
    )
    options.update(overrides)
    return Agent(**options)


def run(agent: Agent, message: str, responses: ScriptedResponses) -> str:
    return agent.run(message, client=SimpleNamespace(responses=responses), model="m")


def test_plain_answer_without_tools() -> None:
    agent = make_agent()
    responses = ScriptedResponses(final("Hello!"))

    assert run(agent, "hi", responses) == "Hello!"
    request = responses.requests[0]
    assert request["instructions"] == "SYSTEM"
    assert request["tools"] == agent.tools
    assert request["store"] is False


def test_tool_call_result_is_sent_back_to_model() -> None:
    agent = make_agent()
    responses = ScriptedResponses(
        needs_tools(tool_call("c1", "calculate", operation="multiply", a=6, b=7)),
        final("6 × 7 = 42"),
    )

    assert run(agent, "What is 6 times 7?", responses) == "6 × 7 = 42"

    second_input = responses.requests[1]["input"]
    assert second_input == [
        {"role": "user", "content": "What is 6 times 7?"},
        {
            "type": "function_call",
            "call_id": "c1",
            "name": "calculate",
            "arguments": '{"operation": "multiply", "a": 6, "b": 7}',
        },
        {"type": "function_call_output", "call_id": "c1", "output": "42"},
    ]


def test_multiple_tool_calls_in_one_step() -> None:
    agent = make_agent()
    responses = ScriptedResponses(
        needs_tools(
            tool_call("c1", "calculate", operation="multiply", a=2, b=3),
            tool_call("c2", "calculate", operation="divide", a=9, b=3),
        ),
        final("6 and 3.0"),
    )

    run(agent, "2*3 and 9/3", responses)

    outputs = [i for i in responses.requests[1]["input"] if i.get("type") == "function_call_output"]
    assert outputs == [
        {"type": "function_call_output", "call_id": "c1", "output": "6"},
        {"type": "function_call_output", "call_id": "c2", "output": "3.0"},
    ]


def test_tool_error_goes_back_to_model_instead_of_crashing() -> None:
    agent = make_agent()
    responses = ScriptedResponses(
        needs_tools(tool_call("c1", "calculate", operation="divide", a=1, b=0)),
        final("You can't divide by zero."),
    )

    assert run(agent, "1/0?", responses) == "You can't divide by zero."
    assert responses.requests[1]["input"][-1]["output"] == "Error: Cannot divide by 0"


def test_unknown_tool_is_reported_to_model() -> None:
    agent = make_agent()
    responses = ScriptedResponses(needs_tools(tool_call("c1", "rm_rf")), final("ok"))

    run(agent, "x", responses)

    assert responses.requests[1]["input"][-1]["output"] == "Error: unknown tool 'rm_rf'"


def test_history_keeps_only_user_and_final_answers() -> None:
    agent = make_agent()
    run(agent, "6*7?", ScriptedResponses(
        needs_tools(tool_call("c1", "calculate", operation="multiply", a=6, b=7)),
        final("42"),
    ))
    responses = ScriptedResponses(final("You asked about 6*7."))
    run(agent, "What did I ask?", responses)

    assert agent.history == [
        {"role": "user", "content": "6*7?"},
        {"role": "assistant", "content": "42"},
        {"role": "user", "content": "What did I ask?"},
        {"role": "assistant", "content": "You asked about 6*7."},
    ]
    # second run starts from the saved history, without the old tool calls
    assert responses.requests[0]["input"] == agent.history[:3]


def test_step_limit_raises_and_leaves_history_unchanged() -> None:
    agent = make_agent(max_steps=2)
    looping = [needs_tools(tool_call(f"c{i}", "calculate", operation="multiply", a=1, b=1))
               for i in range(2)]

    with pytest.raises(AgentStepLimitError, match="2 steps"):
        run(agent, "loop forever", ScriptedResponses(*looping))

    assert agent.history == []


def test_agents_have_separate_histories() -> None:
    a, b = make_agent(name="a"), make_agent(name="b")
    run(a, "only in a", ScriptedResponses(final("ok")))

    assert len(a.history) == 2
    assert b.history == []


def test_clear() -> None:
    agent = make_agent()
    run(agent, "hi", ScriptedResponses(final("hello")))
    agent.clear()
    assert agent.history == []


# --- views -----------------------------------------------------------------

factory = APIRequestFactory()


class FakeAgent:
    name = "fake"

    def __init__(self, reply: str = "answer", error: Exception | None = None) -> None:
        self.reply, self.error = reply, error
        self.calls: list[tuple[str, str | None]] = []
        self.cleared = False

    def run(self, message: str, *, model: str | None = None) -> str:
        self.calls.append((message, model))
        if self.error:
            raise self.error
        return self.reply

    def clear(self) -> None:
        self.cleared = True


def _post(agent, body: bytes, path: str = "/api/agent"):
    response = AgentView.as_view(agent=agent)(
        factory.post(path, data=body, content_type="text/plain")
    )
    response.render()
    return response


def test_agent_view_returns_answer_and_passes_model() -> None:
    agent = FakeAgent("It is 42.")
    response = _post(agent, b"6*7?", "/api/agent?model=gpt-4.1-mini")

    assert response.status_code == 200
    assert response.content.decode() == "It is 42."
    assert agent.calls == [("6*7?", "gpt-4.1-mini")]


def test_agent_view_rejects_empty_message() -> None:
    agent = FakeAgent()
    response = _post(agent, b"  ")

    assert response.status_code == 400
    assert agent.calls == []


def test_agent_view_step_limit_message() -> None:
    response = _post(FakeAgent(error=AgentStepLimitError("did not finish within 3 steps")), b"x")

    assert response.status_code == 500
    assert response.content.decode() == "did not finish within 3 steps"


def test_agent_view_generic_failure() -> None:
    response = _post(FakeAgent(error=RuntimeError("boom")), b"x")

    assert response.status_code == 500
    assert response.content.decode() == "Unable to get a reply from the agent."


def test_agent_view_delete_clears() -> None:
    agent = FakeAgent()
    response = AgentView.as_view(agent=agent)(factory.delete("/api/agent"))

    assert response.status_code == 204
    assert agent.cleared


@pytest.mark.parametrize("url", ["/api/agent", "/api/website"])
def test_agent_urls_are_wired(client, url) -> None:
    # empty body → 400 before any OpenAI call
    assert client.post(url, data="", content_type="text/plain").status_code == 400
