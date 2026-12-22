"""Tool-calling agents, built on the OpenAI Responses API.

An agent = system prompt + tools + its own chat history. `Agent.run()` loops:
ask the model, run any tools it requests, send the results back, and repeat
until the model replies with plain text.
"""
import json
import logging
import threading
from collections.abc import Callable
from typing import Any

from django.conf import settings
from openai import OpenAI

from .tools import CHAT_FUNCTIONS, CHAT_TOOLS, WEBSITE_FUNCTIONS, WEBSITE_TOOLS

logger = logging.getLogger(__name__)


class AgentStepLimitError(RuntimeError):
    """The model kept calling tools without giving a final answer."""


class Agent:
    def __init__(
        self,
        *,
        name: str,
        system_prompt: str,
        tools: list[dict],
        functions: dict[str, Callable[..., Any]],
        max_steps: int,
    ) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.tools = tools
        self.functions = functions
        self.max_steps = max_steps
        # Only the user's messages and the final answers are kept here; the
        # tool calls in between live just for the duration of one run().
        self._history: list[dict[str, str]] = []
        self._lock = threading.Lock()

    @property
    def history(self) -> list[dict[str, str]]:
        return list(self._history)

    def clear(self) -> None:
        with self._lock:
            self._history.clear()

    def run(
        self,
        message: str,
        *,
        client: OpenAI | None = None,
        model: str | None = None,
    ) -> str:
        openai_client = client or OpenAI()
        user_message = {"role": "user", "content": message}

        with self._lock:
            items: list[dict] = [*self._history, user_message]

            for step in range(1, self.max_steps + 1):
                response = openai_client.responses.create(
                    model=model or settings.OPENAI_MODEL,
                    instructions=self.system_prompt,
                    input=items,
                    tools=self.tools,
                    store=False,
                )

                calls = [item for item in response.output if item.type == "function_call"]
                if not calls:
                    # No tool requested: this is the final answer.
                    answer = response.output_text
                    self._history.append(user_message)
                    self._history.append({"role": "assistant", "content": answer})
                    return answer

                logger.info("[%s] step %d: model requested %d tool call(s)",
                            self.name, step, len(calls))

                # Echo the model's tool calls back, then add one output per call
                # (matched by call_id), so the next request sees what happened.
                for call in calls:
                    items.append({
                        "type": "function_call",
                        "call_id": call.call_id,
                        "name": call.name,
                        "arguments": call.arguments,
                    })
                for call in calls:
                    items.append({
                        "type": "function_call_output",
                        "call_id": call.call_id,
                        "output": self._run_tool(call.name, call.arguments),
                    })

            raise AgentStepLimitError(
                f"The {self.name} agent did not finish within {self.max_steps} steps."
            )

    def _run_tool(self, name: str, arguments: str) -> str:
        """Run one tool. Errors go back to the model as text instead of crashing."""
        function = self.functions.get(name)
        if function is None:
            return f"Error: unknown tool '{name}'"

        try:
            kwargs = json.loads(arguments or "{}")
            result = function(**kwargs)
        except Exception as exc:  # noqa: BLE001 - the model should see any failure
            logger.warning("[%s] tool %s failed: %s", self.name, name, exc)
            return f"Error: {exc}"

        logger.info("[%s] tool %s(%s) called", self.name, name, arguments)
        return result if isinstance(result, str) else json.dumps(result)


CHAT_SYSTEM_PROMPT = """\
You are a helpful AI assistant with access to external tools.

Follow these rules:
1. For arithmetic calculations, ALWAYS use the calculate tool, even for trivial ones.
2. For current weather, ALWAYS use the currentWeather tool.
3. For currency conversion or exchange rates, ALWAYS use the getExchangeRate tool.
4. You may call multiple tools when solving a multi-step request.
5. After receiving tool results, explain the answer naturally.
6. If a tool returns an error, tell the user what went wrong.
7. Never invent current weather or exchange-rate information."""

WEBSITE_SYSTEM_PROMPT = """\
You are an expert frontend website developer.

Your job is to create complete static websites using the available tools.

Follow these rules:
1. Create a separate directory for every website.
2. Create index.html.
3. Create style.css.
4. Create script.js when JavaScript is useful.
5. Build modern, beautiful and responsive websites.
6. Use only HTML, CSS and vanilla JavaScript.
7. Do not just return website code in your response. Actually create the files using tools.
8. After creating the website, list the project files.
9. Read important files again if needed and fix obvious problems.
10. Finish only when the complete website has been created, then reply with a
    short summary of what you built and the directory name."""


assistant_agent = Agent(
    name="assistant",
    system_prompt=CHAT_SYSTEM_PROMPT,
    tools=CHAT_TOOLS,
    functions=CHAT_FUNCTIONS,
    max_steps=settings.AGENT_MAX_STEPS,
)

website_agent = Agent(
    name="website",
    system_prompt=WEBSITE_SYSTEM_PROMPT,
    tools=WEBSITE_TOOLS,
    functions=WEBSITE_FUNCTIONS,
    max_steps=settings.WEBSITE_AGENT_MAX_STEPS,
)
