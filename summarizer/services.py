import threading
from collections.abc import Iterator
from typing import Protocol

from django.conf import settings
from openai import OpenAI


class Summarizer(Protocol):
    def __call__(self, ticket: str, *, model: str | None = None) -> str: ...


def summarize_ticket(
    ticket: str,
    *,
    client: OpenAI | None = None,
    model: str | None = None,
) -> str:
    """Ask OpenAI for a two-line summary of a support ticket."""
    openai_client = client or OpenAI()
     # reads OPENAI_API_KEY from the environment
    response = openai_client.responses.create(
        model=model or settings.OPENAI_MODEL,
        input=f"Summarize this support ticket in 2 lines : \n\n{ticket}",
        store=False,
    )

    if not response.output_text:
        raise RuntimeError("OpenAI returned an empty summary")

    return response.output_text

def ask_openai(
        prompt: str,
        *,
        client: OpenAI | None = None,
        model: str | None = None
) -> str:
    openai_client = client or OpenAI()
    response = openai_client.responses.create(
        model = model or settings.OPENAI_MODEL,
        input = prompt,
        store= False,
    )
    return response.output_text


SYSTEM_PROMPT = """\
You are a customer-support executive for our food ordering app named Tomato.

Your job is to identify the customer's main problem and urgency, and answer
their query.

Use professional language. If the user has an issue, use phrases like
"I understand your frustration" or "I am really sorry for your trouble".

Do not answer any question that is not related to food ordering, refunds,
order tracking status or company policy.
"""

# In-memory chat history. Shared by every caller and lost when the server restarts.
_history: list[dict[str, str]] = []
_history_lock = threading.Lock()


def chat_stream(
    message: str,
    *,
    client: OpenAI | None = None,
    model: str | None = None,
) -> Iterator[str]:
    """Stream the reply piece by piece, and remember it when done.

    This is a generator: each `yield` hands one small piece of text to the
    caller as soon as OpenAI produces it, instead of waiting for the whole reply.
    """
    openai_client = client or OpenAI()

    with _history_lock:
        messages = _history + [{"role": "user", "content": message}]

        with openai_client.responses.create(
            model=model or settings.OPENAI_MODEL,
            instructions=SYSTEM_PROMPT,  # system prompt, sent on every call
            input=messages,  # the full conversation, not just one string
            store=False,
            stream=True,  # get events as they are generated
        ) as stream:
            parts: list[str] = []
            for event in stream:
                if event.type == "response.output_text.delta":
                    parts.append(event.delta)
                    yield event.delta
                elif event.type in ("error", "response.failed"):
                    raise RuntimeError(f"OpenAI stream failed: {event.type}")

        # Only reached if the whole reply streamed. If the client disconnects
        # midway, Python stops the generator at `yield` and nothing is saved.
        _history.append({"role": "user", "content": message})
        _history.append({"role": "assistant", "content": "".join(parts)})


def chat(
    message: str,
    *,
    client: OpenAI | None = None,
    model: str | None = None,
) -> str:
    """Non-streaming version: collect the whole streamed reply into one string."""
    return "".join(chat_stream(message, client=client, model=model))


def clear_history() -> None:
    with _history_lock:
        _history.clear()
