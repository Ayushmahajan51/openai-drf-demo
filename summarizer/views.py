import itertools
import logging
from collections.abc import Iterator

import openai
from django.conf import settings
from django.http import FileResponse, HttpRequest, StreamingHttpResponse
from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from .agent import Agent, AgentStepLimitError, assistant_agent, website_agent
from .parsers import PlainTextParser
from .renderers import PlainTextRenderer
from .services import chat_stream, clear_history, summarize_ticket

logger = logging.getLogger(__name__)


def chat_page(request: HttpRequest) -> FileResponse:
    """GET / — the Tomato Support chat page (frontend/index.html)."""
    return FileResponse(
        open(settings.BASE_DIR / "frontend" / "index.html", "rb"),
        content_type="text/html; charset=utf-8",
    )


class SummarizeView(APIView):
    """POST /api/summarize — plain-text ticket in, plain-text summary out."""

    parser_classes = [PlainTextParser]
    renderer_classes = [PlainTextRenderer]

    # Swappable for tests: SummarizeView.as_view(summarizer=fake)
    summarizer = staticmethod(summarize_ticket)

    def post(self, request: Request) -> Response:
        ticket = request.data if isinstance(request.data, str) else ""

        if not ticket.strip():
            return Response("Ticket text is required.", status=status.HTTP_400_BAD_REQUEST)

        # Optional: /api/summarize?model=gpt-4.1-mini (falls back to settings.OPENAI_MODEL)
        model = request.query_params.get("model", "").strip() or None

        try:
            summary = self.summarizer(ticket, model=model)
        except openai.NotFoundError:
            logger.warning("Unknown model requested: %s", model)
            return Response(
                f"Model '{model}' was not found or you do not have access to it.",
                status=status.HTTP_400_BAD_REQUEST,
            )
        except Exception:
            logger.exception("Failed to summarize ticket")
            return Response(
                "Unable to summarize the ticket.",
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        return Response(summary)


STREAM_INTERRUPTED = "\n\n[The response was interrupted. Please try again.]"


def _guard_stream(chunks: Iterator[str]) -> Iterator[str]:
    """Once streaming has started the 200 status is already sent, so a later
    failure can't become a 500. Log it and tell the reader in the text instead."""
    try:
        yield from chunks
    except Exception:
        logger.exception("Chat stream failed midway")
        yield STREAM_INTERRUPTED


class ChatView(APIView):
    """POST /api/chat — streams the Tomato support reply as plain text."""

    parser_classes = [PlainTextParser]
    renderer_classes = [PlainTextRenderer]

    # Swappable for tests: ChatView.as_view(chat_streamer=fake)
    chat_streamer = staticmethod(chat_stream)

    def post(self, request: Request) -> Response | StreamingHttpResponse:
        prompt = request.data if isinstance(request.data, str) else ""

        if not prompt.strip():
            return Response("Prompt is required.", status=status.HTTP_400_BAD_REQUEST)

        model = request.query_params.get("model", "").strip() or None
        chunks = self.chat_streamer(prompt, model=model)

        # Pull the first piece now, before any response is sent. That runs the
        # OpenAI call, so a bad key or model still gets a proper 400/500.
        try:
            first = next(chunks)
        except StopIteration:
            first = ""  # OpenAI finished without any text
        except openai.NotFoundError:
            return Response(
                f"Model '{model}' was not found or you do not have access to it.",
                status=status.HTTP_400_BAD_REQUEST,
            )
        except Exception:
            logger.exception("Failed to get reply from OpenAI")
            return Response(
                "Unable to get a reply from OpenAI.",
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        response = StreamingHttpResponse(
            _guard_stream(itertools.chain([first], chunks)),
            content_type="text/plain; charset=utf-8",
        )
        response["Cache-Control"] = "no-cache"
        response["X-Accel-Buffering"] = "no"  # tell proxies like nginx not to buffer
        return response

    def delete(self, request: Request) -> Response:
        clear_history()
        return Response(status=status.HTTP_204_NO_CONTENT)


class AgentView(APIView):
    """Base view for tool-calling agents.

    POST   → send a message, get the agent's final answer (plain text)
    DELETE → clear this agent's history
    Subclasses set `agent`; tests can pass one with as_view(agent=...).
    """

    parser_classes = [PlainTextParser]
    renderer_classes = [PlainTextRenderer]
    agent: Agent | None = None

    def post(self, request: Request) -> Response:
        message = request.data if isinstance(request.data, str) else ""
        if not message.strip():
            return Response("Message is required.", status=status.HTTP_400_BAD_REQUEST)

        model = request.query_params.get("model", "").strip() or None

        try:
            answer = self.agent.run(message, model=model)
        except AgentStepLimitError as exc:
            logger.warning(str(exc))
            return Response(str(exc), status=status.HTTP_500_INTERNAL_SERVER_ERROR)
        except openai.NotFoundError:
            return Response(
                f"Model '{model}' was not found or you do not have access to it.",
                status=status.HTTP_400_BAD_REQUEST,
            )
        except Exception:
            logger.exception("Agent %s failed", self.agent.name)
            return Response(
                "Unable to get a reply from the agent.",
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        return Response(answer)

    def delete(self, request: Request) -> Response:
        self.agent.clear()
        return Response(status=status.HTTP_204_NO_CONTENT)


class AssistantAgentView(AgentView):
    """POST /api/agent — assistant with calculator, weather and currency tools."""

    agent = assistant_agent


class WebsiteAgentView(AgentView):
    """POST /api/website — builds a static site into generated-sites/."""

    agent = website_agent
