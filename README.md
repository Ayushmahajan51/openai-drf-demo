# OpenAI support API (Django REST Framework)

A Django REST Framework API built on the OpenAI Responses API. It does four
things:

- **Ticket summarizer**: `POST /api/summarize` turns a support ticket into a
  two-line plain-text summary.
- **Streaming support chat**: `POST /api/chat` is a support bot that remembers
  the conversation and streams its reply as it is generated, with a web chat
  page at `/`.
- **Tool-calling assistant**: `POST /api/agent` can do maths, look up the
  current weather and fetch currency exchange rates by calling tools.
- **Website builder agent**: `POST /api/website` writes HTML/CSS files for a
  site you describe, inside a sandboxed `generated-sites/` folder.

All endpoints take plain text in and return plain text.

## Layout

| Concern                      | Location                                        |
| ---------------------------- | ----------------------------------------------- |
| Routes                       | `summarizer/urls.py`, `config/urls.py`          |
| HTTP endpoints               | `summarizer/views.py`                           |
| OpenAI calls, chat history   | `summarizer/services.py`                        |
| Tool-calling loop            | `summarizer/agent.py`                           |
| Tools (maths, weather, FX, files) | `summarizer/tools.py`                      |
| Chat web page                | `frontend/index.html`                           |
| Raw text request body        | `summarizer/parsers.py` (`PlainTextParser`)     |
| Plain-text responses         | `summarizer/renderers.py` (`PlainTextRenderer`) |
| Tests                        | `summarizer/tests/`                             |

## Run

Requires Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set your real `OPENAI_API_KEY` in `.env`, then start the API:

```bash
python manage.py runserver 0.0.0.0:${PORT:-8080}
```

Test it with:

```bash
curl -X POST http://localhost:8080/api/summarize \
  -H "Content-Type: text/plain" \
  --data "Customers cannot complete checkout because the payment page times out."
```

## Summarizer responses

| Case                         | Status | Body                                  |
| ---------------------------- | ------ | ------------------------------------- |
| Success                      | 200    | the summary                           |
| Empty / whitespace body      | 400    | `Ticket text is required.`            |
| Body is not valid UTF-8      | 400    | `Ticket text must be valid UTF-8.`    |
| Content-Type not text/plain  | 415    | `Unsupported media type ...`          |
| OpenAI call fails            | 500    | `Unable to summarize the ticket.`     |

## Streaming chat

`POST /api/chat` is the Tomato support bot. It keeps conversation history and
**streams** its reply: text is sent piece by piece as OpenAI generates it
(`responses.create(..., stream=True)` → `StreamingHttpResponse`).
`DELETE /api/chat` clears the history.

Open **http://localhost:8080/** for the chat page (`frontend/index.html`),
which shows the reply as it arrives. From the terminal, `-N` turns off curl's
buffering so you can see the streaming:

```bash
curl -N -X POST http://localhost:8080/api/chat -H "Content-Type: text/plain" \
  --data "My order #4521 is 2 hours late."
```

## Tool-calling agents

Two agents run an OpenAI tool-calling loop (`summarizer/agent.py`): the model
asks for a tool, the server runs it (`summarizer/tools.py`), sends the result
back, and repeats until the model gives a final answer. Each agent keeps its own
in-memory history; `DELETE` clears it.

| Endpoint | Tools |
| --- | --- |
| `POST /api/agent` | `calculate`, `currentWeather` (needs `WEATHER_API_KEY`), `getExchangeRate` |
| `POST /api/website` | `createDirectory`, `writeFile`, `readFile`, `listFiles`, sandboxed to `generated-sites/` |

```bash
curl -X POST http://localhost:8080/api/agent -H "Content-Type: text/plain" \
  --data "What is 23 times 47, and how much is 100 USD in INR?"

curl -X POST http://localhost:8080/api/website -H "Content-Type: text/plain" \
  --data "Build a landing page for a coffee shop called BrewLab."
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a fake OpenAI client and do not make paid API calls.
