"""Python functions the model can ask us to run, plus their JSON schemas.

The model never runs code itself. It replies with "please call X with these
arguments"; summarizer/agent.py runs the matching function from this file and
sends the result back.
"""
import logging
import math
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import urlopen

from django.conf import settings

logger = logging.getLogger(__name__)

HTTP_TIMEOUT_SECONDS = 10


def function_tool(name: str, description: str, properties: dict) -> dict:
    """Build a tool schema in the Responses API format.

    strict=True makes OpenAI guarantee the arguments match the schema, which
    requires every property to be required and no extra properties.
    """
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
        "strict": True,
    }


# ---------------------------------------------------------------------------
# Chat assistant tools
# ---------------------------------------------------------------------------


def calculate(operation: str, a: float, b: float) -> float:
    if operation == "add":
        return a + b
    if operation == "subtract":
        return a - b
    if operation == "multiply":
        return a * b
    if operation == "divide":
        if b == 0:
            raise ValueError("Cannot divide by 0")
        return a / b
    if operation == "mod":
        if b == 0:
            raise ValueError("Cannot calculate mod by 0")
        return a % b
    if operation == "power":
        return math.pow(a, b)
    raise ValueError(f"Unsupported operation {operation}")


def current_weather(city: str) -> str:
    """Current weather from weatherapi.com (needs WEATHER_API_KEY)."""
    if not settings.WEATHER_API_KEY:
        raise ValueError("WEATHER_API_KEY is not configured on the server")
    query = urlencode({"key": settings.WEATHER_API_KEY, "q": city})
    url = f"https://api.weatherapi.com/v1/current.json?{query}"
    with urlopen(url, timeout=HTTP_TIMEOUT_SECONDS) as response:
        return response.read().decode()


def get_exchange_rate(from_currency: str, to_currency: str) -> str:
    """Latest exchange rate from frankfurter.dev (no key needed)."""
    url = (
        "https://api.frankfurter.dev/v2/rate/"
        f"{quote(from_currency.upper())}/{quote(to_currency.upper())}"
    )
    with urlopen(url, timeout=HTTP_TIMEOUT_SECONDS) as response:
        return response.read().decode()


CHAT_TOOLS = [
    function_tool(
        "calculate",
        "Performs arithmetic calculations. Supported operations: "
        "add, subtract, multiply, divide, mod, power.",
        {
            "operation": {
                "type": "string",
                "enum": ["add", "subtract", "multiply", "divide", "mod", "power"],
                "description": "The arithmetic operation",
            },
            "a": {"type": "number", "description": "First number"},
            "b": {"type": "number", "description": "Second number"},
        },
    ),
    function_tool(
        "currentWeather",
        "Get the current weather of a city.",
        {"city": {"type": "string", "description": "Name of the city"}},
    ),
    function_tool(
        "getExchangeRate",
        "Gets the latest exchange rate between two currencies.",
        {
            "from_currency": {
                "type": "string",
                "description": "Source currency code, for example USD",
            },
            "to_currency": {
                "type": "string",
                "description": "Target currency code, for example INR",
            },
        },
    ),
]

CHAT_FUNCTIONS = {
    "calculate": calculate,
    "currentWeather": current_weather,
    "getExchangeRate": get_exchange_rate,
}


# ---------------------------------------------------------------------------
# Website generator tools (all file access is sandboxed to WEBSITE_WORKSPACE)
# ---------------------------------------------------------------------------


def _workspace() -> Path:
    return Path(settings.WEBSITE_WORKSPACE).resolve()


def safe_path(relative_path: str) -> Path:
    """Resolve a path and refuse anything outside the website workspace.

    Blocks tricks like "../../.env" or "/etc/passwd" coming from the model.
    """
    workspace = _workspace()
    resolved = (workspace / relative_path).resolve()
    if resolved != workspace and workspace not in resolved.parents:
        raise ValueError("Access outside the website workspace is not allowed")
    return resolved


def create_directory(path: str) -> str:
    safe_path(path).mkdir(parents=True, exist_ok=True)
    return f"Directory created successfully: {path}"


def write_file(path: str, content: str) -> str:
    file = safe_path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content, encoding="utf-8")
    return f"File written successfully: {path}"


def read_file(path: str) -> str:
    return safe_path(path).read_text(encoding="utf-8")


def list_files(path: str) -> str:
    directory = safe_path(path)
    if not directory.exists():
        return f"Directory does not exist: {path}"
    workspace = _workspace()
    items = sorted(str(item.relative_to(workspace)) for item in directory.rglob("*"))
    return "\n".join(items) or "(empty directory)"


WEBSITE_TOOLS = [
    function_tool(
        "createDirectory",
        "Creates a new directory inside the website workspace.",
        {
            "path": {
                "type": "string",
                "description": "Relative directory path, for example brewlab",
            }
        },
    ),
    function_tool(
        "writeFile",
        "Creates or overwrites a text file inside the website workspace. "
        "Use this to create HTML, CSS and JavaScript files.",
        {
            "path": {
                "type": "string",
                "description": "Relative file path, for example brewlab/index.html",
            },
            "content": {
                "type": "string",
                "description": "Complete content that should be written into the file",
            },
        },
    ),
    function_tool(
        "readFile",
        "Reads the contents of an existing file from the website workspace.",
        {"path": {"type": "string", "description": "Relative file path"}},
    ),
    function_tool(
        "listFiles",
        "Lists all files and directories inside a website project.",
        {
            "path": {
                "type": "string",
                "description": "Relative directory path, for example brewlab",
            }
        },
    ),
]

WEBSITE_FUNCTIONS = {
    "createDirectory": create_directory,
    "writeFile": write_file,
    "readFile": read_file,
    "listFiles": list_files,
}
