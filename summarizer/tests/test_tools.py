import io
from contextlib import contextmanager

import pytest

from summarizer import tools


# --- calculate -------------------------------------------------------------

@pytest.mark.parametrize(
    ("operation", "a", "b", "expected"),
    [
        ("add", 2, 3, 5),
        ("subtract", 10, 4, 6),
        ("multiply", 6, 7, 42),
        ("divide", 9, 2, 4.5),
        ("mod", 10, 3, 1),
        ("power", 2, 10, 1024),
    ],
)
def test_calculate(operation, a, b, expected) -> None:
    assert tools.calculate(operation, a, b) == expected


@pytest.mark.parametrize("operation", ["divide", "mod"])
def test_calculate_by_zero_raises(operation) -> None:
    with pytest.raises(ValueError):
        tools.calculate(operation, 1, 0)


def test_calculate_unknown_operation_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        tools.calculate("sqrt", 1, 2)


# --- HTTP tools (urlopen faked, no network) --------------------------------

def _fake_urlopen(captured: dict, body: str = '{"ok": true}'):
    @contextmanager
    def fake(url, timeout):
        captured["url"] = url
        captured["timeout"] = timeout
        yield io.BytesIO(body.encode())

    return fake


def test_current_weather_requires_key(settings) -> None:
    settings.WEATHER_API_KEY = ""
    with pytest.raises(ValueError, match="WEATHER_API_KEY"):
        tools.current_weather("Delhi")


def test_current_weather_calls_api(settings, monkeypatch) -> None:
    settings.WEATHER_API_KEY = "test-key"
    captured: dict = {}
    monkeypatch.setattr(tools, "urlopen", _fake_urlopen(captured, '{"temp_c": 30}'))

    assert tools.current_weather("New Delhi") == '{"temp_c": 30}'
    assert captured["url"].startswith("https://api.weatherapi.com/v1/current.json?")
    assert "q=New+Delhi" in captured["url"]
    assert "key=test-key" in captured["url"]
    assert captured["timeout"] == tools.HTTP_TIMEOUT_SECONDS


def test_get_exchange_rate_calls_api(monkeypatch) -> None:
    captured: dict = {}
    monkeypatch.setattr(tools, "urlopen", _fake_urlopen(captured, '{"rate": 85.1}'))

    assert tools.get_exchange_rate("usd", "inr") == '{"rate": 85.1}'
    assert captured["url"] == "https://api.frankfurter.dev/v2/rate/USD/INR"


# --- website file tools (sandboxed to a temp dir) --------------------------

@pytest.fixture
def workspace(settings, tmp_path):
    settings.WEBSITE_WORKSPACE = tmp_path
    return tmp_path


@pytest.mark.parametrize("bad_path", ["../outside.txt", "site/../../x", "/etc/passwd"])
def test_safe_path_blocks_escape(workspace, bad_path) -> None:
    with pytest.raises(ValueError, match="outside"):
        tools.safe_path(bad_path)


def test_file_tools_round_trip(workspace) -> None:
    assert tools.create_directory("brewlab") == "Directory created successfully: brewlab"
    tools.write_file("brewlab/index.html", "<h1>Hi</h1>")
    tools.write_file("brewlab/css/style.css", "h1 {}")  # parent dir auto-created

    assert tools.read_file("brewlab/index.html") == "<h1>Hi</h1>"
    assert tools.list_files("brewlab").splitlines() == [
        "brewlab/css",
        "brewlab/css/style.css",
        "brewlab/index.html",
    ]


def test_list_files_missing_dir(workspace) -> None:
    assert tools.list_files("nope") == "Directory does not exist: nope"


def test_write_file_cannot_escape(workspace) -> None:
    with pytest.raises(ValueError):
        tools.write_file("../evil.txt", "x")
    assert not (workspace.parent / "evil.txt").exists()


# --- schemas ---------------------------------------------------------------

def test_every_tool_schema_has_a_function() -> None:
    assert {t["name"] for t in tools.CHAT_TOOLS} == set(tools.CHAT_FUNCTIONS)
    assert {t["name"] for t in tools.WEBSITE_TOOLS} == set(tools.WEBSITE_FUNCTIONS)
    for schema in tools.CHAT_TOOLS + tools.WEBSITE_TOOLS:
        assert schema["type"] == "function"
        assert schema["strict"] is True
        params = schema["parameters"]
        assert params["required"] == list(params["properties"])
        assert params["additionalProperties"] is False
