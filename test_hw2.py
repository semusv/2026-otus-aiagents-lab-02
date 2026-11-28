"""Тесты без сети и ключей: файлы пишутся в temp pytest, ответы модели подменяет сценарий."""

from __future__ import annotations

import io
import json
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from hw2_agent import (
    ROUNDS_EXHAUSTED,
    LLMClient,
    LLMError,
    execute_tool,
    list_workspace_files,
    run_agent,
)
from hw2_tool import (
    TOOL_NAME,
    WRITE_FILE_SCHEMA,
    FilesystemError,
    InvalidArguments,
    WorkspaceError,
    write_file,
)

SCHEMA_PATH = Path(__file__).with_name("schema.json")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path


def test_schema_declares_the_function() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    function = schema["function"]
    parameters = function["parameters"]

    assert schema == WRITE_FILE_SCHEMA
    assert schema["type"] == "function"
    assert function["name"] == TOOL_NAME == "write_file"
    assert parameters["type"] == "object"
    assert parameters["required"] == ["path", "content"]
    assert set(parameters["properties"]) == {"path", "content"}
    assert all(field["type"] == "string" for field in parameters["properties"].values())
    assert parameters["additionalProperties"] is False


def test_schema_keeps_the_project_tool_contract() -> None:
    # Инструмент взят из Spec2App: имя, поля и обязательность — те же.
    developer = pytest.importorskip("spec2app.roles.developer")
    project = developer.WRITE_FILE_TOOL["function"]
    ours = WRITE_FILE_SCHEMA["function"]

    assert ours["name"] == project["name"]
    assert ours["parameters"]["required"] == project["parameters"]["required"]
    assert ours["parameters"]["properties"].keys() == project["parameters"]["properties"].keys()
    assert ours["parameters"]["additionalProperties"] is False


def test_writes_file(root: Path) -> None:
    result = write_file(root, "hello.py", "print('hi')\n")

    assert result == {"ok": True, "file": {"path": "hello.py", "lines": 1}}
    assert (root / "hello.py").read_text(encoding="utf-8") == "print('hi')\n"


def test_creates_parent_directories(root: Path) -> None:
    result = write_file(root, "pkg/mod.py", "X = 1\n")

    assert result["file"]["path"] == "pkg/mod.py"
    assert (root / "pkg" / "mod.py").is_file()


def test_rewrite_replaces_content(root: Path) -> None:
    write_file(root, "a.txt", "старое\n")
    write_file(root, "a.txt", "новое\n")

    assert (root / "a.txt").read_text(encoding="utf-8") == "новое\n"


def test_path_outside_root_is_rejected(root: Path) -> None:
    with pytest.raises(WorkspaceError) as caught:
        write_file(root, "../escape.py", "print('no')")

    assert "вне рабочей папки" in str(caught.value)
    assert ".." in (caught.value.hint or "")
    assert not (root.parent / "escape.py").exists()


def test_absolute_path_is_rejected(root: Path) -> None:
    with pytest.raises(WorkspaceError):
        write_file(root, str(root / "hello.py"), "print('no')")


def test_directory_is_not_a_file(root: Path) -> None:
    (root / "pkg").mkdir()
    with pytest.raises(WorkspaceError) as caught:
        write_file(root, ".", "x")
    with pytest.raises(WorkspaceError):
        write_file(root, "pkg", "x")

    assert "имя файла" in (caught.value.hint or "")


def test_empty_path_and_non_string_content(root: Path) -> None:
    with pytest.raises(InvalidArguments):
        write_file(root, "  ", "x")
    with pytest.raises(InvalidArguments):
        write_file(root, "a.txt", 123)  # type: ignore[arg-type]


def test_filesystem_failure_is_an_observation(root: Path) -> None:
    # Путь проходит через существующий файл: ОС откажет, цикл не должен падать.
    write_file(root, "a.txt", "x")
    with pytest.raises(FilesystemError) as caught:
        write_file(root, "a.txt/b.py", "y")

    payload = execute_tool("write_file", {"path": "a.txt/b.py", "content": "y"}, root)
    assert caught.value.code == "filesystem_error"
    assert payload["error"]["code"] == "filesystem_error"
    assert payload["error"]["hint"]


def test_unknown_tool_and_extra_arguments_are_observations(root: Path) -> None:
    unknown = execute_tool("drop-everything", {}, root)
    extra = execute_tool("write_file", {"path": "a.txt", "content": "x", "force": True}, root)

    assert unknown["error"]["code"] == "unknown_tool"
    assert extra["error"]["code"] == "invalid_arguments"


class FakeHTTP:
    """Подмена ``urllib.request.urlopen``: ответы — по сценарию, запросы — записываются."""

    def __init__(self) -> None:
        self.replies: list[bytes] = []
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: urllib.request.Request, timeout: float) -> io.BytesIO:
        self.requests.append(json.loads(request.data))
        if not self.replies:
            raise AssertionError("FakeHTTP: сценарий закончился")
        return io.BytesIO(self.replies.pop(0))


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> FakeHTTP:
    fake = FakeHTTP()
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return fake


def _chat_body(message: Mapping[str, object], *, finish_reason: str) -> bytes:
    body = {
        "model": "scripted",
        "choices": [{"index": 0, "message": dict(message), "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    return json.dumps(body).encode("utf-8")


def _tool_call(call_id: str, arguments: object) -> bytes:
    return _chat_body(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "write_file", "arguments": json.dumps(arguments)},
                }
            ],
        },
        finish_reason="tool_calls",
    )


def _final(text: str) -> bytes:
    return _chat_body({"role": "assistant", "content": text}, finish_reason="stop")


def _client() -> LLMClient:
    return LLMClient("http://offline.invalid/v1", "scripted")


def test_agent_writes_file_and_answers(root: Path, http: FakeHTTP) -> None:
    http.replies = [
        _tool_call("call-1", {"path": "hello.py", "content": "print('hi')\n"}),
        _final("Создан hello.py, 1 строка."),
    ]
    logs: list[str] = []

    answer = run_agent(_client(), root, "создай hello.py", log=logs.append)

    assert answer == "Создан hello.py, 1 строка."
    assert (root / "hello.py").is_file()
    assert '"path": "hello.py", "lines": 1' in "\n".join(logs)
    assert list_workspace_files(root) == ["hello.py — 1 стр."]

    # Протокол OpenAI: схема — в первом запросе, ответ модели и результат — во втором.
    assert len(http.requests) == 2
    assert http.requests[0]["tools"] == [WRITE_FILE_SCHEMA]
    sent = http.requests[1]["messages"]
    assert sent[-2]["tool_calls"][0]["id"] == "call-1"
    assert sent[-1]["role"] == "tool"
    assert sent[-1]["tool_call_id"] == "call-1"
    assert json.loads(sent[-1]["content"])["file"]["path"] == "hello.py"


def test_agent_recovers_after_tool_error(root: Path, http: FakeHTTP) -> None:
    http.replies = [
        _tool_call("call-1", {"path": "../escape.py", "content": "x"}),
        _tool_call("call-2", {"path": "hello.py", "content": "print('hi')\n"}),
        _final("Готово."),
    ]
    logs: list[str] = []

    answer = run_agent(_client(), root, "создай hello.py", log=logs.append)

    assert answer == "Готово."
    assert (root / "hello.py").is_file()
    assert "workspace_error" in "\n".join(logs)


def test_agent_survives_invalid_json_arguments(root: Path, http: FakeHTTP) -> None:
    http.replies = [_tool_call("call-1", "не JSON"), _final("Исправлено.")]
    logs: list[str] = []

    answer = run_agent(_client(), root, "создай hello.py", log=logs.append)

    assert answer == "Исправлено."
    assert "invalid_arguments" in "\n".join(logs)


def test_agent_stops_at_round_limit(root: Path, http: FakeHTTP) -> None:
    http.replies = [_tool_call("call-1", {"path": "a.txt", "content": "x"})] * 2

    answer = run_agent(_client(), root, "создай a.txt", max_rounds=2, log=lambda _: None)

    assert answer == ROUNDS_EXHAUSTED
    # На последнем раунде инструменты не передаются — и вызов не исполняется.
    assert len(http.requests) == 2
    assert "tools" in http.requests[0]
    assert "tools" not in http.requests[1]
    assert (root / "a.txt").is_file()


def test_network_failure_is_a_readable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: object) -> io.BytesIO:
        raise OSError("Connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)

    with pytest.raises(LLMError, match="LLM не ответила"):
        _client().chat([{"role": "user", "content": "hi"}])
