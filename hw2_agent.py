"""Агент, который создаёт файлы через LLM и инструмент ``write_file``.

У LLM нет доступа к диску. По протоколу function calling модель присылает не
текст, а вызов функции (имя + аргументы); код исполняет его и возвращает
результат. Цикл: модель → вызов → результат → ответ.

Запуск: ``python hw2_agent.py --question "..."``. Нужен любой
OpenAI-совместимый endpoint (например, LM Studio); сторонних библиотек нет.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from hw2_tool import TOOL_NAME, WRITE_FILE_SCHEMA, InvalidArguments, ToolError, write_file

DEFAULT_QUESTION = "Создай файл hello.py, который печатает «Hello, world!»."
DEFAULT_BASE_URL = "http://127.0.0.1:1234/v1"  # LM Studio
DEFAULT_MODEL = "qwen/qwen3.5-9b"  # пример: укажи модель своего провайдера
DEFAULT_API_KEY_ENV = "HW2_API_KEY"
MAX_TOOL_ROUNDS = 4
REQUEST_TIMEOUT_SECONDS = 60
TEMP_DIR_PREFIX = "hw2-"
ROUNDS_EXHAUSTED = "Лимит раундов исчерпан: модель не дала финальный ответ."
TOOL_FIELDS = frozenset({"path", "content"})
# Аргументы в журнале шагов обрезаем: содержимое файла может быть длинным.
ARGUMENTS_PREVIEW_CHARS = 200

SYSTEM_PROMPT = (
    "Ты — помощник разработчика. У тебя нет доступа к диску: файлы создавай "
    "только инструментом write_file. После успешной записи назови путь и число "
    "строк. Если пришла ошибка, прочитай подсказку и исправь путь один раз. "
    "Содержимое пиши целиком: файл перезаписывается, а не дополняется."
)


class LLMError(Exception):
    """Сервис модели недоступен или прислал не тот формат, который мы ждём."""


class LLMClient:
    """Минимальный клиент OpenAI-совместимого ``/chat/completions``."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        timeout: float = REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Вернуть ``message`` из ответа: текст и/или ``tool_calls``."""
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            payload["tools"] = list(tools)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                message = json.loads(response.read())["choices"][0]["message"]
            if not isinstance(message, dict):
                raise TypeError("message — не объект")
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"LLM не ответила: {exc}") from exc
        return message


def execute_tool(name: str, arguments: Mapping[str, Any], root: Path) -> dict[str, Any]:
    """Исполнить вызов и вернуть результат — успех или ошибку.

    Ошибка здесь — часть контракта, а не сбой программы: модель должна увидеть
    код и подсказку, чтобы исправить аргументы.
    """
    if name != TOOL_NAME:
        return {
            "ok": False,
            "error": {
                "code": "unknown_tool",
                "message": f"неизвестный инструмент «{name}»",
                "hint": f"доступен только {TOOL_NAME}",
            },
        }
    unknown = sorted(set(arguments) - TOOL_FIELDS)
    if unknown:
        return {
            "ok": False,
            "error": {
                "code": "invalid_arguments",
                "message": f"лишние аргументы: {', '.join(unknown)}",
                "hint": "нужны только path и content",
            },
        }
    try:
        return write_file(root, arguments.get("path"), arguments.get("content"))
    except ToolError as exc:
        return exc.as_payload()


def _arguments_of(call: Mapping[str, Any]) -> dict[str, Any] | None:
    """Аргументы вызова — JSON-строка; вернуть None, если это не объект."""
    function = call.get("function")
    try:
        arguments = json.loads(function["arguments"])
    except (KeyError, TypeError, ValueError):
        return None
    return arguments if isinstance(arguments, dict) else None


def _assistant_message(
    message: Mapping[str, Any],
    calls: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Оставить от ответа модели только поля протокола OpenAI."""
    return {
        "role": "assistant",
        "content": message.get("content") or "",
        "tool_calls": [dict(call) for call in calls],
    }


def _preview(arguments: Mapping[str, Any] | None) -> str:
    """Аргументы вызова одной строкой — содержимое файла может быть длинным."""
    if arguments is None:
        return "не JSON"
    text = json.dumps(dict(arguments), ensure_ascii=False)
    return text if len(text) <= ARGUMENTS_PREVIEW_CHARS else text[:ARGUMENTS_PREVIEW_CHARS] + "…"


def run_agent(
    client: LLMClient,
    root: Path,
    question: str,
    *,
    max_rounds: int = MAX_TOOL_ROUNDS,
    log: Callable[[str], None] = print,
) -> str:
    """Цикл «модель → инструмент → результат → модель» до текстового ответа.

    На последнем раунде инструменты не передаются: модель обязана ответить
    текстом, иначе слабая модель зациклится на вызовах.
    """
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    for round_no in range(1, max_rounds + 1):
        tools = [WRITE_FILE_SCHEMA] if round_no < max_rounds else None
        message = client.chat(messages, tools=tools)
        calls = message.get("tool_calls") or []
        text = (message.get("content") or "").strip()
        if not calls:
            text = text or "Модель вернула пустой ответ."
            log(f"[assistant] {text}")
            return text
        if tools is None:
            # Инструменты на последнем раунде не передавались, поэтому вызов
            # после лимита не исполняем: модель уже обязана была ответить.
            log(f"[agent] {ROUNDS_EXHAUSTED}")
            return ROUNDS_EXHAUSTED
        messages.append(_assistant_message(message, calls))
        for call in calls:
            function = call.get("function") or {}
            name = str(function.get("name") or "")
            arguments = _arguments_of(call)
            log(f"[assistant] → {name}({_preview(arguments)})")
            if arguments is None:
                payload = InvalidArguments(
                    "аргументы вызова — не JSON-объект",
                    hint="передай JSON-объект с полями path и content",
                ).as_payload()
            else:
                payload = execute_tool(name, arguments, root)
            # Модель читает ровно эту строку — результат или ошибка.
            log(f"[tool] {json.dumps(payload, ensure_ascii=False)}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", ""),
                    "content": json.dumps(payload, ensure_ascii=False),
                }
            )
    log(f"[agent] {ROUNDS_EXHAUSTED}")
    return ROUNDS_EXHAUSTED


def list_workspace_files(root: Path) -> list[str]:
    """Все файлы рабочей папки: относительный путь и число строк."""
    rows: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        try:
            lines = len(path.read_text(encoding="utf-8").splitlines())
        except (OSError, UnicodeDecodeError):
            continue
        rows.append(f"{relative} — {lines} стр.")
    return rows


def _configure_stdio() -> None:
    """UTF-8 для stdout/stderr: под Windows кириллица и «кавычки» иначе ломаются."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (OSError, ValueError):
            # Поток перенаправлен или закрыт — остаёмся в его текущей кодировке.
            pass


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Агент, который пишет файлы через LLM")
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="что должен сделать агент")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="рабочая папка (по умолчанию — новая временная)",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-совместимый endpoint")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="имя модели у провайдера")
    parser.add_argument(
        "--api-key-env",
        default=DEFAULT_API_KEY_ENV,
        help="имя переменной окружения с ключом (локальному LM Studio ключ не нужен)",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=MAX_TOOL_ROUNDS,
        help="сколько раз максимум спрашивать модель",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio()
    args = _parse_args(argv)
    if args.max_rounds < 1:
        print("--max-rounds должен быть ≥ 1", file=sys.stderr)
        return 2
    root = (args.root or Path(tempfile.mkdtemp(prefix=TEMP_DIR_PREFIX))).resolve()
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"рабочая папка: {exc}", file=sys.stderr)
        return 2

    print(f"Вопрос: {args.question}")
    print(f"Рабочая папка: {root}")
    print(f"Модель: {args.model} ({args.base_url})")
    client = LLMClient(args.base_url, args.model, os.environ.get(args.api_key_env))
    try:
        answer = run_agent(client, root, args.question, max_rounds=args.max_rounds)
    except LLMError as exc:
        print(f"LLM: {exc}", file=sys.stderr)
        return 1
    finally:
        files = list_workspace_files(root)
        if files:
            print("\nФайлы в рабочей папке:")
            for row in files:
                print(f"  {row}")
    # Лимит раундов — не успех: сценарий не дошёл до финального ответа модели.
    return 1 if answer == ROUNDS_EXHAUSTED else 0


if __name__ == "__main__":
    raise SystemExit(main())
