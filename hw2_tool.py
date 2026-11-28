"""Инструмент агента ``write_file`` — создать или полностью переписать файл.

LLM не умеет писать на диск: она присылает путь и содержимое, а пишет код — и
только внутри рабочей папки. Ошибка инструмента не роняет цикл: модель получает
её обратно с кодом и подсказкой и может исправить аргументы.

Схема функции лежит в ``schema.json`` рядом с этим файлом: код читает её и
передаёт модели в поле ``tools``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

TOOL_NAME = "write_file"
SCHEMA_PATH = Path(__file__).with_name("schema.json")
WRITE_FILE_SCHEMA: dict[str, Any] = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

OUTSIDE_MESSAGE = "путь вне рабочей папки"
OUTSIDE_HINT = "путь — относительный, внутри рабочей папки; '..' и абсолютные пути запрещены"
DIRECTORY_MESSAGE = "нельзя записать файл в папку"
DIRECTORY_HINT = "укажи имя файла, а не папку"
FILESYSTEM_HINT = "проверь путь: он не должен проходить через существующий файл"


class ToolError(Exception):
    """Ошибка инструмента, которую модель увидит как результат вызова.

    ``code`` — короткий машинный код для реакции, ``hint`` — что поправить.
    """

    code = "tool_error"

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.hint = hint

    def as_payload(self) -> dict[str, Any]:
        """Ошибка для модели: JSON с кодом, сообщением и подсказкой."""
        payload: dict[str, Any] = {"ok": False, "error": {"code": self.code, "message": str(self)}}
        if self.hint:
            payload["error"]["hint"] = self.hint
        return payload


class InvalidArguments(ToolError):
    """Аргументы не соответствуют схеме функции."""

    code = "invalid_arguments"


class WorkspaceError(ToolError):
    """Путь выходит за рабочую папку или указывает на саму папку."""

    code = "workspace_error"


class FilesystemError(ToolError):
    """Диск отказал: путь занят файлом, нет прав, недопустимые символы."""

    code = "filesystem_error"


def _target(root: Path, path: str) -> Path:
    """Перевести относительный ``path`` в абсолютный путь внутри ``root``."""
    relative = Path(path)
    if relative.is_absolute() or ".." in relative.parts:
        raise WorkspaceError(f"{OUTSIDE_MESSAGE}: {path}", hint=OUTSIDE_HINT)
    target = (root / relative).resolve()
    if target == root or target.is_dir():
        raise WorkspaceError(DIRECTORY_MESSAGE, hint=DIRECTORY_HINT)
    if not target.is_relative_to(root):
        # Симлинк внутри папки может указывать наружу — это тоже выход за границы.
        raise WorkspaceError(f"{OUTSIDE_MESSAGE}: {path}", hint=OUTSIDE_HINT)
    return target


def write_file(root: Path, path: str, content: str) -> dict[str, Any]:
    """Записать UTF-8 файл внутри ``root`` и вернуть относительный путь и число строк.

    Родительские папки создаются автоматически, но только внутри ``root``:
    выход за её границы — ``WorkspaceError``, отказ диска — ``FilesystemError``.
    """
    if not isinstance(path, str) or not path.strip():
        raise InvalidArguments(
            "path обязателен: непустая строка",
            hint='пример: {"path": "hello.py", "content": "print(\'hi\')"}',
        )
    if not isinstance(content, str):
        raise InvalidArguments(
            f"content — строка, получено {type(content).__name__}",
            hint="содержимое файла передаётся целиком, одной строкой",
        )
    try:
        root = root.resolve()
        target = _target(root, path.strip())
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except (OSError, ValueError) as exc:
        # Отказ диска — результат для модели, а не падение цикла.
        raise FilesystemError(str(exc), hint=FILESYSTEM_HINT) from None
    return {
        "ok": True,
        "file": {
            "path": target.relative_to(root).as_posix(),
            "lines": len(content.splitlines()),
        },
    }
