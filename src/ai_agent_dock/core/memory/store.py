"""장기 메모리: 번호 목록으로 저장한다(C9 D16~D19).

글로벌 메모리는 data/memory.md(한 줄에 메모 하나, "1. 내용")이고 사용자가 파일을 직접 고친다(C92 Q10-5).
세션 메모리와 세션 교훈은 파일 없이 ListStore에 두고 세션 파일에 함께 저장한다(C92 Q10-6, Q10-7).
"""

from __future__ import annotations

import re
from pathlib import Path

NUMBERED = re.compile(r"^\s*\d+\.\s*")
MEMORY_HEAD = "사용자가 남긴 장기 메모리(기억할 사실):"


def build_memory_index(items: list[str]) -> str:
    """시스템 프롬프트에 넣을 메모리 목록. 메모리가 없으면 빈 문자열."""
    if not items:
        return ""
    return MEMORY_HEAD + "\n" + "\n".join(f"- {item}" for item in items)


class MemoryStore:
    def __init__(self, path: Path):
        self.path = path

    def items(self) -> list[str]:
        if not self.path.is_file():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [NUMBERED.sub("", line).strip() for line in lines if line.strip()]

    def _write(self, items: list[str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("".join(f"{n}. {text}\n" for n, text in enumerate(items, start=1)), encoding="utf-8")

    def add(self, text: str) -> int:
        """맨 끝에 더하고 새 번호를 돌려준다. 줄바꿈은 한 칸 띄어쓰기로 바꾼다(한 줄에 메모 하나)."""
        text = " ".join(text.split())
        if not text:
            raise ValueError("메모 내용이 비어 있습니다.")
        items = [*self.items(), text]
        self._write(items)
        return len(items)

    def replace(self, items: list[str]) -> None:
        self._write(list(items))

    def remove(self, number: int) -> str:
        """번호의 메모를 지우고 그 내용을 돌려준다. 남은 메모는 번호를 다시 매긴다."""
        items = self.items()
        if not 1 <= number <= len(items):
            raise ValueError(f"없는 번호입니다: {number} (1~{len(items)})")
        removed = items.pop(number - 1)
        self._write(items)
        return removed


class ListStore(MemoryStore):
    """파일 없는 메모 목록(세션 메모리, 세션 교훈, C92). 세션 파일에 함께 저장한다."""

    def __init__(self, items: list[str] | None = None):
        self.path = None
        self._items = list(items or [])

    def items(self) -> list[str]:
        return list(self._items)

    def _write(self, items: list[str]) -> None:
        self._items = list(items)
