"""터미널 입출력(C92): open_session 의 io 를 print 와 input 으로. 서버 없는 채팅(examples/chat.py)과 터미널 client 가 쓴다."""

from __future__ import annotations

import sys
from collections.abc import Callable

from ..core.hitl import Approval, ask_in_terminal
from ..core.llm import ToolCall


def ask_workflow_approval(input_fn: Callable[[str], str] = input, print_fn: Callable[[str], None] = print) -> str | None:
    """워크플로 승인 메뉴(C10 D7). 엔터나 입력 끝이면 None(승인 대기로 남긴다)."""
    print_fn("  1) 승인\n  2) 거부\n  3) 다르게 요청(이유 입력)")
    try:
        choice = input_fn("> ").strip()
        if choice == "1":
            return "approve"
        if choice == "2":
            return "reject"
        if choice == "3":
            return "revise:" + input_fn("무엇을 고칠까요? ").strip()
    except (EOFError, KeyboardInterrupt):
        print_fn("")
    return None


class TerminalIO:
    """터미널의 io. 서버 없는 채팅은 그대로, 터미널 client는 자기 입력과 출력 함수를 넘겨 승인 메뉴와 질문을 같은 화면으로 묻는다."""

    def __init__(self, input_fn: Callable[[str], str] = input, print_fn: Callable[[str], None] = print, interactive: bool | None = None):
        self.input, self.print = input_fn, print_fn
        self.interactive = sys.stdin.isatty() if interactive is None else interactive  # 승인을 물을 수 있는지(파이프 입력이면 거부)

    def line(self, text: str) -> None:
        self.print(text)

    out = line

    def delta(self, text: str) -> None:
        print(text, end="", flush=True)

    def approve(self, call: ToolCall, notice: str | None, agent: str | None) -> Approval:
        return ask_in_terminal(call, interactive=self.interactive, input_fn=self.input, print_fn=self.print, notice=notice, agent=agent)

    def ask(self, prompt: str) -> str:
        return self.input(prompt)

    def confirm(self, question: str) -> bool:
        return self.input(f"{question} (y/N): ").strip().lower() == "y"

    def workflow_decision(self) -> str | None:
        return ask_workflow_approval(self.input, self.print)
