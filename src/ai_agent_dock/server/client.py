"""터미널 client(C92): uv run agent-dock. 서버에 붙어 지금 채팅과 같은 화면으로 대화한다.

  uv run agent-dock                       # 새 세션을 만들고 그 번호를 보여 준다
  uv run agent-dock --session 세션번호    # 그 세션에 바로 붙는다. 다른 터미널이 쓰는 중이면 알리고 끝낸다(Q10-8-2)
세션을 쓰는 동안 attach 연결 하나를 열어 둔다. 이 연결이 세션 소유이고, 끊기면 서버가 세션을 놓아준다(Q10-4).
/exit, /help, /session 세션번호, /session-new는 client가 처리하고 나머지 입력은 서버의 턴으로 보낸다.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from collections.abc import Callable, Iterator

import httpx

from ..core.llm import ToolCall
from ..env import env_str
from ..engine.engine import HELP, opened_line
from ..engine.terminal import TerminalIO


def _stdout(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def events(lines: Iterator[str]) -> Iterator[dict]:
    """SSE 줄에서 이벤트(data: JSON)만 꺼낸다. ping(: 줄)과 빈 줄은 건너뛴다."""
    for line in lines:
        if line.startswith("data: "):
            yield json.loads(line[len("data: ") :])


def _drain(stream: Iterator[dict]) -> None:
    """attach 연결의 ping을 읽어 버린다. leave()가 연결을 닫으면 끝난다."""
    try:
        for _ in stream:
            pass
    except Exception:  # 닫힌 연결을 읽으면 오류가 난다. 놓아주는 중이니 무시한다.
        pass


class TerminalClient:
    def __init__(self, http: httpx.Client, *, input_fn: Callable[[str], str] = input, write: Callable[[str], None] = _stdout):
        self.http, self.input, self.write = http, input_fn, write
        self.session: str | None = None
        self.token: str | None = None
        self.resumed = False
        self._lease: httpx.Response | None = None  # attach 연결
        self.open = False  # 글자 조각을 쓰다 줄바꿈을 아직 못 한 상태
        self.menus = TerminalIO(input_fn, self.say, interactive=True)  # 승인 메뉴와 질문은 서버 없는 채팅과 같은 화면

    def say(self, text: str) -> None:
        self.end_line()
        self.write(text + "\n")

    def end_line(self) -> None:
        if self.open:
            self.write("\n")
            self.open = False

    def _auth(self) -> dict:
        return {"X-Dock-Token": self.token or ""}

    def health(self) -> str:
        h = self.http.get("/health").raise_for_status().json()
        docs = "켜짐" if h["docs"] else "꺼짐"
        return f"서버 {self.http.base_url}: {h['provider']}:{h['model']}, 에이전트 {h['agents']}개, Tool {h['tools']}개, 문서 검색 {docs}"

    def new_session(self) -> str:
        return self.http.post("/sessions").raise_for_status().json()["id"]

    def attach(self, session_id: str) -> str | None:
        """세션에 붙는다. 붙으면 None, 못 붙으면 그 이유. 붙으면 전에 쓰던 세션은 놓아준다."""
        response = self.http.send(self.http.build_request("GET", f"/sessions/{session_id}/attach"), stream=True)
        if response.status_code != 200:
            response.close()
            if response.status_code == 409:
                return f"세션 {session_id}은 다른 터미널에서 사용 중입니다"
            if response.status_code == 404:
                return f"없는 세션입니다: {session_id}"
            return f"세션에 붙지 못했습니다: HTTP {response.status_code}"
        stream = events(response.iter_lines())
        first = next(stream)
        self.leave()
        self.session, self.token, self.resumed, self._lease = session_id, first["token"], first["resumed"], response
        threading.Thread(target=_drain, args=(stream,), daemon=True).start()
        return None

    def leave(self) -> None:
        """attach 연결을 닫는다. 서버가 세션을 놓아준다."""
        if self._lease is not None:
            self._lease.close()
            self._lease = None

    def cancel(self) -> None:
        self.http.post(f"/sessions/{self.session}/cancel", headers=self._auth())

    def turn(self, line: str, retry: bool = True) -> None:
        """입력 한 줄을 서버의 턴으로 보내고 이벤트를 화면에 그린다. 세션 연결을 잃었으면 다시 붙고 한 번 더 보낸다."""
        with self.http.stream("POST", f"/sessions/{self.session}/turns", json={"line": line}, headers=self._auth()) as response:
            if retry and response.status_code in (403, 404):  # 연결이 끊겼거나 서버가 다시 켜졌다. 턴은 돌지 않았다(리뷰 R2).
                return self.rejoin(line)
            if response.status_code == 409:
                self.say("이 세션에서 아직 턴이 돌고 있습니다. 끝난 뒤 다시 입력하세요.")
                return
            if response.status_code != 200:
                self.say(f"오류: HTTP {response.status_code} {response.read().decode('utf-8', 'replace')}")
                return
            try:
                for event in events(response.iter_lines()):
                    if event["event"] == "done":
                        break
                    self.render(event)
            except KeyboardInterrupt:  # 모델이 답하는 도중의 Ctrl+C: 기다리는 것만 끝내고 턴은 서버에서 끝까지 돈다(Q12).
                self.cancel()
                self.say("(중단: 기다리던 승인·질문을 거부했습니다. 이 턴은 서버에서 끝까지 돌고 이력에 남습니다)")
        self.end_line()

    def rejoin(self, line: str) -> None:
        """잃은 세션에 다시 붙고 입력을 한 번 더 보낸다."""
        self.say(f"세션 연결이 끊겼습니다. 세션 {self.session}에 다시 붙습니다.")
        problem = self.attach(self.session)
        if problem:
            self.say(f"{problem}. /session-new 로 새 세션을 시작할 수 있습니다.")
            return
        self.turn(line, retry=False)

    def render(self, event: dict) -> None:
        kind = event["event"]
        if kind == "delta":
            self.write(event["text"])
            self.open = not event["text"].endswith("\n")
        elif kind in ("progress", "output"):
            self.say(event["text"])
        elif kind == "error":
            self.say(f"오류: {event['text']}")
        elif kind in ("approval", "question"):
            self.end_line()
            try:
                value = self.reply(event)
            except (EOFError, KeyboardInterrupt):  # 메뉴에서 Ctrl+C나 입력 끝: 기다리는 승인·질문을 모두 거부와 취소로(Q12)
                self.say("")
                self.cancel()
                return
            self.http.post(f"/sessions/{self.session}/answers", json={"id": event["id"], "value": value}, headers=self._auth())  # 404면 이미 시간이 지났다

    def reply(self, event: dict) -> str:
        """승인 메뉴와 질문은 서버 없는 채팅과 같은 화면으로 묻는다."""
        if event["event"] == "question":
            return self.menus.ask(event["prompt"])
        if event["kind"] == "tool":
            call = ToolCall(id="", name=event["tool"], arguments=event["arguments"])
            approval = self.menus.approve(call, event.get("notice"), event.get("agent"))
            return f"{approval.kind}:{approval.reason}"
        if event["kind"] == "confirm":
            return "y" if self.menus.confirm(event["question"]) else "n"
        return self.menus.workflow_decision() or ""  # 빈 답이면 서버가 승인 대기로 남긴다.

    def switch(self, session_id: str) -> None:
        if session_id == self.session:
            self.say(f"이미 세션 {session_id}입니다.")
            return
        problem = self.attach(session_id)
        self.say(problem or opened_line(session_id, self.resumed))

    def run(self, session: str | None = None) -> int:
        try:
            self.say(self.health())
        except httpx.HTTPError as e:
            self.say(f"서버에 연결할 수 없습니다: {self.http.base_url} ({type(e).__name__}). uv run agent-dock-server 로 먼저 띄우세요.")
            return 1
        session = session or self.new_session()
        problem = self.attach(session)
        if problem:
            self.say(problem)
            return 1
        self.say(opened_line(session, self.resumed))
        self.say("대화를 시작합니다. 명령을 보려면 /help 를 입력하세요.")
        try:
            while True:
                try:
                    line = self.input("> ").strip()
                except (EOFError, KeyboardInterrupt):
                    self.say("")
                    break
                name, _, arg = line.partition(" ")
                if not line:
                    continue
                if line == "/exit":
                    break
                if line == "/help":
                    self.say(HELP)
                elif name == "/session-new":
                    self.switch(self.new_session())
                elif name == "/session":
                    self.switch(arg.strip()) if arg.strip() else self.say("사용법: /session 세션번호 (목록은 /sessions)")
                else:
                    self.turn(line)
        finally:
            self.leave()
        return 0


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser(description="AI Agent Dock 터미널 client")
    parser.add_argument("--session", help="이어 갈 세션 번호(전체). 생략하면 새 세션")
    parser.add_argument("--url", default=env_str("DOCK_URL", "http://127.0.0.1:8000"), help="서버 주소(생략하면 .env의 DOCK_URL)")
    args = parser.parse_args()
    raise SystemExit(TerminalClient(httpx.Client(base_url=args.url, timeout=None)).run(args.session))
