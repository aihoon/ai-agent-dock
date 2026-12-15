"""API 서버(C92): engine(build_engine)을 HTTP로 내보인다. 프로세스 하나, 세션마다 턴이 동시에 돈다(턴마다 스레드 하나, Q10).

  GET  /health                  살아 있는지
  GET  /sessions                저장된 세션 목록
  POST /sessions                새 세션 번호
  GET  /sessions/{id}/attach    세션 쓰기 시작. 연결이 열려 있는 동안 이 client가 세션을 갖는다(Q10-4). 첫 이벤트가 표(token)
  POST /sessions/{id}/turns     입력 한 줄(질문이나 /명령) → SSE. 같은 세션에서 턴이 도는 중이면 409
  POST /sessions/{id}/answers   기다리는 승인·질문에 답
  POST /sessions/{id}/cancel    기다리는 승인·질문을 모두 거부와 취소로 끝냄(Q12)
turns, answers, cancel은 X-Dock-Token 머리에 attach의 표를 넣어야 한다(인증이 아니라 터미널 구분용, 인증은 C94).
attach 연결이 끊기면 세션을 놓아주고 기다리던 승인은 거부, 질문은 취소한다(Q13). 턴은 끝까지 돌고 이력에 남는다.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import queue
import threading
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field

from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ..core.hitl import Approval
from ..core.llm import ToolCall
from ..core.observability import new_session_id
from ..core.session.store import SessionStore
from ..env import env_float, env_int, env_str
from ..engine import Engine, EngineSession, build_engine, open_session

log = logging.getLogger("ai_agent_dock.server")
PING = 15.0  # attach 연결에 보내는 빈 줄 간격(초). 프록시가 조용한 연결을 끊지 않게 한다.
TICK = 1.0  # attach 연결이 서버 종료(Ctrl+C)를 확인하는 간격(초)
GRACE = 5.0  # 끌 때 아직 도는 턴을 기다리는 최대 시간(초). 넘으면 uvicorn이 취소한다.
CLIENT_COMMANDS = {"/session", "/session-new"}  # 세션을 바꾸는 명령은 client가 attach로 처리한다(Q10-4).
APPROVALS = {"approve", "deny", "revise"}


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


class ServerIO:
    """open_session의 io를 SSE 이벤트와 HTTP 답으로. 승인·질문은 이벤트를 보내고 답이 올 때까지(최대 timeout초) 턴 스레드가 기다린다."""

    def __init__(self, timeout: float):
        self.timeout = timeout
        self.emit: Callable[[dict], None] = lambda event: None  # 턴마다 그 턴의 SSE 큐로 바꾼다.
        self.pending: dict[str, queue.Queue] = {}  # 답을 기다리는 id → 답을 받을 큐
        self.closed = False  # 취소나 끊김 뒤: 이 턴의 남은 승인·질문은 기다리지 않고 거부와 취소(리뷰 R1). 턴을 시작할 때 푼다.

    def line(self, text: str) -> None:
        self.emit({"event": "progress", "text": text})

    def delta(self, text: str) -> None:
        self.emit({"event": "delta", "text": text})

    def out(self, text: str) -> None:
        self.emit({"event": "output", "text": text})

    def _wait(self, event: dict) -> str | None:
        """이벤트를 보내고 답을 기다린다. 시간 초과나 취소면 None."""
        answer_id = uuid.uuid4().hex[:12]
        box = self.pending[answer_id] = queue.Queue(maxsize=1)
        try:
            if self.closed:  # 등록한 뒤에 봐야 cancel_all과 엇갈려도 놓치지 않는다.
                return None
            self.emit({**event, "id": answer_id})
            return box.get(timeout=self.timeout)
        except queue.Empty:
            return None
        finally:
            self.pending.pop(answer_id, None)

    def answer(self, answer_id: str, value: str | None) -> bool:
        box = self.pending.get(answer_id)
        if box is None:
            return False
        try:
            box.put_nowait(value)
        except queue.Full:  # 같은 id에 두 번 답했다. 첫 답만 쓴다.
            pass
        return True

    def cancel_all(self) -> None:
        self.closed = True
        for answer_id in list(self.pending):
            self.answer(answer_id, None)

    def approve(self, call: ToolCall, notice: str | None, agent: str | None) -> Approval:
        value = self._wait({"event": "approval", "kind": "tool", "tool": call.name, "arguments": call.arguments, "agent": agent, "notice": notice})
        kind, _, reason = (value or "").partition(":")
        return Approval(kind, reason) if kind in APPROVALS else Approval.deny("사용자가 취소했거나 답하지 않아 거부했다")

    def ask(self, prompt: str) -> str | None:
        return self._wait({"event": "question", "prompt": prompt})

    def confirm(self, question: str) -> bool:
        return self._wait({"event": "approval", "kind": "confirm", "question": question}) == "y"

    def workflow_decision(self) -> str | None:
        return self._wait({"event": "approval", "kind": "workflow"}) or None


@dataclass
class Live:
    """서버가 들고 있는 세션 하나."""

    session: EngineSession
    io: ServerIO
    token: str | None = None  # attach한 client의 표. None이면 아무도 쓰지 않는다.
    busy: threading.Lock = field(default_factory=threading.Lock)  # 턴이 도는 중


class Turn(BaseModel):
    line: str


class Answer(BaseModel):
    id: str
    value: str | None = None


def create_app(engine: Engine, *, answer_timeout: float | None = None, stopping: Callable[[], bool] = lambda: False) -> FastAPI:
    """stopping()이 참이면 서버를 끄는 중이다. attach 연결을 닫아야 uvicorn이 끝난다(열린 연결을 기다리므로)."""
    app = FastAPI(title="AI Agent Dock")
    store = SessionStore(engine.sessions_dir)
    timeout = answer_timeout if answer_timeout is not None else env_float("ANSWER_TIMEOUT", 600.0)
    # ponytail: 터미널이 떠난 세션도 서버가 꺼질 때까지 메모리에 남는다(이력 포함). 떠날 때 지우면 끊긴 뒤에도 도는 턴(Q13)과
    # 다시 붙은 세션이 같은 파일에 쓸 수 있다. 세션이 많아지면 턴이 없고 attach도 없는 세션을 시간으로 내보낸다(C94).
    lives: dict[str, Live] = {}
    guard = threading.Lock()  # lives와 표를 바꿀 때

    def live_for(session_id: str) -> Live:
        """서버가 들고 있는 세션. 처음이면 연다(저장된 세션이면 불러온다)."""
        io = ServerIO(timeout)
        live = lives[session_id] = Live(open_session(engine, io, session_id=session_id), io)
        return live

    def owned(session_id: str, token: str | None) -> Live:
        live = lives.get(session_id)
        if live is None:
            raise HTTPException(404, "없는 세션입니다")
        if not token or token != live.token:
            raise HTTPException(403, "이 세션에 attach한 터미널이 아닙니다")
        return live

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "provider": engine.llm_config.provider,
            "model": engine.llm_config.model,
            "agents": len(engine.agents),
            "tools": engine.tool_count,
            "docs": engine.knowledge is not None,
            "attached": sum(live.token is not None for live in list(lives.values())),
            "busy": sum(live.busy.locked() for live in list(lives.values())),
        }

    @app.get("/sessions")
    def sessions() -> list[dict]:
        in_use = {sid for sid, live in list(lives.items()) if live.token}
        return [{"id": r.id, "name": r.name, "turns": r.turns, "updated": r.updated, "in_use": r.id in in_use} for r in store.list()]

    @app.post("/sessions")
    def new_session() -> dict:
        session_id = new_session_id()
        with guard:
            live_for(session_id)
        return {"id": session_id}

    @app.get("/sessions/{session_id}/attach")
    async def attach(session_id: str, request: Request) -> StreamingResponse:
        with guard:
            live = lives.get(session_id)
            if live is None:
                if not store.exists(session_id):
                    raise HTTPException(404, "없는 세션입니다")
                live = live_for(session_id)
            if live.token:
                raise HTTPException(409, "다른 터미널에서 사용 중입니다")
            token = live.token = uuid.uuid4().hex
        log.info("attach %s", session_id)

        async def hold():
            try:
                yield sse({"event": "attached", "token": token, "resumed": store.exists(session_id)})  # 저장된 세션이면 이어 감(Q10-8)
                quiet = 0.0
                while not stopping():  # 쓰기 전에는 끊김을 모르므로 끊김 메시지(http.disconnect)를 직접 기다린다.
                    try:
                        if (await asyncio.wait_for(request.receive(), TICK))["type"] == "http.disconnect":
                            return
                    except TimeoutError:
                        quiet += TICK
                        if quiet >= PING:
                            quiet = 0.0
                            yield ": ping\n\n"
            finally:  # client가 끊었다(/exit, 창 닫기, 강제 종료 모두): 세션을 놓아주고 기다리던 답을 끝낸다.
                with guard:
                    if live.token == token:
                        live.token = None
                live.io.cancel_all()
                log.info("detach %s", session_id)

        return StreamingResponse(hold(), media_type="text/event-stream")

    @app.post("/sessions/{session_id}/turns")
    def turns(session_id: str, turn: Turn, x_dock_token: str | None = Header(default=None)) -> StreamingResponse:
        live = owned(session_id, x_dock_token)
        if not live.busy.acquire(blocking=False):
            raise HTTPException(409, "이 세션에서 턴이 도는 중입니다")
        events: queue.Queue = queue.Queue()
        live.io.emit, live.io.closed = events.put, False
        line = turn.line.strip()

        def work():
            log.info("turn start %s", session_id)
            try:
                if line.split(" ", 1)[0] in CLIENT_COMMANDS:
                    live.io.out("이 명령은 터미널 client가 처리합니다.")
                else:
                    live.session.handle(line)
            except Exception as e:  # 명령 처리 중 예상하지 못한 오류. 질문 턴의 오류는 handle이 output으로 알린다.
                log.exception("turn failed %s", session_id)
                events.put({"event": "error", "text": f"{type(e).__name__}: {e}"})
            finally:
                live.busy.release()
                events.put({"event": "done"})
                log.info("turn end %s", session_id)

        threading.Thread(target=work, name=f"turn-{session_id}", daemon=True).start()

        def stream():
            while True:
                event = events.get()
                yield sse(event)
                if event["event"] == "done":
                    return

        return StreamingResponse(stream(), media_type="text/event-stream")

    @app.post("/sessions/{session_id}/answers", status_code=204)
    def answers(session_id: str, answer: Answer, x_dock_token: str | None = Header(default=None)) -> Response:
        if not owned(session_id, x_dock_token).io.answer(answer.id, answer.value):
            raise HTTPException(404, "기다리는 승인이나 질문이 없습니다")
        return Response(status_code=204)

    @app.post("/sessions/{session_id}/cancel", status_code=204)
    def cancel(session_id: str, x_dock_token: str | None = Header(default=None)) -> Response:
        owned(session_id, x_dock_token).io.cancel_all()
        return Response(status_code=204)

    return app


def main() -> None:
    """uv run agent-dock-server: 시작 7단계를 로그로 보이고 127.0.0.1:8000(SERVER_HOST, SERVER_PORT)에서 연다."""
    import uvicorn
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description="AI Agent Dock 서버")
    parser.add_argument("--provider", help="LLM 제공자(openai, anthropic). 생략하면 .env의 LLM_PROVIDER")
    args = parser.parse_args()
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    with ExitStack() as stack:
        engine = build_engine(stack, provider=args.provider, stream=True)  # client에는 늘 글자 조각으로 보낸다.
        server = uvicorn.Server(uvicorn.Config(None, host=env_str("SERVER_HOST", "127.0.0.1"), port=env_int("SERVER_PORT", 8000), timeout_graceful_shutdown=GRACE))
        server.config.app = create_app(engine, stopping=lambda: server.should_exit)  # Ctrl+C를 받으면 attach 연결을 닫는다.
        try:
            server.run()
        except KeyboardInterrupt:  # uvicorn이 다 끈 뒤 받은 Ctrl+C를 다시 올린다. 정상 종료라 조용히 끝낸다(uvicorn.run과 같다).
            pass
