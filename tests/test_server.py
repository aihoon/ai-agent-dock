"""C92 서버와 터미널 client: 실제 uvicorn을 스레드로 띄우고 가짜 모델로 왕복한다(attach 연결은 끝나지 않는 스트림이라 TestClient로는 못 본다)."""

import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fakes import TEST_CONFIG, FakeLLM, final, tool_call
from langgraph.checkpoint.memory import InMemorySaver

from ai_agent_dock.core.agents import AgentSpec
from ai_agent_dock.core.hitl.clarify import CANCELLED
from ai_agent_dock.core.llm import Tool, ToolCall, ToolMessage
from ai_agent_dock.engine import Engine
from ai_agent_dock.server.app import ServerIO, create_app
from ai_agent_dock.server.client import TerminalClient

MAIN_SPEC = AgentSpec(name="main", description="대화", tools=("*",), body="너는 도우미다.", path=Path("main"))


def danger_tool(ran):
    return Tool(name="danger", description="위험", parameters={"type": "object", "properties": {}}, read_only=False, func=lambda: ran.append(1) or "ok")


@pytest.fixture
def serve(tmp_path):
    servers = []

    def start(responses, answer_timeout=5.0, **kw):
        llm = FakeLLM(responses, repeat_last=True)
        engine = Engine(llm_config=TEST_CONFIG, agents={"main": MAIN_SPEC}, root=tmp_path, llm=llm, saver=InMemorySaver(), stream=True, **kw)
        server = uvicorn.Server(uvicorn.Config(None, port=0, log_level="error"))
        server.config.app = create_app(engine, answer_timeout=answer_timeout, stopping=lambda: server.should_exit)
        start.thread = threading.Thread(target=server.run, daemon=True)
        start.thread.start()
        while not server.started:
            time.sleep(0.01)
        servers.append(server)
        start.server = server
        return f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}", llm

    yield start
    for server in servers:
        server.should_exit = True


def make_client(url, inputs=()):
    """inputs: 입력 줄 목록이나 함수(prompt → 답). 화면 출력은 client.screen에 모인다."""
    queue = list(inputs) if not callable(inputs) else None
    screen = []
    client = TerminalClient(httpx.Client(base_url=url, timeout=30), input_fn=inputs if queue is None else lambda prompt: queue.pop(0), write=screen.append)
    client.screen = screen
    return client


def text(client):
    return "".join(client.screen)


def wait_until(check, seconds=3.0):
    end = time.time() + seconds
    while not (ok := check()) and time.time() < end:
        time.sleep(0.02)
    return ok


def test_health_new_session_and_a_streamed_turn(serve):
    url, _ = serve([final("안녕하세요")])
    client = make_client(url)
    assert "fake:fake-model" in client.health()
    session = client.new_session()
    assert client.attach(session) is None and not client.resumed
    client.turn("안녕")
    assert "안녕하세요\n" in text(client)


def test_a_session_in_use_is_refused_until_its_terminal_leaves(serve):  # Q10-4
    url, _ = serve([final("답")])
    first, second = make_client(url), make_client(url)
    session = first.new_session()
    assert first.attach(session) is None
    assert second.attach(session) == f"세션 {session}은 다른 터미널에서 사용 중입니다"
    first.leave()
    assert wait_until(lambda: second.attach(session) is None)
    assert second.attach("없는-세션") == "없는 세션입니다: 없는-세션"
    assert second.attach("..%2Fmemory") == "없는 세션입니다: ..%2Fmemory"


def test_turns_need_the_lease_and_run_one_at_a_time_per_session(serve):  # Q10
    url, _ = serve([tool_call("c1", "ask_user", question="어디에?"), final("끝")])
    statuses = []

    def answer(prompt):  # 질문을 기다리는 동안 같은 세션에 또 보내면 409, 표 없이 보내면 403
        statuses.append(httpx.post(f"{url}/sessions/{client.session}/turns", json={"line": "또"}, headers={"X-Dock-Token": client.token}).status_code)
        statuses.append(httpx.post(f"{url}/sessions/{client.session}/turns", json={"line": "또"}).status_code)
        return "여기"

    client = make_client(url, answer)
    client.attach(client.new_session())
    client.turn("해 줘")
    assert statuses == [409, 403] and "끝" in text(client)


def test_tool_approval_and_question_round_trip(serve):
    ran = []
    url, llm = serve([tool_call("c1", "ask_user", question="어디에?"), tool_call("c2", "danger"), final("끝")], mcp_tools={"fake": [danger_tool(ran)]})
    client = make_client(url, ["여기", "1"])
    client.attach(client.new_session())
    client.turn("해 줘")
    assert ran == [1] and "[승인 요청] danger" in text(client) and "끝" in text(client)
    assert any(isinstance(m, ToolMessage) and m.content == "여기" for m in llm.calls[1])


def test_denied_approval_does_not_run_the_tool(serve):
    ran = []
    url, _ = serve([tool_call("c1", "danger"), final("안 했습니다")], mcp_tools={"fake": [danger_tool(ran)]})
    client = make_client(url, ["2"])
    client.attach(client.new_session())
    client.turn("해 줘")
    assert ran == [] and "안 했습니다" in text(client)


def test_leaving_while_a_question_waits_cancels_it(serve):  # Q13
    url, llm = serve([tool_call("c1", "ask_user", question="어디에?"), final("끝")])

    def leave_then_answer(prompt):
        client.leave()
        time.sleep(0.3)
        return "늦은 답"

    client = make_client(url, leave_then_answer)
    client.attach(client.new_session())
    client.turn("해 줘")
    assert any(isinstance(m, ToolMessage) and m.content == CANCELLED for m in llm.calls[1])


def test_reattaching_resumes_the_saved_session(serve):  # Q10-8-2
    url, _ = serve([final("첫 답")])
    first = make_client(url)
    session = first.new_session()
    first.attach(session)
    first.turn("첫 질문")
    first.leave()
    again = make_client(url)
    assert wait_until(lambda: again.attach(session) is None) and again.resumed
    again.turn("/history")
    assert "첫 질문" in text(again)


def test_run_shows_the_session_id_and_switches_sessions(serve):  # Q10-8
    url, _ = serve([final("답")])
    other = make_client(url)
    busy = other.new_session()
    other.attach(busy)
    client = make_client(url, ["/session-new", f"/session {busy}", "/exit"])
    assert client.run() == 0
    lines = text(client).splitlines()
    created = [line for line in lines if line.startswith("세션 ") and line.endswith("(새로 만듦)")]
    assert len(created) == 2 and created[0] != created[1]
    assert f"세션 {busy}은 다른 터미널에서 사용 중입니다" in lines


def test_run_without_a_server_says_how_to_start_it():
    client = make_client("http://127.0.0.1:9")
    assert client.run() == 1 and "uv run agent-dock-server" in text(client)


def test_server_io_gives_up_on_timeout_and_cancel():  # Q11, Q12
    io = ServerIO(timeout=0.05)
    events = []
    io.emit = events.append
    call = ToolCall(id="c1", name="danger", arguments={})
    assert io.approve(call, None, None).kind == "deny" and io.ask("[질문] 어디에?\n> ") is None
    assert [e["event"] for e in events] == ["approval", "question"]

    io = ServerIO(timeout=5)
    io.emit = events.append
    got = []
    worker = threading.Thread(target=lambda: got.append(io.confirm("지울까요?")))
    worker.start()
    assert wait_until(lambda: io.pending)
    io.cancel_all()
    worker.join(1)
    assert got == [False]
    assert io.answer("없는-id", "y") is False


def test_two_sessions_wait_on_questions_at_the_same_time(serve):  # Q10: 세션마다 턴이 동시에 돈다
    url, _ = serve([tool_call("c1", "ask_user", question="어디에?"), tool_call("c2", "ask_user", question="어디에?"), final("끝")])
    both_waiting = threading.Barrier(2, timeout=3)  # 턴이 하나씩만 돌면 두 질문이 함께 기다릴 수 없어 시간 초과로 깨진다.

    def answer(prompt):
        both_waiting.wait()
        return "여기"

    clients = [make_client(url, answer), make_client(url, answer)]
    for client in clients:
        client.attach(client.new_session())
    workers = [threading.Thread(target=client.turn, args=("해 줘",)) for client in clients]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(5)
    assert not both_waiting.broken and all("끝" in text(client) for client in clients)


def test_after_cancel_later_waits_in_the_same_turn_end_at_once():  # 리뷰 R1: 끊긴 뒤 승인마다 ANSWER_TIMEOUT을 기다리지 않는다
    io = ServerIO(timeout=5)
    io.emit = lambda event: None
    io.cancel_all()
    started = time.time()
    assert io.approve(ToolCall(id="c1", name="danger", arguments={}), None, None).kind == "deny" and io.ask("어디에?") is None
    assert time.time() - started < 1


def test_a_lost_lease_reattaches_and_runs_the_turn(serve):  # 리뷰 R2: 서버 재시작이나 끊김 뒤에도 갇히지 않는다
    url, _ = serve([final("답")])
    client = make_client(url)
    client.attach(client.new_session())
    client.turn("처음")
    client._lease.close()  # 연결이 끊김(client는 모름)
    assert wait_until(lambda: httpx.get(f"{url}/health").json()["attached"] == 0)
    client.turn("다시")
    assert "다시 붙습니다" in text(client) and text(client).count("답\n") == 2


def test_the_server_stops_while_a_terminal_is_attached(serve):  # T8 5-2: attach 연결이 열려 있어도 Ctrl+C로 꺼진다
    url, _ = serve([final("답")])
    client = make_client(url)
    client.attach(client.new_session())
    serve.server.should_exit = True  # Ctrl+C와 같다
    assert wait_until(lambda: not serve.thread.is_alive(), seconds=5)  # 서버의 run()이 끝났다
