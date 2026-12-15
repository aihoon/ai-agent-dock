"""C92 composition root: Engine 하나(함께 쓰는 것)에서 세션마다 open_session으로 따로 만든다(Q10, Q10-4~Q10-8)."""

import json
from pathlib import Path


from fakes import TEST_CONFIG, FakeLLM, final, tool_call
from langgraph.checkpoint.memory import InMemorySaver

from ai_agent_dock.core.agents import AgentSpec
from ai_agent_dock.core.hitl import Approval
from ai_agent_dock.core.llm import Tool
from ai_agent_dock.core.retrieval import Knowledge
from ai_agent_dock.core.retrieval.types import Hit
from ai_agent_dock.engine import Engine, Progress, open_session

MAIN_SPEC = AgentSpec(name="main", description="대화", tools=("*",), body="너는 도우미다.", path=Path("main"))


class RecordIO:
    """화면 대신 줄을 모은다. 승인은 늘 승인, 되묻기는 answers에서 꺼낸다."""

    def __init__(self, answers=()):
        self.lines: list[str] = []
        self.answers = list(answers)

    def line(self, text):
        self.lines.append(text)

    def delta(self, text):
        self.lines.append(text)

    def out(self, text):
        self.lines.append(text)

    def approve(self, call, notice, agent):
        return Approval.approve()

    def ask(self, prompt):
        return self.answers.pop(0)

    def confirm(self, question):
        return True

    def workflow_decision(self):
        return None


class FakeDocs:
    def search(self, query, top_k=3):
        return [Hit(cite=f"문서, {query}", section="", text="내용", score=1.0)]


def make_engine(tmp_path, responses, **kw):
    return Engine(
        llm_config=TEST_CONFIG, agents={"main": MAIN_SPEC}, root=tmp_path, llm=FakeLLM(responses, repeat_last=True),
        saver=InMemorySaver(), stream=False, trace=True, **kw,
    )


def test_each_session_gets_its_own_id_tracer_and_citation_record(tmp_path):
    knowledge = Knowledge(store=FakeDocs(), seen=set(), files=1, chunks=1)
    responses = [tool_call("c1", "search_docs", query="가"), final("답 [문서, 가]")]
    engine = make_engine(tmp_path, responses, knowledge=knowledge)
    a, b = open_session(engine, RecordIO()), open_session(engine, RecordIO())
    assert a.id != b.id and a.ctx.tracer is not b.ctx.tracer

    a.handle("질문")
    assert a.ctx.knowledge.seen == {"문서, 가"}
    assert b.ctx.knowledge.seen == set() and knowledge.seen == set()  # 다른 세션과 Dock의 색인은 그대로


def test_handle_runs_a_turn_and_prints_the_answer_and_commands(tmp_path):
    io = RecordIO()
    session = open_session(make_engine(tmp_path, [final("안녕하세요")]), io)
    session.handle("안녕")
    assert "안녕하세요" in io.lines
    session.handle("/없는명령")
    assert any(line.startswith("알 수 없는 명령입니다") for line in io.lines)
    session.handle("/tokens")
    assert any("이력 크기" in line for line in io.lines)


def test_tool_approval_and_questions_go_through_io(tmp_path):
    ran = []
    tool =Tool(name="danger", description="위험", parameters={"type": "object", "properties": {}}, read_only=False, func=lambda: ran.append(1) or "ok")
    responses = [tool_call("c1", "ask_user", question="어디에?"), tool_call("c2", "danger"), final("끝")]
    io = RecordIO(answers=["여기"])
    session = open_session(make_engine(tmp_path, responses, mcp_tools={"fake": [tool]}), io)
    session.handle("해 줘")
    assert ran == [1] and "끝" in io.lines


def test_global_memory_is_read_from_the_file_and_session_memory_stays_in_its_session(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "memory.md").write_text("1. 이름은 훈\n", encoding="utf-8")
    engine = make_engine(tmp_path, [final("답")])
    a, b = open_session(engine, RecordIO()), open_session(engine, RecordIO())
    a.handle("/memory-add 반려견은 콩")

    assert "이름은 훈" in a.ctx.session.config.system_prompt and "반려견은 콩" in a.ctx.session.config.system_prompt
    assert "이름은 훈" in b.ctx.session.config.system_prompt and "반려견은 콩" not in b.ctx.session.config.system_prompt
    assert (tmp_path / "data" / "memory.md").read_text(encoding="utf-8") == "1. 이름은 훈\n"  # 글로벌 파일은 명령으로 바뀌지 않는다


def test_reopening_a_saved_session_restores_history_memory_and_lessons(tmp_path):
    engine = make_engine(tmp_path, [final("첫 답")])
    first = open_session(engine, RecordIO())
    first.handle("첫 질문")
    first.handle("/memory-add 반려견은 콩")
    first.ctx.reflections.add("첫 줄은 결론으로 쓴다")
    first.ctx.save()

    saved = json.loads((tmp_path / "data" / "sessions" / f"{first.id}.json").read_text(encoding="utf-8"))
    assert saved["memory"] == ["반려견은 콩"] and saved["reflections"] == ["첫 줄은 결론으로 쓴다"]

    again = open_session(engine, RecordIO(), session_id=first.id)
    assert again.id == first.id and again.resumed
    assert again.ctx.session.history[0].content == "첫 질문"
    assert again.ctx.memory.items() == ["반려견은 콩"] and again.ctx.reflections.items() == ["첫 줄은 결론으로 쓴다"]
    assert "반려견은 콩" in again.ctx.session.config.system_prompt
    assert not open_session(engine, RecordIO()).resumed


def test_progress_writes_lines_and_ends_an_open_delta_line_first():
    got = []
    progress = Progress(line=lambda t: got.append(("line", t)), delta=lambda t: got.append(("delta", t)))
    progress.on_text_delta("가나")
    progress.say("진행")
    assert got == [("delta", "가나"), ("delta", "\n"), ("line", "진행")]
