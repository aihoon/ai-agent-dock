"""명령 테스트(C9 D25): core/commands.py의 명령을 가짜 모델로 실행하고, /help 목록이 처리하는 명령과 맞는지 본다."""

import json
import re
import sys
from types import SimpleNamespace
from pathlib import Path

from fakes import TEST_CONFIG, FakeLLM, final

from ai_agent_dock.core.commands import COMMANDS, CommandContext, find_command, help_text
from ai_agent_dock.core.memory import ListStore, MemoryStore
from ai_agent_dock.core.runtime.types import AgentConfig
from ai_agent_dock.core.session import Session
from ai_agent_dock.core.session.store import SessionStore
from ai_agent_dock.core.tools import BUILTIN_TOOLS, ToolRegistry
from ai_agent_dock.engine import Progress

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def make_ctx(tmp_path, answers=("답",)):
    registry = ToolRegistry()
    registry.add_all(BUILTIN_TOOLS, source="builtin")
    memory = ListStore()
    session = Session(AgentConfig(llm_config=TEST_CONFIG, tools=registry.tools(), llm=FakeLLM([final(a) for a in answers])))
    return CommandContext(
        session=session,
        registry=registry,
        skills=[],
        store=SessionStore(tmp_path / "sessions"),
        memory=memory,
        make_prompt=lambda: "지침 " + " ".join(memory.items()),
        summarize=lambda text: "요약",
    )


def run(ctx, line):
    command, arg = find_command(line)
    return command.run(ctx, arg)


def test_command_names_are_unique_and_found_with_arguments():
    names = [c.name for c in COMMANDS]
    assert len(names) == len(set(names))
    command, arg = find_command("/memory-add  반려견은 콩 ")
    assert (command.name, arg) == ("/memory-add", "반려견은 콩")
    assert find_command("/skill")[0].name == "/skill" and find_command("/없는명령") is None


def test_chat_handles_only_app_commands_itself_and_lists_them_in_help():
    sys.path.insert(0, str(EXAMPLES))
    import chat

    source = (EXAMPLES / "chat.py").read_text(encoding="utf-8")
    handled = set(re.findall(r'line == "(/[a-z-]+)"', source))
    assert handled == {name for name, _ in chat.APP_COMMANDS}
    assert all(c.usage in chat.HELP for c in COMMANDS) and "/exit" in chat.HELP


def test_after_turn_saves_and_sessions_resume_by_full_id(tmp_path):  # C92 Q10-8
    ctx = make_ctx(tmp_path, answers=("첫 답", "둘째 답"))
    ctx.session.ask("첫 질문")
    assert ctx.after_turn("첫 질문") is None
    first_id = ctx.record.id

    assert run(ctx, "/session-new").startswith("새 세션을 시작합니다: ") and ctx.session.history == []
    second_id = ctx.record.id
    ctx.session.ask("둘째 질문")
    ctx.after_turn("둘째 질문")

    listing = run(ctx, "/sessions")
    assert first_id in listing and f"{second_id}  " in listing and "← 지금" in listing
    assert "이어 갑니다(1턴)" in run(ctx, f"/session {first_id}")
    assert ctx.record.id == first_id and ctx.session.history[0].content == "첫 질문"
    assert run(ctx, "/session 1") == "없는 세션입니다: 1 (목록은 /sessions)"
    assert run(ctx, "/session ../memory") == "없는 세션입니다: ../memory (목록은 /sessions)"  # 폴더 밖 파일은 못 고른다
    assert run(ctx, "/session").startswith("사용법: /session 세션번호")


def test_memory_commands_reload_the_prompt_and_remove_asks_first(tmp_path):
    ctx = make_ctx(tmp_path)
    assert run(ctx, "/memory-add 반려견은 콩") == "세션 메모리 1번에 저장했습니다. 다음 턴부터 반영합니다."
    assert "반려견은 콩" in ctx.session.config.system_prompt

    command, arg = find_command("/memory-delete 1")
    assert command.confirm(ctx, arg) == "'반려견은 콩'을 지울까요?"
    assert command.confirm(ctx, "5") is None  # 없는 번호는 묻지 않고 사용법을 보여 준다.
    assert run(ctx, "/memory-delete 1") == "1번을 지웠습니다. 다음 턴부터 반영합니다."
    assert "반려견은 콩" not in ctx.session.config.system_prompt


def test_memory_shows_the_global_file_read_only_and_the_session_list(tmp_path):  # C92 Q10-5
    ctx = make_ctx(tmp_path)
    ctx.global_memory = MemoryStore(tmp_path / "memory.md")
    (tmp_path / "memory.md").write_text("1. 이름은 훈\n", encoding="utf-8")
    run(ctx, "/memory-add 반려견은 콩")
    assert run(ctx, "/memory").splitlines() == [
        "글로벌 메모리(memory.md, 모든 세션. 파일을 직접 고칩니다):",
        "  1. 이름은 훈",
        "세션 메모리(이 세션만. /memory-add 내용, /memory-delete 번호):",
        "  1. 반려견은 콩",
    ]
    assert (tmp_path / "memory.md").read_text(encoding="utf-8") == "1. 이름은 훈\n"


def test_reflection_commands_show_and_remove_after_asking(tmp_path):  # C19 Q16
    ctx = make_ctx(tmp_path)
    assert run(ctx, "/reflections").startswith("저장된 교훈이 없습니다.")  # 저장소가 없어도
    ctx.reflections = MemoryStore(tmp_path / "reflections.md")
    ctx.reflections.add("첫 줄은 결론으로 쓴다")
    assert run(ctx, "/reflections") == "  1. 첫 줄은 결론으로 쓴다"

    command, arg = find_command("/reflection-delete 1")
    assert command.confirm(ctx, arg) == "'첫 줄은 결론으로 쓴다'을 지울까요?" and command.confirm(ctx, "2") is None
    assert run(ctx, "/reflection-delete 2") == "사용법: /reflection-delete 번호 (1~1)"
    assert run(ctx, "/reflection-delete 1").startswith("교훈 1번을 지웠습니다.") and ctx.reflections.items() == []


def test_tokens_and_compact_report_sizes(tmp_path):
    ctx = make_ctx(tmp_path)
    assert "이력 크기" in run(ctx, "/tokens")
    assert run(ctx, "/compact") == "줄일 이력이 없습니다."


def test_help_puts_app_commands_first():
    text = help_text([("/exit", "종료")])
    assert text.splitlines()[1].strip().startswith("/exit")


def test_runtime_and_session_do_not_import_commands():
    """의존 방향: commands가 session과 runtime을 쓰고, 반대로는 import하지 않는다."""
    core = Path(__file__).resolve().parent.parent / "src" / "ai_agent_dock" / "core"
    for folder in ["runtime", "session", "memory", "llm"]:
        for path in (core / folder).rglob("*.py"):
            assert not re.search(r"\bcommands\b", path.read_text(encoding="utf-8")), path


def test_switched_sessions_get_their_own_session_start(tmp_path):
    from ai_agent_dock.core.observability import Tracer

    ctx = make_ctx(tmp_path, answers=("첫 답", "둘째 답", "셋째 답"))
    ctx.session.config = ctx.session.config.__class__(**{**ctx.session.config.__dict__, "tracer": Tracer(tmp_path / "trace")})
    ctx.session.ask("첫 질문")
    ctx.after_turn("첫 질문")
    first = ctx.tracer.path

    run(ctx, "/session-new")
    assert not ctx.tracer.path.exists()  # 새 세션은 질문 전에는 파일이 없다.
    ctx.session.ask("둘째 질문")
    ctx.after_turn("둘째 질문")
    assert "이어 갑니다" in run(ctx, f"/session {first.stem}")
    ctx.session.ask("셋째 질문")

    for path in tmp_path.glob("trace/*.jsonl"):
        kinds = [json.loads(line)["kind"] for line in path.read_text(encoding="utf-8").splitlines()]
        assert "session_start" in kinds, path
    kinds = [json.loads(line)["kind"] for line in first.read_text(encoding="utf-8").splitlines()]
    assert kinds.count("session_start") == 2 and "session_resume" in kinds


def test_progress_counts_steps_per_agent_until_the_next_turn(capsys):  # 동시에 도는 가지의 스텝이 섞이지 않는다(C15 Q25)
    progress = Progress()
    request = SimpleNamespace(config=SimpleNamespace(provider="p", model="m"))
    docs, web = (progress.wrap_llm(name, lambda r, on_text_delta=None: None) for name in ("docs", "web"))
    docs(request), web(request), progress.workflow_step("docs 완료"), web(request)
    progress.begin_turn()
    docs(request)
    out = capsys.readouterr().out
    assert [line.split("(")[1].split(",")[0] for line in out.splitlines() if "모델 호출" in line] == ["스텝 1", "스텝 1", "스텝 2", "스텝 1"]


def test_progress_indents_the_following_lines_of_a_multiline_step_without_the_marker(capsys):  # C16 작업 목록
    Progress().workflow_step("작업 2개:\n  researcher-1: 가\n  web-2: 나")
    assert capsys.readouterr().out == "▸ 작업 2개:\n    researcher-1: 가\n    web-2: 나\n"
