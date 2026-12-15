"""composition root(C92): 부품을 만들고 연결(wiring)하는 일을 한 곳에 모은다. 터미널 채팅과 서버가 함께 쓴다.

build_engine()은 시작할 때 한 번, 모든 세션이 함께 쓰는 것을 만든다: 에이전트 정의, 스킬, 문서 색인, MCP 연결, 안전 정책, 체크포인트.
open_session()은 세션마다 따로 만든다: Session, 추적(Tracer), 출처 기록(seen, calls), Safety의 턴 상태, 진행 줄, 승인 함수.
세션끼리 객체를 나누지 않으므로 여러 세션의 턴이 동시에 돌아도 섞이지 않는다(Q10).
입출력은 io 객체로 받는다. 터미널은 print/input(engine/terminal.py), 서버는 SSE 이벤트와 HTTP 답(server/app.py)이다.

io가 가질 것:
  line(text)                      진행 줄 한 줄
  delta(text)                     답 글자 조각(스트리밍)
  out(text)                       답, 명령 출력, 알림 줄
  approve(call, notice, agent)    Tool 승인 → Approval
  ask(prompt)                     되묻기 답. 답을 못 받으면 None
  confirm(question)               명령 실행 전 확인 → bool
  workflow_decision()             워크플로 승인: approve, reject, revise:이유. None이면 승인 대기로 남김
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..core.agents import MAIN, AgentSpec, AgentTeam, load_agents
from ..core.commands import CommandContext, find_command, help_text
from ..core.hitl import AuditLog
from ..core.hooks import load_hooks
from ..core.llm import LLMConfig, LLMRequest, Tool, UserMessage, call_llm, config_from_env
from ..core.memory import ListStore, MemoryStore
from ..core.observability import Tracer, new_session_id
from ..core.orchestration import SqliteSaver, WorkflowContext, WorkflowRunner
from ..core.retrieval import Knowledge, check_citations, open_knowledge
from ..core.runtime.types import AgentConfig, AgentResult
from ..core.safety import SafetyPolicy, load_safety_policy, with_safety
from ..core.session import Session
from ..core.session.store import SessionRecord, SessionStore
from ..core.skills import SkillMeta, scan_skills
from ..core.tools import DEFAULT_MAX_RESULT_CHARS, build_pool, connect_mcp
from ..env import env_bool, env_float, env_int, env_str
from ..workflows import WORKFLOWS

ROOT = Path(__file__).resolve().parents[3]  # 프로젝트 루트(src/ai_agent_dock/engine/engine.py에서 세 칸 위)
APP_COMMANDS = [("/help", "명령 목록 보기"), ("/exit", "종료")]  # 응용(터미널 채팅, 터미널 client)이 처리하는 명령. 나머지는 core/commands.py
HELP = help_text(APP_COMMANDS)
TASK_PREVIEW = 50  # 위임 call message에 보여 줄 task 글자 수
SETUP_STEPS = 7  # 시작 화면의 단계 수
NAMES_LIMIT = 6  # 시작 화면에서 이름을 다 보여 줄 개수. 넘으면 개수만 보여 준다.
BAR = "━" * 60
RULE_MODE = {"deny": "막음(deny)", "ask": "승인 받기(ask)"}
TOOL_SOURCE = {  # 내장 Tool의 출처(core/tools/assemble.py의 make_builtin_tools)
    "builtin": "코드 core/tools, core/hitl",
    "skills": "skills/의 스킬이 있을 때",
    "knowledge": "문서 색인이 열렸을 때",
}


def names(items: list[str]) -> str:
    """이름 목록. 많으면 개수만."""
    return f"{len(items)}개" + (f": {', '.join(items)}" if len(items) <= NAMES_LIMIT else "")


def opened_line(session_id: str, resumed: bool) -> str:
    """세션 번호 한 줄(Q10-8). 서버 없는 채팅과 터미널 client가 같이 쓴다."""
    return f"세션 {session_id} ({'이어 감' if resumed else '새로 만듦'})"


def _print_delta(text: str) -> None:
    print(text, end="", flush=True)


class Progress:
    """모델 호출과 Tool 실행을 감싸서 진행 상황을 한 줄씩 알린다. 루프 코드는 건드리지 않는다. 세션마다 하나다.

    스트리밍으로 글자 조각이 나가는 중이면 줄이 끝나지 않은 상태(open)다. 다음 줄은 그 줄을 먼저 끝내고 알린다.
    line은 진행 줄 한 줄, delta는 글자 조각을 내보내는 함수다(터미널은 print, 서버는 SSE 이벤트).
    """

    def __init__(self, line: Callable[[str], None] = print, delta: Callable[[str], None] = _print_delta):
        self.line, self.delta = line, delta
        self.steps: dict[str, int] = {}  # 에이전트(가지) 이름 → 이번 턴의 스텝 번호. 동시에 도는 가지가 섞이지 않게 따로 센다(C15 Q25).
        self.open = False  # 글자 조각을 내보내다 줄바꿈을 아직 못 한 상태
        self.indent = ""  # 하위 에이전트의 call message는 들여 쓴다(C12 F5).

    def begin_turn(self):
        self.steps = {}

    def end_line(self):
        """내보내는 중인 글자 줄이 있으면 줄바꿈으로 끝낸다."""
        if self.open:
            self.delta("\n")
            self.open = False

    def on_text_delta(self, text: str):
        self.delta(text)
        self.open = True

    def _say(self, message: str):
        self.end_line()
        self.line(self.indent + message)

    def delegate_start(self, name: str, task: str):
        """하위 에이전트에게 맡길 때(C12 F5). 하위 에이전트의 스텝은 1부터 새로 센다."""
        preview = task.replace("\n", " ")
        self._say(f"  → {name}에게 맡김: {preview[:TASK_PREVIEW]}{'…' if len(preview) > TASK_PREVIEW else ''}")
        self.steps.pop(name, None)  # 하위 에이전트는 맡길 때마다 1부터 센다.
        self.indent += "    "

    def delegate_end(self, name: str, result: AgentResult):
        self.indent = self.indent[:-4]
        self._say(f"  ← {name} 완료 (스텝 {result.steps}{', 스텝 상한에 걸림' if result.status == 'max_steps' else ''})")

    def say(self, message: str):
        self._say(message)

    def handoff(self, source: str, target: str, reason: str):
        """대화를 넘길 때와 돌아올 때(C21 Q13). 넘겨받은 에이전트의 스텝은 1부터 새로 센다."""
        arrow = f"⇠ {target}으로 돌아옴" if target == MAIN else f"⇢ {target}에게 넘김"
        self._say(f"{arrow}: {reason}")
        self.steps.pop(target, None)

    def blocked(self, name: str, reason: str):
        """정책이 Tool을 막았을 때(C11 D15). 승인 메뉴 없이 한 줄만 보여 준다."""
        self._say(f"  ⛔ 안전 정책으로 막았습니다: {name} ({reason})")

    def workflow_step(self, message: str):
        """워크플로 노드가 알린 줄(C10 D24). 스텝 번호는 에이전트별로 이어 센다(가지가 끝났다는 줄이 다른 가지의 번호를 지우지 않게, C15 Q25).
        여러 줄이면 둘째 줄부터 ▸ 없이 첫 줄의 글자에 맞춰 들여 쓴다(C16 작업 목록)."""
        self._say("▸ " + message.replace("\n", "\n" + self.indent + "  "))

    def wrap_llm(self, agent: str, llm):
        """AgentTeam이 에이전트마다 감싼다. call message에 어느 에이전트가 어느 모델을 부르는지 보인다(C14)."""

        def traced(request, on_text_delta=None):
            step = self.steps[agent] = self.steps.get(agent, 0) + 1
            model = f"{request.config.provider}:{request.config.model}"
            self._say(f"  · [{agent}] 모델 호출 중 (스텝 {step}, {model})")
            return llm(request, on_text_delta=on_text_delta)

        return traced

    def wrap_tool(self, tool: Tool) -> Tool:
        def traced(**kwargs):
            self._say(f"  · [tool] {tool.name}")
            return tool.func(**kwargs)

        return replace(tool, func=traced)


@dataclass
class Engine:
    """모든 세션이 함께 쓰는 것(build_engine이 만든다). 테스트는 직접 만든다."""

    llm_config: LLMConfig
    agents: dict[str, AgentSpec]
    root: Path = ROOT  # data/와 logs/를 둘 곳
    skills: list[SkillMeta] = field(default_factory=list)
    knowledge: Knowledge | None = None  # 문서 색인. 세션은 출처 기록(seen, calls)만 새로 만들어 쓴다.
    mcp_tools: dict[str, list[Tool]] = field(default_factory=dict)  # MCP 서버 이름 → Tool(연결은 시작 때 한 번)
    policy: SafetyPolicy | None = None
    hooks_path: str = ""  # Hook 설정 파일. 세션마다 읽는다(Hook의 기록 함수가 세션의 추적에 쓴다).
    saver: Any = None  # 워크플로 체크포인트(langgraph)
    llm: Callable = call_llm
    stream: bool = True
    trace: bool = True  # TRACE_ENABLED
    summarize: Callable[[str], str] = lambda text: ""  # 컴팩션 요약 함수
    tool_count: int = 0  # 시작 4단계에서 센 Tool 수(/health). 테스트는 0

    @property
    def sessions_dir(self) -> Path:
        return self.root / "data" / "sessions"  # 세션 저장(이어 하기용). data/는 git에서 제외한다.

    @property
    def memory_path(self) -> Path:
        return self.root / "data" / "memory.md"  # 글로벌 메모리. 사용자가 직접 고친다(Q10-5).


@dataclass
class EngineSession:
    """세션 하나에 딸린 것. handle(line)이 터미널 입력 한 줄을 처리한다(질문 한 턴이나 슬래시 명령 하나)."""

    ctx: CommandContext
    progress: Progress
    safety: Any
    io: Any
    stream: bool
    resumed: bool  # 저장된 세션을 불러왔는지(Q10-8)

    @property
    def id(self) -> str:
        return self.ctx.record.id  # /session으로 바꾸면 따라 바뀐다.

    @property
    def opened(self) -> str:
        """켜거나 세션을 바꿀 때 보이는 줄(Q10-8)."""
        return opened_line(self.id, self.resumed)

    def handle(self, line: str) -> None:
        """repl의 입력 한 줄. /exit와 /help는 응용이 처리한다."""
        ctx, progress, out = self.ctx, self.progress, self.io.out
        if line.startswith("/"):
            found = find_command(line)
            if found is None:
                out(f"알 수 없는 명령입니다: {line}\n{HELP}")
                return
            command, arg = found
            question = command.confirm(ctx, arg) if command.confirm else None
            if question and not self.io.confirm(question):
                out("취소했습니다.")
                return
            progress.begin_turn()  # 워크플로 명령도 노드 안에서 모델을 부르므로 스텝 번호를 새로 센다.
            out(command.run(ctx, arg))
            while ctx.waiting:  # 워크플로가 사람 승인에서 멈췄다. 답하지 않으면 승인 대기로 남는다(C10 D6).
                decision = self.io.workflow_decision()
                if decision is None:
                    ctx.waiting = None
                    out("승인 대기로 남깁니다. /workflows 로 다시 볼 수 있습니다.")
                    break
                out(ctx.answer_workflow(decision))
            return

        session, knowledge, audit = ctx.session, ctx.knowledge, ctx.session.config.audit
        progress.begin_turn()
        if audit:
            audit.begin_turn()
        calls_before = len(knowledge.calls) if knowledge else 0
        try:
            result = session.ask(line, on_text_delta=progress.on_text_delta if self.stream else None)
        except KeyboardInterrupt:  # 터미널의 Ctrl+C는 이 턴만 취소한다. 세션 이력은 이 턴 이전 그대로 남는다.
            progress.end_line()
            out("(중단됨: 이 턴은 이력에 반영되지 않았습니다)")
            return
        except Exception as e:  # 모델 호출 실패, 제한 시간, 스트림 끊김 등. 세션 이력은 이 턴 이전 그대로 남는다.
            progress.end_line()
            out(f"오류: {type(e).__name__}: {e}\n(이 턴은 이력에 반영되지 않았습니다)")
            return
        progress.end_line()
        if not self.stream or not result.answer:  # 스트리밍이면 답은 이미 나갔으므로 다시 보내지 않는다.
            out(result.answer or "(답변 없음)")
        elif self.safety.answer_masked():  # 스트리밍 답은 이미 나갔다. 이력과 기록에는 가린 답이 들어갔다(C11 D12).
            out("⚠ 답에 키 모양 문자열이 있어 기록에서 가렸습니다.")
        if knowledge:
            check = check_citations(result.answer or "", knowledge.seen)
            if check.unknown:  # 이번 턴에 검색했을 때만 출처 누락을 알린다.
                out(f"※ 검색 결과에 없는 출처가 있습니다: {', '.join(check.unknown)}")
            elif len(knowledge.calls) > calls_before and not check.cited:
                out("※ 문서를 검색했지만 답에 출처가 없습니다.")
        notice = ctx.after_turn(line)  # 턴마다 자동 저장하고, 이력이 기준보다 크면 안내한다.
        if notice:
            out(notice)
        if result.status == "max_steps":
            out(f"※ 최대 스텝({result.steps})에 도달해 중단되었습니다. 이어서 '계속해'라고 말해 보세요.")


def open_session(engine: Engine, io, session_id: str | None = None) -> EngineSession:
    """세션 하나의 부품을 만들고 연결한다. session_id의 저장 파일이 있으면 불러와 이어 간다."""
    progress = Progress(io.line, io.delta)
    knowledge = replace(engine.knowledge, seen=set(), calls=[]) if engine.knowledge else None  # 색인은 함께, 출처 기록은 세션마다
    safety = None  # 아래 with_safety가 채운다. 승인 함수는 그 뒤에 불리므로 이 이름을 그대로 쓴다.
    team = AgentTeam(  # 에이전트 정의(AGENT.md)와 위임 규칙(C12)
        engine.agents,
        max_depth=env_int("SUBAGENT_MAX_DEPTH", 1),
        max_steps=env_int("SUBAGENT_MAX_STEPS", 6),
        max_result_chars=env_int("TOOL_RESULT_MAX_CHARS", DEFAULT_MAX_RESULT_CHARS),
        approve_for=lambda name: lambda call: io.approve(call, safety.notice(), name),
        on_start=progress.delegate_start,
        on_end=progress.delegate_end,
        wrap_llm=progress.wrap_llm,  # call message에 에이전트 이름을 붙인다(C14).
    )
    registry = build_pool(skills=engine.skills, knowledge=knowledge, mcp_tools=engine.mcp_tools, input_fn=io.ask)
    store = SessionStore(engine.sessions_dir)
    session_id = session_id or new_session_id()
    resumed = store.exists(session_id)
    record = store.load(session_id, engine.llm_config.provider) if resumed else SessionRecord(id=session_id, name="", provider=engine.llm_config.provider)
    tracer = Tracer(engine.root / "logs" / "sessions" if engine.trace else None, session_id=session_id, turn=record.turns)
    config = AgentConfig(  # 모든 에이전트가 함께 쓰는 설정. main과 하위 에이전트는 여기서 각자 Tool을 골라 쓴다(C12).
        llm_config=engine.llm_config,
        tools=[progress.wrap_tool(t) for t in registry.tools()],
        llm=engine.llm,  # 에이전트마다 AgentTeam이 call message로 감싼다(wrap_llm).
        approve=lambda call: io.approve(call, safety.notice(), None),
        audit=AuditLog(engine.root / "logs" / "audit.jsonl"),
        tracer=tracer,
    )
    config, safety = with_safety(config, policy=engine.policy, on_block=progress.blocked)
    if engine.hooks_path:  # 사용자가 설치한 Hook(C11 D20)
        config.hooks = load_hooks(
            engine.hooks_path, timeout=env_float("HOOK_TIMEOUT", 10.0), record=lambda **fields: tracer.record("hook", None, **fields), warn=progress.say
        )
    global_memory, memory, reflections = MemoryStore(engine.memory_path), ListStore(record.memory), ListStore(record.reflections)
    memory_items = lambda: [*global_memory.items(), *memory.items()]  # 글로벌 다음에 세션 것(Q10-5)

    def agent_config(name: str) -> AgentConfig:  # 대화 에이전트의 설정: 넘기기 Tool과 장기 메모리를 받는다(C21 Q10).
        return team.config_for(name, config, skills=engine.skills, memory=memory_items(), handoff=True)

    def main_config() -> AgentConfig:  # 워크플로가 쓰는 main 설정. 넘기기 Tool은 없다(C21 Q14).
        return team.config_for(MAIN, config, skills=engine.skills, memory=memory_items())

    session = Session(agent_config(MAIN), agents=agent_config, on_handoff=progress.handoff)
    workflows = WorkflowRunner(
        WORKFLOWS,
        WorkflowContext(
            config=main_config(), knowledge=knowledge, max_revisions=env_int("WORKFLOW_MAX_REVISIONS", 4), progress=progress.workflow_step,
            team=team, base=config, wrap_tool=progress.wrap_tool, reflections=reflections,
        ),
        engine.saver,
    )
    ctx = CommandContext(
        session=session,
        registry=registry,
        skills=engine.skills,
        store=store,
        memory=memory,
        make_prompt=lambda: main_config().system_prompt,
        summarize=engine.summarize,
        knowledge=knowledge,
        keep_turns=env_int("COMPACT_KEEP_TURNS", 4),
        compact_warn_tokens=env_int("COMPACT_WARN_TOKENS", 100_000),
        memory_warn_tokens=env_int("MEMORY_WARN_TOKENS", 2_000),
        record=record,
        workflows=workflows,
        agents=team,
        reflections=reflections,
        main_config=main_config,
        global_memory=global_memory,
    )
    if resumed:
        ctx.start_fresh(record.history, record.agent, record.memory, record.reflections)
    return EngineSession(ctx=ctx, progress=progress, safety=safety, io=io, stream=engine.stream, resumed=resumed)


def setup_step(say: Callable[[str], None], n: int, title: str, source: str = "") -> None:
    """시작 화면의 한 단계 머리(C14): 구분선, 번호, 하는 일, 읽는 곳."""
    say(f"{BAR}\n[{n}/{SETUP_STEPS}] {title}" + (f"  ({source})" if source else ""))


def build_engine(
    stack: ExitStack,
    *,
    provider: str | None = None,
    stream: bool | None = None,
    root: Path = ROOT,
    say: Callable[[str], None] = print,
) -> Engine:
    """시작할 때 한 번: 모든 세션이 함께 쓰는 것을 만들고 시작 화면 7단계를 알린다. 설정 오류는 SystemExit.

    MCP 연결과 체크포인트 DB는 stack이 닫힐 때 정리된다.
    """
    try:
        stream = stream if stream is not None else env_bool("AGENT_STREAM", True)  # 우선순위: 인자 > AGENT_STREAM > 스트리밍
        llm_config = config_from_env(provider)
    except ValueError as e:
        raise SystemExit(f"설정 오류: {e}")
    agents_dir = Path(env_str("AGENTS_DIR", str(root / "agents")))
    skills_dir = root / "skills"
    setup_step(say, 1, "에이전트 찾기", f"{agents_dir.name}/*/AGENT.md")
    try:
        agents = load_agents(agents_dir)
        team = AgentTeam(agents, max_depth=env_int("SUBAGENT_MAX_DEPTH", 1))  # 검사와 시작 화면용. 세션은 자기 것을 만든다.
        say(f"  → {names(list(agents))} (맡기기 깊이 상한 {team.max_depth})")
        setup_step(say, 2, "스킬 찾기", f"{skills_dir.name}/*/SKILL.md")
        skills = scan_skills(skills_dir)
        say(f"  → {names([s.name for s in skills])}")
    except ValueError as e:  # 스킬이나 에이전트 정의의 형식 오류 등
        raise SystemExit(f"설정 오류: {e}")
    index_path = Path(env_str("DOCS_INDEX", str(root / "data" / "index.sqlite")))
    setup_step(say, 3, "문서 색인 열기", f"{index_path.parent.name}/{index_path.name}")
    knowledge = None
    try:
        knowledge = open_knowledge(index_path)
    except Exception as e:  # 색인 파일이 깨졌거나 열 수 없으면 문서 검색만 끄고 계속한다.
        say(f"  ⚠ 문서 검색을 끕니다: {type(e).__name__}: {e}")
    if knowledge:
        say(f"  → 문서 검색 켜짐: 문서 {knowledge.files}개, 청크 {knowledge.chunks}개")
    elif any((root / "knowledge").glob("*.md")):
        say("  ⚠ 문서 색인이 없습니다. uv run python scripts/index_knowledge.py 를 먼저 실행하세요.")
    config_path = env_str("MCP_CONFIG", "")  # 없으면 MCP를 쓰지 않는다(C92 Q15: 부품 설정은 .env로만)
    try:
        setup_step(say, 4, "Tool 모으기", "내장 Tool은 코드와 스킬, 문서 색인에서, MCP Tool은 MCP_CONFIG 파일의 서버에서")
        announce = lambda count: say(f"  MCP Tool: {config_path}의 켜진 서버 {count}개에 연결합니다(처음 실행은 패키지를 내려받느라 오래 걸릴 수 있습니다)...")
        mcp_tools = connect_mcp(stack, config_path, announce=announce)
        registry = build_pool(skills=skills, knowledge=knowledge, mcp_tools=mcp_tools)
        say("  내장 Tool")
        for source, label in TOOL_SOURCE.items():
            found = [t.name for t in registry.tools() if registry.source_of(t.name) == source]
            if found:
                say(f"    {label}: {names(found)}")
        say("  MCP Tool" if config_path else "  MCP Tool: MCP_CONFIG가 없어 연결하지 않습니다")
        for server, tools in mcp_tools.items():
            say(f"    서버 {server}: {names([t.name for t in tools])}")
        tool_count = len(registry.tools())
        say(f"  → 합계 {tool_count}개")
        setup_step(say, 5, "에이전트 Tool 검사", "AGENT.md의 tools와 4단계의 Tool을 맞춰 본다")
        say("  - 맡길 수 있는 에이전트(delegate: true)에 쓰기 Tool이 없는지(있으면 시작하지 않는다)")
        say("  - AGENT.md에 이름으로 적은 Tool이 모두 연결됐는지(없으면 그 Tool 없이 쓴다)")
        warnings = team.check(registry.tools())  # 하위 에이전트에 쓰기 Tool이 있으면 시작하지 않는다(C12 D2).
        for warning in warnings:
            say(f"  ⚠ {warning}")
        if not warnings:
            say("  → 문제 없음")
    except ValueError as e:  # 설정 파일 오류, Tool 이름 겹침, 하위 에이전트의 쓰기 Tool 등
        raise SystemExit(f"설정 오류: {e}")
    policy_path = env_str("SAFETY_CONFIG", "")
    setup_step(say, 6, "안전 정책", policy_path or "SAFETY_CONFIG 없음")
    try:  # Safety는 항상 켠다. 안전 정책 파일만 SAFETY_CONFIG로 고른다(C11 D17, D25).
        if policy_path and not Path(policy_path).is_file():
            say(f"  ⚠ 안전 정책 파일이 없어 정책 없이 시작합니다: {policy_path} (safety.example.json을 복사하세요)")
            policy_path = ""
        policy = load_safety_policy(policy_path) if policy_path else None
    except (OSError, ValueError) as e:
        raise SystemExit(f"안전 정책 설정 오류: {e}")
    say("  Tool마다 막을지(deny), 실행 전에 승인을 받을지(ask), 쓸 수 있는 경로를 정한다")
    if policy:
        for name, rule in policy.rules.items():
            say(f"  {name}: {RULE_MODE.get(rule.mode, rule.mode)}" + (f", 경로 {', '.join(rule.paths)}만" if rule.paths else ""))
        say(f"  → 적용: Tool {len(policy.rules)}개에 규칙")
    else:
        say("  → 정책 없음(항상 켜진 Safety 검사만)")
    hooks_path = env_str("HOOKS_CONFIG", "")
    setup_step(say, 7, "Hook", hooks_path or "HOOKS_CONFIG 없음")
    say("  Tool 실행 전후, 답을 내기 전에 사용자가 정한 명령을 실행한다")
    if hooks_path and not Path(hooks_path).is_file():
        say(f"  ⚠ Hook 설정 파일이 없어 Hook 없이 시작합니다: {hooks_path} (hooks.example.json을 복사하세요)")
        hooks_path = ""
    if hooks_path:
        try:  # 설정 오류는 시작할 때 알린다. 세션마다 다시 읽는다(open_session).
            hooks = load_hooks(hooks_path, timeout=env_float("HOOK_TIMEOUT", 10.0), record=lambda **fields: None, warn=say)
        except (OSError, ValueError) as e:
            raise SystemExit(f"Hook 설정 오류: {e}")
        for spec in hooks.specs:
            say(f"  {spec.event}" + (f"(Tool {spec.match})" if spec.event != "after_answer" else "") + f": {' '.join(spec.command)}")
        say(f"  → 설치: {len(hooks.specs)}개")
    else:
        say("  → 없음")
    say(BAR)
    checkpoint_path = root / "data" / "checkpoints.sqlite"  # 워크플로 체크포인트(C10 D4). data/는 git에서 제외한다.
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(checkpoint_path, check_same_thread=False)
    stack.callback(conn.close)
    return Engine(
        llm_config=llm_config, agents=agents, root=root, skills=skills, knowledge=knowledge, mcp_tools=mcp_tools, policy=policy,
        hooks_path=hooks_path, saver=SqliteSaver(conn), stream=stream, trace=env_bool("TRACE_ENABLED", True),
        summarize=make_summarizer(llm_config), tool_count=tool_count,
    )


def make_summarizer(config: LLMConfig) -> Callable[[str], str]:
    """컴팩션 요약 함수. COMPACT_LLM_PROVIDER, COMPACT_LLM_MODEL이 비어 있으면 대화 모델을 쓴다(C9 D8)."""
    provider = env_str("COMPACT_LLM_PROVIDER", "") or config.provider
    compact_config = config_from_env(provider) if provider != config.provider else config
    model = env_str("COMPACT_LLM_MODEL", "")
    if model:
        compact_config = replace(compact_config, model=model)

    def summarize(text: str) -> str:
        return call_llm(LLMRequest(config=compact_config, messages=[UserMessage(content=text)])).text or ""

    return summarize
