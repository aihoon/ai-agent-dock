"""슬래시 명령(C9 D25): 명령의 이름, 사용법, 설명, 처리를 한 곳에 둔다.

응용(CLI, 나중의 브라우저)은 입력을 find_command 로 찾아 실행하고 돌려받은 문장을 화면에 보여 주기만 한다.
처리 함수는 화면에 직접 출력하지 않고 보여 줄 문장을 돌려준다. 
실행 전 확인이 필요한 명령은 confirm 이 확인 문장을 주고, 확인은 응용이 받는다(터미널은 y/N, 브라우저는 대화상자). 
응용에만 있는 명령(/exit)은 응용에 둔다.
의존 방향: 이 모듈은 session, memory, llm, observability, orchestration 을 import한다. 
runtime 과 session 은 이 모듈을 import 하지 않는다.
워크플로가 사람 승인에서 멈추면 waiting에 승인 요청을 두고, 응용이 메뉴로 답을 받아 answer_workflow 를 부른다(C10 D6).
"""

from __future__ import annotations

import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, replace

from .agents import DELEGATE, MAIN, AgentTeam
from .hooks import EVENTS
from .llm import AssistantMessage, LLMRequest, Message, Tool, UserMessage
from .llm.tokens import count as count_tokens, request_tokens
from .memory import MemoryStore
from .observability import new_session_id
from .orchestration import WAITING, Outcome, WorkflowRunner
from .retrieval import Knowledge
from .runtime.types import AgentConfig, Usage
from .safety import ALWAYS_ON
from .session import Session
from .session.compact import compact
from .session.store import SessionRecord, SessionStore, auto_name
from .skills import SkillMeta, read_skill
from .tools import HANDOFF, ToolRegistry

SHOW = 80  # /history에서 한 항목을 이만큼만 보여 준다.


@dataclass
class CommandContext:
    """명령이 쓰는 것과, 명령 사이에 이어지는 상태(지금 세션의 저장 기록)."""

    session: Session
    registry: ToolRegistry
    skills: list[SkillMeta]
    store: SessionStore
    memory: MemoryStore  # 세션 메모리(C92 Q10-5). /memory-add와 /memory-delete가 고친다.
    make_prompt: Callable[[], str]  # 메모리가 바뀌면 시스템 프롬프트를 다시 조립한다(C9 D20).
    summarize: Callable[[str], str]  # 컴팩션 요약 함수(요약 모델은 응용이 정한다, C9 D8).
    knowledge: Knowledge | None = None
    keep_turns: int = 4  # COMPACT_KEEP_TURNS
    compact_warn_tokens: int = 100_000  # COMPACT_WARN_TOKENS
    memory_warn_tokens: int = 2_000  # MEMORY_WARN_TOKENS
    record: SessionRecord | None = None  # 지금 세션의 저장 기록. 첫 턴(또는 이름 정하기)에 만든다.
    workflows: WorkflowRunner | None = None  # 워크플로 실행기(C10). None이면 워크플로 명령을 쓸 수 없다.
    waiting: Outcome | None = None  # 사람 승인을 기다리는 워크플로. 응용이 메뉴를 보여 주고 answer_workflow로 답한다.
    agents: AgentTeam | None = None  # 설치된 에이전트(C12). /agents가 보여 준다.
    reflections: MemoryStore | None = None  # 세션 교훈(C92 Q10-6). reflexion이 저장하고 /reflections가 보여 준다.
    main_config: Callable[[], AgentConfig] | None = None  # 워크플로가 쓰는 main 설정(넘기기 Tool 없음, C21 Q14). None이면 지금 설정
    global_memory: MemoryStore | None = None  # 글로벌 메모리(data/memory.md). 사용자가 파일을 직접 고치고 /memory는 보기만 한다(C92 Q10-5).

    @property
    def tracer(self):
        return self.session.config.tracer

    def ensure_record(self, name: str) -> SessionRecord:
        """저장 기록. 이름이 없으면(C92: 세션을 열 때 이름 없이 만든다) 이 이름을 붙인다."""
        if self.record is None:
            session_id = self.tracer.session_id if self.tracer else new_session_id()
            self.record = SessionRecord(id=session_id, name="", provider=self.session.config.llm_config.provider)
        if not self.record.name:
            self.record.name = self.store.unique_name(name)
        return self.record

    def save(self) -> None:
        if self.record is not None:
            self.record.history = self.session.history
            self.record.agent = self.session.agent
            self.record.memory = self.memory.items()
            self.record.reflections = self.reflections.items() if self.reflections else []
            self.store.save(self.record)

    def after_turn(self, question: str) -> str | None:
        """턴이 끝나면 자동 저장하고(C9 D11), 이력이 기준보다 크면 안내 문장을 돌려준다(C9 D5)."""
        self.ensure_record(auto_name(question))
        self.save()
        if self.session.history_tokens() > self.compact_warn_tokens:
            return "※ 이력이 기준보다 큽니다. /compact로 줄일 수 있습니다."
        return None

    def start_fresh(self, history: list[Message], agent: str = MAIN, memory: list[str] = (), reflections: list[str] = ()) -> None:
        self.memory.replace(memory)  # 세션 메모리와 교훈은 세션을 따라간다(C92 Q10-7). 프롬프트는 아래 switch나 reload_prompt가 다시 만든다.
        if self.reflections is not None:
            self.reflections.replace(reflections)
        self.session.history = history
        if self.session.agents is not None and self.session.agent != agent:  # 세션 파일의 대화 에이전트로(C21 Q12)
            self.session.switch(agent if agent in self.session_agents() else MAIN)
        self.session.last_usage, self.session.total_usage = Usage(), Usage()
        self.session.trace_started = False  # 바꾼 세션의 추적 파일에도 다음 턴 전에 세션 설정을 쓴다(C9 D27).
        if self.knowledge:
            self.knowledge.seen.clear()
        self.reload_prompt()

    def session_agents(self) -> list[str]:
        """대화 에이전트가 될 수 있는 이름: main과 넘길 수 있는 에이전트."""
        return [MAIN, *(a.name for a in self.agents.handoff_targets(MAIN))] if self.agents else [MAIN]

    def reload_prompt(self) -> None:
        if self.session.agents is not None:  # 지금 에이전트의 설정을 메모리째 다시 만든다(C21).
            self.session.refresh()
        else:
            self.session.config = replace(self.session.config, system_prompt=self.make_prompt())

    def runner(self) -> WorkflowRunner:
        """워크플로 실행기. 노드 안 에이전트가 지금 설정(메모리를 반영한 시스템 프롬프트)을 쓰게 맞춘다."""
        self.workflows.context.config = self.main_config() if self.main_config else self.session.config  # 늘 main(C21 Q14)
        self.session.record_start()  # 워크플로가 이 세션의 첫 동작이어도 추적 파일에 세션 설정을 먼저 쓴다.
        return self.workflows

    def answer_workflow(self, decision: str) -> str:
        """승인 요청에 답한다: approve, reject, revise:이유(C10 D7)."""
        return _report(self, self.runner().resume(self.waiting.run_id, decision))


@dataclass(frozen=True)
class Command:
    usage: str  # 예: "/memory-add 내용". 첫 단어가 명령 이름이다.
    help: str
    run: Callable[[CommandContext, str], str]  # (문맥, 인자) → 보여 줄 문장
    confirm: Callable[[CommandContext, str], str | None] | None = None  # 실행 전 확인 문장. None을 돌려주면 확인 없이 실행한다.

    @property
    def name(self) -> str:
        return self.usage.split()[0]


def brief(message: Message) -> str:
    text = (message.content or "").replace("\n", " ")
    text = text if len(text) <= SHOW else text[:SHOW] + "…"
    if message.role == "assistant" and message.tool_calls:
        text += f" [Tool 요청: {', '.join(c.name for c in message.tool_calls)}]"
    if message.role == "tool" and message.is_error:
        text = "(오류) " + text
    return f"{message.role:9s}: {text}"


def describe_tool(tool: Tool, source: str) -> str:
    """Tool 하나를 `이름(인자, ...) [출처]`와 설명 두 줄로 설명한다. 필수 인자 뒤에는 *를 붙인다."""
    schema = tool.parameters
    required = set(schema.get("required", []))
    args = ", ".join(f"{name}{'*' if name in required else ''}" for name in schema.get("properties", {}))
    first_line = (tool.description.splitlines() or [""])[0]  # 외부 서버의 설명은 길 수 있어 첫 줄만 보여 준다.
    return f"{tool.name}({args})  [{source}]\n      {first_line[: 2 * SHOW]}"


def _reset(ctx: CommandContext, arg: str) -> str:
    ctx.session.reset()
    if ctx.knowledge:
        ctx.knowledge.seen.clear()  # 이력과 함께 검색 출처도 비운다.
    return "대화 이력을 비웠습니다."


def _history(ctx: CommandContext, arg: str) -> str:
    history = ctx.session.history
    return "\n".join([f"(메시지 {len(history)}개)", *(f"  {brief(m)}" for m in history)])


def _tools(ctx: CommandContext, arg: str) -> str:
    tools = ctx.session.config.tools
    source = lambda t: "agents" if t.name in (DELEGATE, HANDOFF) else ctx.registry.source_of(t.name)  # delegate와 handoff는 레지스트리가 아니라 에이전트가 만든다.
    return "\n".join([f"(Tool {len(tools)}개, *는 필수 인자)", *(f"  {describe_tool(t, source(t))}" for t in tools)])


def _agents(ctx: CommandContext, arg: str) -> str:
    """설치된 에이전트와 Tool 패턴, 위임 깊이(C12 F5)."""
    team = ctx.agents
    if team is None:
        return "에이전트 정의가 없습니다(agents/ 폴더)."
    lines = [f"에이전트 {len(team.agents)}개 (맡기기 깊이 상한 {team.max_depth}, SUBAGENT_MAX_DEPTH):"]
    for agent in team.agents.values():
        targets = ", ".join(a.name for a in team.targets(agent.name)) if agent.name == MAIN else ""
        handoffs = ", ".join(a.name for a in team.handoff_targets(agent.name)) if agent.name == MAIN else ""
        now = "  ← 지금 대화 중" if agent.name == ctx.session.agent else ""
        lines.append(f"  {agent.name}: {agent.description}{now}")
        lines.append(
            f"      tools: {', '.join(agent.tools)}"
            + (f"  → 맡길 수 있음: {targets}" if targets else "")
            + (f"  → 넘길 수 있음: {handoffs}" if handoffs else "")
        )
    return "\n".join(lines)


def _agent(ctx: CommandContext, arg: str) -> str:
    """지금 대화하는 에이전트를 보거나 바꾼다(C21 Q6). 모델을 부르지 않고 이력은 그대로 둔다."""
    session = ctx.session
    if session.agents is None or ctx.agents is None:
        return "이 채팅은 에이전트를 바꿀 수 없습니다."
    choices = ctx.session_agents()
    if not arg:
        return f"지금 대화 중인 에이전트: {session.agent} (바꿀 수 있음: {', '.join(choices)})"
    if arg not in choices:
        return f"바꿀 수 없는 에이전트입니다: {arg} (바꿀 수 있음: {', '.join(choices)})"
    session.switch(arg)
    ctx.save()
    return f"이제 {arg}와 대화합니다."


def _hooks(ctx: CommandContext, arg: str) -> str:
    """사용자가 설치한 Hook(C11 D23). Safety는 /safety로 따로 본다."""
    hooks = ctx.session.config.hooks
    lines = [f"Hook 자리: {', '.join(EVENTS)}"]
    if not hooks.specs:
        return "\n".join([*lines, "사용자 Hook: 없음(hooks.example.json을 hooks.json으로 복사하고 .env에 HOOKS_CONFIG=hooks.json)"])
    lines.append(f"사용자 Hook {len(hooks.specs)}개:")
    for spec in hooks.specs:
        match = "" if spec.event == "after_answer" else f"  {spec.match}"
        lines.append(f"  {spec.event:<12}{match}  {' '.join(spec.command)}")
    return "\n".join(lines)


def _safety(ctx: CommandContext, arg: str) -> str:
    """항상 켜진 Safety 검사와 안전 정책(C11 D23)."""
    safety = ctx.session.config.safety
    if safety is None:
        return "Safety가 붙어 있지 않습니다(진입점이 with_safety로 붙인다)."
    lines = ["항상 켜짐(끌 수 없음):", *(f"  {where:<12}  {what}" for where, what in ALWAYS_ON)]
    wrapped = [t.name for t in ctx.session.config.tools if t.untrusted_output]
    lines.append(f"  감쌀 Tool {len(wrapped)}개: {', '.join(wrapped) or '없음'}")
    policy = safety.policy
    if policy is None:
        lines.append("안전 정책: 없음(safety.example.json을 safety.json으로 복사하고 .env에 SAFETY_CONFIG=safety.json)")
    else:
        lines.append(f"안전 정책 {len(policy.rules)}개(before_tool):")
        for name, rule in policy.rules.items():
            paths = f", 경로 {', '.join(rule.paths)}" if rule.paths else ""
            lines.append(f"  {name:<20}  {rule.mode}{paths}")
    return "\n".join(lines)


def _skills(ctx: CommandContext, arg: str) -> str:
    if not ctx.skills:
        return "스킬이 없습니다(skills/ 폴더에 SKILL.md를 추가하세요)."
    return "\n".join(f"  {m.name}: {m.description}" for m in ctx.skills)


def _skill(ctx: CommandContext, arg: str) -> str:
    if not arg:
        return "사용법: /skill 이름 (목록은 /skills)"
    match = next((m for m in ctx.skills if m.name == arg), None)
    if match is None:
        return f"없는 스킬: {arg!r}. 목록은 /skills 로 보세요."
    ctx.session.add_user_message(f"다음 스킬의 지침을 따라 이후 답하라: {match.name}\n\n{read_skill(match).body}")
    return f"스킬 '{match.name}'의 지침을 대화에 넣었습니다. 이어서 질문하세요."


def _tokens(ctx: CommandContext, arg: str) -> str:
    last, total = ctx.session.last_usage, ctx.session.total_usage
    return "\n".join([
        f"마지막 턴: 입력 {last.input_tokens:,}(캐시 {last.cached_input_tokens:,}) / 출력 {last.output_tokens:,}",
        f"세션 누적: 입력 {total.input_tokens:,}(캐시 {total.cached_input_tokens:,}) / 출력 {total.output_tokens:,}",
        f"이력 크기: {ctx.session.history_tokens():,} / 기준 {ctx.compact_warn_tokens:,} (다음 호출에 보낼 토큰 수)",
    ])


def _compact(ctx: CommandContext, arg: str) -> str:
    session = ctx.session
    if not session.history:
        return "줄일 이력이 없습니다."

    def tokens_of(history: list[Message]) -> int:
        s = session.config
        return request_tokens(LLMRequest(config=s.llm_config, messages=history, system_prompt=s.system_prompt, tools=s.tools))

    try:
        new_history, report = compact(session.history, keep_turns=ctx.keep_turns, summarize=ctx.summarize, count=tokens_of)
    except Exception as e:  # 요약 모델 호출 실패 등. 이력은 그대로 둔다.
        return f"컴팩션 실패: {type(e).__name__}: {e}"
    if report.summarized_turns == 0:
        return f"최근 {ctx.keep_turns}턴뿐이라 줄일 것이 없습니다. (이력 크기 {report.before_tokens:,})"
    session.history = new_history
    ctx.save()
    if ctx.tracer:
        ctx.tracer.record("compact", None, before_tokens=report.before_tokens, after_tokens=report.after_tokens, summarized_turns=report.summarized_turns, trimmed_results=report.trimmed_results)
    return f"컴팩션: 오래된 {report.summarized_turns}턴을 요약했습니다(잘린 Tool 결과 {report.trimmed_results}개). 이력 크기 {report.before_tokens:,} → {report.after_tokens:,}"


def _sessions(ctx: CommandContext, arg: str) -> str:
    """저장된 세션 목록. 지금 세션에 표시를 붙인다(C9 D13)."""
    records = ctx.store.list()
    if not records:
        return "저장된 세션이 없습니다."
    lines = []
    for r in records:  # 목록 순서 번호는 세션이 늘면 밀리므로 바뀌지 않는 세션 번호 전체를 보인다(C92 Q10-8).
        mark = " ← 지금" if ctx.record is not None and r.id == ctx.record.id else ""
        lines.append(f"  {r.id}  {r.name or '(이름 없음)'}  ({r.updated.replace('T', ' ')}, {r.turns}턴){mark}")
    return "\n".join([*lines, "이어 가려면 /session 세션번호 를 입력하세요."])


def _session(ctx: CommandContext, arg: str) -> str:
    """세션 번호 전체로 세션을 골라 이어 간다(C9 D13, C92 Q10-8)."""
    if not arg:
        return "사용법: /session 세션번호 (목록은 /sessions)"
    if not ctx.store.exists(arg):
        return f"없는 세션입니다: {arg} (목록은 /sessions)"
    ctx.save()  # 바꾸기 전 세션을 저장해 둔다.
    ctx.record = ctx.store.load(arg, ctx.session.config.llm_config.provider)
    ctx.start_fresh(ctx.record.history, ctx.record.agent, ctx.record.memory, ctx.record.reflections)
    if ctx.tracer:
        ctx.tracer.session_id, ctx.tracer.turn = ctx.record.id, ctx.record.turns  # 같은 파일에서 턴 번호가 겹치지 않게 이어 센다
        ctx.tracer.record("session_resume", None, name=ctx.record.name)
    return f"세션 '{ctx.record.name}'을 이어 갑니다({ctx.record.turns}턴)."


def _session_name(ctx: CommandContext, arg: str) -> str:
    if not arg:
        return "사용법: /session-name 새이름"
    old_name = ctx.record.name if ctx.record else None
    try:
        ctx.store.rename(ctx.ensure_record(arg), arg)
    except ValueError as e:  # 빈 이름, 겹치는 이름
        return str(e)
    if ctx.tracer:
        ctx.tracer.record("session_rename", None, old_name=old_name, new_name=arg)
    return f"세션 이름: {arg}"


def _session_new(ctx: CommandContext, arg: str) -> str:
    ctx.save()
    session_id = new_session_id()
    ctx.record = SessionRecord(id=session_id, name="", provider=ctx.session.config.llm_config.provider)  # 이름은 첫 턴에 붙인다.
    ctx.start_fresh([])
    if ctx.tracer:
        ctx.tracer.session_id, ctx.tracer.turn = session_id, 0
    return f"새 세션을 시작합니다: {session_id}"


def _numbered(items: list[str]) -> list[str]:
    return [f"  {n}. {text}" for n, text in enumerate(items, start=1)] or ["  (없음)"]


def _memory(ctx: CommandContext, arg: str) -> str:
    """글로벌(보기만)과 세션 메모리를 나눠 보인다(C92 Q10-5)."""
    shared = ctx.global_memory.items() if ctx.global_memory else []
    items = ctx.memory.items()
    lines = []
    if ctx.global_memory:
        lines += [f"글로벌 메모리({ctx.global_memory.path.name}, 모든 세션. 파일을 직접 고칩니다):", *_numbered(shared)]
    lines += ["세션 메모리(이 세션만. /memory-add 내용, /memory-delete 번호):", *_numbered(items)]
    size = count_tokens("\n".join([*shared, *items]))
    if size > ctx.memory_warn_tokens:
        lines.append(f"※ 장기 메모리가 {size:,} 토큰입니다(기준 {ctx.memory_warn_tokens:,}). 매 호출마다 보내므로 줄이는 것이 좋습니다.")
    return "\n".join(lines)


def _memory_add(ctx: CommandContext, arg: str) -> str:
    try:
        n = ctx.memory.add(arg)
    except ValueError as e:
        return f"{e} 사용법: /memory-add 내용"
    ctx.reload_prompt()
    ctx.save()
    return f"세션 메모리 {n}번에 저장했습니다. 다음 턴부터 반영합니다."


def _number(store: MemoryStore | None, arg: str) -> int | None:
    return int(arg) if store and arg.isdigit() and 1 <= int(arg) <= len(store.items()) else None


def _memory_delete_confirm(ctx: CommandContext, arg: str) -> str | None:
    n = _number(ctx.memory, arg)
    return None if n is None else f"'{ctx.memory.items()[n - 1]}'을 지울까요?"


def _memory_delete(ctx: CommandContext, arg: str) -> str:
    n = _number(ctx.memory, arg)
    if n is None:
        return f"사용법: /memory-delete 번호 (1~{len(ctx.memory.items())})"
    ctx.memory.remove(n)
    ctx.reload_prompt()
    ctx.save()
    return f"{n}번을 지웠습니다. 다음 턴부터 반영합니다."


def _reflections(ctx: CommandContext, arg: str) -> str:
    items = ctx.reflections.items() if ctx.reflections else []
    if not items:
        return "저장된 교훈이 없습니다. /workflow reflexion 질문 으로 실패에서 배운 교훈이 쌓입니다."
    return "\n".join(f"  {n}. {text}" for n, text in enumerate(items, start=1))


def _reflection_delete_confirm(ctx: CommandContext, arg: str) -> str | None:
    n = _number(ctx.reflections, arg)
    return None if n is None else f"'{ctx.reflections.items()[n - 1]}'을 지울까요?"


def _reflection_delete(ctx: CommandContext, arg: str) -> str:
    n = _number(ctx.reflections, arg)
    if n is None:
        return f"사용법: /reflection-delete 번호 (1~{len(ctx.reflections.items()) if ctx.reflections else 0})"
    ctx.reflections.remove(n)
    ctx.save()
    return f"교훈 {n}번을 지웠습니다. 다음 reflexion 실행부터 반영합니다."


STATUS = {"approved": "승인", "rejected": "거부", "no_evidence": "근거 없음", "completed": "완료", "gate_failed": "gate 실패", "passed": "통과", "limit": "상한", "eval_failed": "평가 오류", "agreed": "합의", "decided": "정리", "failed": "실패"}


def _count(outcome: Outcome, count_label: str) -> str:
    return f" ({count_label} {outcome.revisions})" if count_label else ""


def outcome_line(outcome: Outcome, count_label: str) -> str:
    """끝 줄(outcome message): 한국어 상태와 워크플로의 횟수 이름(C23 Q6). 채팅과 walkthrough가 함께 쓴다."""
    return f"▸ 워크플로 끝: {STATUS.get(outcome.status, outcome.status)}{_count(outcome, count_label)}"


def _report(ctx: CommandContext, outcome: Outcome) -> str:
    """워크플로 결과를 문장으로. 승인 대기면 승인 요청을 두고, 끝났으면 결과를 채팅 이력에 한 턴으로 붙인다(C10 D5)."""
    workflow = ctx.runner().workflows.get(outcome.workflow)
    label = workflow.count_label if workflow else ""
    if outcome.status == WAITING:
        ctx.waiting = outcome
        return f"[승인 요청] {outcome.workflow}{_count(outcome, label)}\n{outcome.draft}"
    ctx.waiting = None
    if outcome.answer:  # 승인과 근거 없음만 붙인다. 거부는 붙이지 않는다.
        ctx.session.history = [*ctx.session.history, UserMessage(content=outcome.question), AssistantMessage(content=outcome.answer)]
        ctx.ensure_record(auto_name(outcome.question))
        ctx.save()
    return outcome_line(outcome, label) + (f"\n{outcome.answer}" if outcome.answer else "")


def _no_workflows(ctx: CommandContext) -> str | None:
    return None if ctx.workflows else "워크플로를 쓸 수 없습니다."


def _workflows(ctx: CommandContext, arg: str) -> str:
    if reason := _no_workflows(ctx):
        return reason
    lines = ["워크플로:", *(f"  {w.name}: {w.description}" for w in ctx.workflows.workflows.values())]
    pending = ctx.runner().pending()
    lines.append("승인 대기:" if pending else "승인 대기: 없음")
    lines += [f"  {n}. {o.workflow}  {o.question[:30]}  ({o.started.replace('T', ' ')})" for n, o in enumerate(pending, start=1)]
    return "\n".join([*lines, "시작은 /workflow 이름 요청, 이어 가기는 /workflow-resume 번호"])


def _workflow(ctx: CommandContext, arg: str) -> str:
    if reason := _no_workflows(ctx):
        return reason
    name, _, question = arg.partition(" ")
    if not question.strip():
        return "사용법: /workflow 이름 요청 (목록은 /workflows)"
    try:
        return _report(ctx, ctx.runner().start(name, question.strip()))
    except ValueError as e:  # 없는 워크플로, 문서 색인 없음
        return str(e)


def _workflow_resume(ctx: CommandContext, arg: str) -> str:
    if reason := _no_workflows(ctx):
        return reason
    pending = ctx.runner().pending()
    if not arg.isdigit() or not 1 <= int(arg) <= len(pending):
        return f"사용법: /workflow-resume 번호 (1~{len(pending)}, 목록은 /workflows)" if pending else "승인 대기 중인 워크플로가 없습니다."
    return _report(ctx, pending[int(arg) - 1])


COMMANDS = [
    Command("/reset", "대화 이력 비우기", _reset),
    Command("/history", "이력 보기", _history),
    Command("/tools", "사용 중인 Tool 보기", _tools),
    Command("/skills", "스킬 목록 보기", _skills),
    Command("/agents", "에이전트 목록 보기", _agents),
    Command("/agent 이름", "지금 대화하는 에이전트 보기, 바꾸기(이름을 빼면 보기)", _agent),
    Command("/hooks", "설치한 Hook 보기", _hooks),
    Command("/safety", "항상 켜진 Safety 검사와 안전 정책 보기", _safety),
    Command("/skill 이름", "스킬 지침을 대화에 넣기", _skill),
    Command("/tokens", "마지막 턴, 세션 누적, 이력 크기 토큰 보기", _tokens),
    Command("/compact", "오래된 턴을 요약해 이력 줄이기", _compact),
    Command("/sessions", "저장된 세션 목록 보기", _sessions),
    Command("/session 세션번호", "세션 번호로 세션을 골라 이어 가기", _session),
    Command("/session-name 새이름", "지금 세션 이름 바꾸기", _session_name),
    Command("/session-new", "새 세션 시작", _session_new),
    Command("/memory", "글로벌과 세션 메모리 보기", _memory),
    Command("/memory-add 내용", "세션 메모리에 더하기", _memory_add),
    Command("/memory-delete 번호", "세션 메모리에서 지우기(확인 후)", _memory_delete, confirm=_memory_delete_confirm),
    Command("/reflections", "이 세션에서 reflexion이 저장한 교훈 보기", _reflections),
    Command("/reflection-delete 번호", "저장된 교훈 지우기(확인 후)", _reflection_delete, confirm=_reflection_delete_confirm),
    Command("/workflows", "워크플로 목록과 승인 대기 실행 보기", _workflows),
    Command("/workflow 이름 요청", "워크플로 시작(예: /workflow answer-check 질문)", _workflow),
    Command("/workflow-resume 번호", "승인 대기 중인 워크플로 이어 가기", _workflow_resume),
]


def find_command(line: str, commands: list[Command] = COMMANDS) -> tuple[Command, str] | None:
    """입력 줄에서 명령과 인자를 찾는다. 없는 명령이면 None."""
    name, _, arg = line.strip().partition(" ")
    command = next((c for c in commands if c.name == name), None)
    return None if command is None else (command, arg.strip())


def help_text(app_commands: list[tuple[str, str]] = ()) -> str:
    """명령 목록. 응용에만 있는 명령(사용법, 설명)을 앞에 붙인다."""
    rows = [*app_commands, *((c.usage, c.help) for c in COMMANDS)]
    return "명령 목록:\n" + "\n".join(f"  {usage}{' ' * (22 - _width(usage))}{text}" for usage, text in rows)


def _width(text: str) -> int:
    """터미널에 보이는 폭. 한글처럼 넓은 글자는 두 칸이다."""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
