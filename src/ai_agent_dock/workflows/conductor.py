"""conductor 워크플로(C91-1): 
conductor 에이전트가 질문의 의도와 구조를 읽어 shape 하나로 분류하고, 코드가 C90 선택 기준표(SHAPES)로 실행 방법(워크플로 하나 또는 main)을 골라 실행한다. 
실행 방법이 워크플로이면 그 그래프를 그대로 돌린다.
실행 전에 conductor가 실행 계획(의도, 구조, 실행 경로)을 보여 주고, 모호하면 이유를 붙여 묻는다.
실행 계획은 JSON으로, shape·mode·clarify·why·question을 가진다. 
shape는 SHAPES에 있는 값이어야 하고, mode는 clear·confirm·ask 중 하나여야 한다. 
clarify는 되묻기 글, why는 이유, question은 정리한 질문이다. 
되묻기 상한(MAX_CLARIFY)까지 되묻고도 모호하면 main으로 넘긴다. 
되묻기 글이 없거나 모호하면 main으로 넘긴다. 
정리한 질문이 없으면 원래 질문(과 사용자가 더한 말)을 넘긴다. 
main이나 고른 워크플로에는 정리한 질문 뒤에 "원래 질문:"을 붙여 넘긴다(Q7). 

실행 전에 늘 실행 계획(의도, 구조, 실행 경로)을 보인다(Q1). 실행 경로는 LLM이 아니라 표가 붙인다(Q1-3).
mode가 clear면 기다리지 않고, confirm과 ask는 이유를 붙여 묻고 기다린다(Q1-1, Q1-2). 답은 승인 답 그대로다:
confirm은 approve면 진행, ask는 approve면 main, revise:글이면 글을 더해 다시 분류, reject면 멈춤(4.4절).
고른 워크플로는 이 노드 안에서 그 그래프를 그대로 돌린다(Q4). 쓸 수 없거나 못 읽으면 main(4.5절).
"""

from __future__ import annotations

import json
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from ..core.orchestration import Workflow, WorkflowContext, ask_agent
from .common import missing_agents

NAME = "conductor"
CONDUCTOR = "conductor"
MAIN = "main"  # 실행 방법 이름. 에이전트 이름(core.agents.MAIN)과 글자는 같지만 표의 값이다.
MAX_CLARIFY = 1  # 되묻기 상한(Q5-1). 다시 분류해도 모호하면 main
MODES = ("clear", "confirm", "ask")
UNREAD = "unread"  # 못 읽었을 때 결과에 남기는 shape. 진짜 other와 구분해 분류를 센다(코드 리뷰)
FIELDS = ("intent", "structure", "shape", "mode", "clarify", "why", "question")

# shape → (실행 방법, 실행 경로). C90 5.3절 선택 기준표(Q28 "같으면 워크플로")와 같게 둔다(Q3).
# 근거: eval-20261127-135231-e3a9, eval-20261128-091240-b8f8. C90을 다시 돌려 기준표가 바뀌면 이 표를 고친다.
# shape의 정의와 고르는 순서는 agents/conductor/AGENT.md의 표에 있다(이름이 같은지는 테스트가 본다).
SHAPES = {
    "simple":       ("routing",                 "router가 에이전트 하나를 고름 → 그 에이전트가 답"),
    "dependent":    ("plan-and-execute",        "planner가 단계를 씀 → 단계마다 차례로 실행 → 합쳐 답"),
    "multi":        ("orchestrator-workers",    "orchestrator가 작업을 나눔 → worker들이 동시에 조사 → aggregator가 합침"),
    "noevidence":   ("corrective-rag",          "문서 찾기 → grader가 조각 평가 → (없으면 다시 찾기) → 고른 조각으로 답"),
    "judgment":     ("evaluator-optimizer",     "main이 답을 씀 → evaluator가 기준표로 평가 → 고쳐 쓰기"),
    "classify":     (MAIN,                      "main이 답"),
    "other":        (MAIN,                     "main이 답"),
}


class State(TypedDict, total=False):
    workflow: str
    question: str
    started: str
    status: str  # running, rejected, 그리고 고른 워크플로가 끝난 상태(completed, passed …)
    label: str  # conductor가 마지막으로 낸 답(원문)
    plan: dict | None  # 읽은 JSON. 못 읽으면 None
    answers: list[str]  # 되물었을 때 사용자가 한 답
    shape: str  # 고른 shape(평가의 expect_shape)
    route: str  # 고른 실행 방법(평가의 expect_route)
    revisions: int  # 기다린(confirm, ask) 횟수
    decision: str  # approve, reject, revise
    workers: list[str]
    answer: str


def conductor_prompt(question: str, answers: list[str]) -> str:
    added = "\n\nClarification:\n" + "\n".join(f"- {a}" for a in answers) if answers else ""
    return f"질문: {question}{added}"


def read_plan(label: str) -> dict | None:
    """conductor의 JSON을 읽는다. 코드 울타리와 앞뒤 글은 버리고 첫 { 부터 마지막 } 까지(C18과 같음).
    칸이 문자열이 아니거나, shape·mode가 목록에 없거나, 되묻는데 물을 말이 없으면 None."""
    try:
        data = json.loads(label[label.index("{") : label.rindex("}") + 1])
        plan = {k: data.get(k, "").strip() for k in FIELDS}
    except (ValueError, AttributeError):  # JSON이 아님, 객체가 아님, 문자열이 아닌 칸
        return None
    if plan["shape"] not in SHAPES or plan["mode"] not in MODES or (plan["mode"] != "clear" and not plan["clarify"]):
        return None
    return plan


def plan_text(plan: dict) -> str:
    runner, path = SHAPES[plan["shape"]]
    return f"실행 계획\n  의도: {plan['intent']}\n  구조: {plan['structure']} ({plan['shape']})\n  실행 경로: {runner}: {path}"


def ask_text(plan: dict) -> str:
    """기다릴 때 보이는 글(draft). 채팅의 승인 메뉴(1 승인, 2 거부, 3 다르게 요청)로 답한다."""
    how = "1) 승인이면 이대로 실행하고, 3) 다르게 요청이면 고칠 점을 더해 다시 분류합니다." if plan["mode"] == "confirm" else "3) 다르게 요청을 고르고 답을 쓰세요. 1) 승인이면 답 없이 main이 답합니다."
    return f"{plan_text(plan)}\n\n{plan['clarify']}\n(이유: {plan['why'] or '이유를 적지 않았습니다'})\n{how}"


def handoff_question(state: State) -> str:
    """정리한 질문에 원래 질문을 붙인다(Q7). 정리한 글이 없거나 같으면 원래 질문만.
    되물은 답은 늘 붙인다. 정리할 때 LLM이 빠뜨려도 잃지 않게(코드 리뷰)."""
    original = state["question"]
    rewritten = (state.get("plan") or {}).get("question", "")
    text = f"{rewritten}\n\n원래 질문: {original}" if rewritten and rewritten != original else original
    answers = state.get("answers", [])
    return text + ("\n\n사용자가 더한 말: " + "; ".join(answers) if answers else "")


def build(ctx: WorkflowContext) -> StateGraph:
    def classify(state: State) -> State:
        ctx.progress("분류: conductor가 의도, 구조, shape를 정리한다")
        try:
            label = ask_agent(ctx.team.config_for(CONDUCTOR, ctx.base), conductor_prompt(state["question"], state.get("answers", [])))
        except Exception as e:  # 분류에 실패하면 main(다시 부르지 않는다)
            label = f"오류: {type(e).__name__}"
        plan = read_plan(label)
        if plan is None:
            ctx.progress(f'분류하지 못해 main("{label[:80]}")')
            return {"label": label, "plan": None, "shape": UNREAD, "route": MAIN}
        update = {"label": label, "plan": plan, "shape": plan["shape"], "route": SHAPES[plan["shape"]][0]}
        if plan["mode"] != "clear" and state.get("revisions", 0) >= MAX_CLARIFY:
            ctx.progress(plan_text(plan))
            ctx.progress(f"되묻기 상한({MAX_CLARIFY}번)에 이르러 main")
            return {**update, "route": MAIN}
        if plan["mode"] == "clear":
            ctx.progress(plan_text(plan))
        return update

    def clarify(state: State) -> State:
        # interrupt는 노드 맨 앞에 둔다. 재개하면 이 노드를 처음부터 다시 실행하기 때문이다(C10 V7).
        answer = interrupt({"draft": ask_text(state["plan"]), "revisions": state.get("revisions", 0)})
        kind, _, text = str(answer).partition(":")
        revisions = state.get("revisions", 0) + 1
        if kind == "reject":
            return {"decision": "reject", "status": "rejected", "revisions": revisions}
        if kind == "revise" and text.strip():
            return {"decision": "revise", "answers": [*state.get("answers", []), text.strip()], "revisions": revisions}
        if state["plan"]["mode"] == "ask":  # 답 없이 승인: 물은 것을 모르니 main
            ctx.progress("답이 없어 main")
            return {"decision": "approve", "route": MAIN, "revisions": revisions}
        return {"decision": "approve", "revisions": revisions}

    def run(state: State) -> State:
        route, question = state["route"], handoff_question(state)
        if route != MAIN:
            from . import WORKFLOWS  # 고를 워크플로 목록. 이 파일이 그 목록에 들어 있어 실행할 때 가져온다.

            workflow = next(w for w in WORKFLOWS if w.name == route)
            reason = workflow.unavailable(ctx)
            if reason is None:
                ctx.progress(f"{route} 실행")
                start = {"workflow": route, "question": question, "started": state.get("started", ""), "status": "running", "revisions": 0}
                values = workflow.build(ctx).compile().invoke(start)  # 부모의 체크포인트를 함께 써서 안쪽 승인도 멈출 수 있다(Q4).
                return {"status": values.get("status", "completed"), "answer": values.get("answer"), "workers": values.get("workers")}
            ctx.progress(f"{route}를 쓸 수 없어 main({reason})")
        ctx.progress("main 실행")
        return {"route": MAIN, "status": "completed", "answer": ask_agent(ctx.config, question)}

    def after_classify(state: State) -> str:
        plan = state.get("plan")
        return "clarify" if plan and plan["mode"] != "clear" and state.get("revisions", 0) < MAX_CLARIFY else "run"

    def after_clarify(state: State) -> str:
        return {"reject": END, "revise": "classify"}.get(state["decision"], "run")

    graph = StateGraph(State)
    for name, node in [("classify", classify), ("clarify", clarify), ("run", run)]:
        graph.add_node(name, node)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges("classify", after_classify, ["clarify", "run"])
    graph.add_conditional_edges("clarify", after_clarify, ["classify", "run", END])
    graph.add_edge("run", END)
    return graph


def unavailable(ctx: WorkflowContext) -> str | None:
    return missing_agents(ctx, NAME, {CONDUCTOR, "main"})


WORKFLOW = Workflow(
    name=NAME,
    description="conductor가 질문의 의도와 구조를 보이고(모호하면 이유를 붙여 묻고), 질문의 shape에 맞는 실행 방법 하나(C90 기준표)를 골라 돌린다",
    build=build,
    unavailable=unavailable,
    count_label="되묻기 횟수",
)
