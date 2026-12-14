"""conductor 워크플로 테스트(C91-1, 가짜 모델): 실행 계획, 모양 → 실행 방법 표, clear/confirm/ask, 되묻기 상한, 못 읽음과 쓸 수 없음은 main, 평가의 expect_shape."""

import json
from pathlib import Path

from fakes import TEST_CONFIG, final
from langgraph.checkpoint.memory import InMemorySaver

from ai_agent_dock.core.agents import MAIN, AgentTeam, load_agents
from ai_agent_dock.core.evals import Case
from ai_agent_dock.core.evals.score import check_workflow
from ai_agent_dock.core.orchestration import WAITING, WorkflowContext, WorkflowRunner
from ai_agent_dock.core.runtime.types import AgentConfig
from ai_agent_dock.workflows import WORKFLOWS
from ai_agent_dock.workflows.conductor import MAX_CLARIFY, SHAPES, read_plan

AGENTS = Path(__file__).resolve().parent.parent / "agents"


class Recorder:
    def __init__(self, responses):
        self.responses, self.requests = list(responses), []

    def __call__(self, request, on_text_delta=None):
        self.requests.append(list(request.messages))  # 부른 때의 메시지(루프가 뒤에 이력을 더한다)
        return self.responses.pop(0)


def plan(shape="classify", mode="clear", question="정리한 질문", clarify="", why=""):
    return final(json.dumps({"intent": "알고 싶은 것", "structure": "질문 구조", "shape": shape, "mode": mode, "clarify": clarify, "why": why, "question": question}, ensure_ascii=False))


def runner(responses):
    llm = Recorder(responses)
    team = AgentTeam(load_agents(AGENTS))
    base = AgentConfig(llm_config=TEST_CONFIG, tools=[], llm=llm)
    lines = []
    context = WorkflowContext(config=team.config_for(MAIN, base), team=team, base=base, progress=lines.append)
    return WorkflowRunner(WORKFLOWS, context, InMemorySaver()), llm, lines


def last_user(messages):
    return messages[-1].content


# --- 표 ---


def test_table_has_c90_shapes_and_only_known_runners():
    names = {w.name for w in WORKFLOWS}
    assert set(SHAPES) == {"simple", "dependent", "multi", "noevidence", "judgment", "classify", "other"}
    assert all(runner in names | {"main"} for runner, _ in SHAPES.values())
    assert SHAPES["multi"][0] == "orchestrator-workers" and SHAPES["other"][0] == "main"


def test_agent_md_defines_exactly_the_table_shapes():
    text = (AGENTS / "conductor" / "AGENT.md").read_text()
    section = text.split("### `shape`", 1)[1].split("\n#", 1)[0]
    defined = {line.split("`")[1] for line in section.splitlines() if line.startswith("| ") and "`" in line} - {"shape"}  # 머리 줄은 뺀다
    assert defined == set(SHAPES)


def test_the_prompt_is_the_question_then_the_added_answers():
    run, llm, _ = runner([plan(mode="ask", clarify="어느 장?", why="대상이 없다"), plan(), final("답")])

    waiting = run.start("conductor", "그 설정")
    run.resume(waiting.run_id, "revise:C4")

    assert last_user(llm.requests[0]) == "질문: 그 설정"
    assert last_user(llm.requests[1]) == "질문: 그 설정\n\nClarification:\n- C4"


def test_read_plan_rejects_bad_json_shapes_and_modes():
    good = plan().text
    assert read_plan(f"```json\n{good}\n```")["shape"] == "classify"  # 코드 울타리는 버린다
    assert read_plan("모르겠습니다") is None
    assert read_plan(plan(shape="poem").text) is None
    assert read_plan(plan(mode="maybe").text) is None
    assert read_plan(plan(mode="ask", clarify="").text) is None  # 되물을 말이 없으면 못 읽음


# --- clear: 계획을 보이고 바로 실행 ---


def test_clear_shows_plan_and_runs_the_table_workflow():
    run, llm, lines = runner([plan(shape="simple"), final("chat"), final("안녕하세요")])  # conductor → router → chat 에이전트

    outcome = run.start("conductor", "인사해 줘")

    assert (outcome.status, outcome.route, outcome.shape, outcome.answer, outcome.revisions) == ("completed", "routing", "simple", "안녕하세요", 0)
    shown = "\n".join(lines)
    assert "의도: 알고 싶은 것" in shown and "구조: 질문 구조" in shown and "실행 경로: routing" in shown


def test_runner_gets_the_rewritten_question_with_the_original():
    run, llm, _ = runner([plan(question="A와 B를 각각 알려 줘"), final("답")])

    run.start("conductor", "음 A랑.. B도 좀")

    assert last_user(llm.requests[1]) == "A와 B를 각각 알려 줘\n\n원래 질문: 음 A랑.. B도 좀"


def test_unreadable_plan_goes_to_main():
    run, llm, lines = runner([final("모르겠습니다"), final("main의 답")])

    outcome = run.start("conductor", "질문")

    assert (outcome.route, outcome.shape, outcome.answer) == ("main", "unread", "main의 답")  # 진짜 other와 구분한다
    assert last_user(llm.requests[1]) == "질문"
    assert any("분류하지 못해 main" in line for line in lines)


def test_an_unavailable_workflow_falls_back_to_main():
    run, _, lines = runner([plan(shape="noevidence"), final("main의 답")])  # corrective-rag는 문서 색인이 없어 쓸 수 없다

    outcome = run.start("conductor", "질문")

    assert (outcome.route, outcome.answer) == ("main", "main의 답")
    assert any("corrective-rag를 쓸 수 없어 main" in line for line in lines)


# --- confirm, ask: 이유를 붙여 묻고 기다린다 ---


def test_confirm_waits_with_plan_and_reason_then_approve_runs():
    run, _, _ = runner([plan(mode="confirm", clarify="이렇게 이해했습니다. 맞나요?", why="두 문서에 비슷한 값이 있다"), final("답")])

    waiting = run.start("conductor", "질문")
    assert waiting.status == WAITING
    assert "이렇게 이해했습니다. 맞나요?" in waiting.draft and "이유: 두 문서에 비슷한 값이 있다" in waiting.draft and "실행 경로: main" in waiting.draft

    done = run.resume(waiting.run_id, "approve")
    assert (done.status, done.route, done.answer, done.revisions) == ("completed", "main", "답", 1)


def test_ask_answer_is_added_and_the_question_is_classified_again():
    run, llm, _ = runner([plan(mode="ask", clarify="어느 장을 말하나요?", why="대상이 없다"), plan(question="C4의 설정"), final("답")])

    waiting = run.start("conductor", "그 설정 알려 줘")
    done = run.resume(waiting.run_id, "revise:C4")

    assert "Clarification:\n- C4" in last_user(llm.requests[1])
    assert last_user(llm.requests[2]) == "C4의 설정\n\n원래 질문: 그 설정 알려 줘\n\n사용자가 더한 말: C4"  # 정리한 질문이 있어도 답을 잃지 않는다
    assert (done.status, done.answer, done.revisions) == ("completed", "답", 1)


def test_ask_approved_without_an_answer_goes_to_main():
    run, _, lines = runner([plan(shape="simple", mode="ask", clarify="무엇을?", why="대상이 없다"), final("main의 답")])

    waiting = run.start("conductor", "그거")
    done = run.resume(waiting.run_id, "approve")

    assert (done.route, done.answer) == ("main", "main의 답")


def test_still_ambiguous_after_the_limit_goes_to_main():
    assert MAX_CLARIFY == 1
    ask = plan(shape="simple", mode="ask", clarify="무엇을?", why="대상이 없다")
    run, _, lines = runner([ask, ask, final("main의 답")])

    waiting = run.start("conductor", "그거")
    done = run.resume(waiting.run_id, "revise:저거")

    assert (done.status, done.route, done.answer, done.revisions) == ("completed", "main", "main의 답", 1)
    assert any("되묻기 상한" in line for line in lines)
    assert any("실행 계획" in line for line in lines)  # 상한에 걸려도 계획을 보인다(Q1)


def test_reject_stops():
    run, _, _ = runner([plan(mode="confirm", clarify="맞나요?", why="확신이 없다")])

    waiting = run.start("conductor", "질문")
    done = run.resume(waiting.run_id, "reject")

    assert (done.status, done.answer) == ("rejected", None)


# --- 평가 ---


def test_expect_shape_is_checked():
    case = Case(id="x", category="conductor", question="q", workflow="conductor", expect_shape="multi")
    assert check_workflow(case, "completed", 0, shape="multi") == []
    assert check_workflow(case, "completed", 0, shape="simple") == ["모양이 multi가 아니라 simple이었다"]


def test_the_result_file_keeps_the_picked_shape_and_runner_every_run():
    from ai_agent_dock.core.evals import evaluate

    llm = Recorder([plan(shape="classify"), final("판정: clean"), plan(shape="other"), final("판정: clean")])
    team = AgentTeam(load_agents(AGENTS))
    base = AgentConfig(llm_config=TEST_CONFIG, tools=[], llm=llm)

    def workflows(config):
        return WorkflowRunner(WORKFLOWS, WorkflowContext(config=config, team=team, base=base), InMemorySaver())

    case = Case(id="c", category="conductor", question="q", workflow="conductor", expect_shape="classify")
    result = evaluate(case, lambda c: team.config_for(MAIN, base), repeat=2, workflows=workflows)

    assert result.picked == ["classify → main", "other → main"] and result.passes == 1


def test_an_empty_reason_still_asks_and_says_so():
    run, _, _ = runner([plan(mode="ask", clarify="무엇을?", why="")])

    waiting = run.start("conductor", "그거")

    assert waiting.status == WAITING and "(이유: 이유를 적지 않았습니다)" in waiting.draft
