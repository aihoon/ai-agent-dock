"""대화형 CLI(서버 없이). 여러 턴의 대화를 이어 가며, 앞의 질문과 답을 기억한다.

사용법:
  uv run python examples/chat.py                                # .env 의 LLM_PROVIDER 로 대화
  uv run python examples/chat.py --provider anthropic           # 제공자를 인자로 지정(환경 변수보다 우선)
  uv run python examples/chat.py --no-stream                    # 일괄 응답(생략하면 .env 의 AGENT_STREAM, 없으면 스트리밍)
  uv run python examples/chat.py --session 20261215-102311-7f18 # 저장된 세션을 이어 간다(생략하면 새 세션)

부품 설정(MCP, Safety, Hook, 스킬, 문서 색인)과 스텝 상한은 .env 로만 정한다(C92 Q15).
부품을 만들고 연결하는 일은 composition root(ai_agent_dock.engine 의 build_engine, open_session)가 한다(C92).
서버(uv run agent-dock-server)와 터미널 client(uv run agent-dock)도 같은 것을 쓴다.
명령: /help 로 목록을 본다. /exit 와 /help 는 이 파일에, 나머지 명령은 core/commands.py 에 있다.
턴 도중 Ctrl+C 는 그 턴만 취소한다.
"""

import argparse
import logging
from contextlib import ExitStack

from dotenv import load_dotenv

from ai_agent_dock.core.agents import MAIN
from ai_agent_dock.core.session.store import SessionStore
from ai_agent_dock.engine import APP_COMMANDS, HELP, build_engine, open_session  # noqa: F401 (APP_COMMANDS는 테스트가 본다)
from ai_agent_dock.engine.terminal import TerminalIO


def main():
    parser = argparse.ArgumentParser(description="대화형 CLI")
    parser.add_argument("--provider", help="LLM 제공자(openai, anthropic). 생략하면 .env의 LLM_PROVIDER, 없으면 openai")
    parser.add_argument(
        "--stream",
        action=argparse.BooleanOptionalAction,
        help="스트리밍(--stream) 또는 일괄 응답(--no-stream). 생략하면 .env의 AGENT_STREAM, 없으면 스트리밍",
    )
    parser.add_argument("--session", help="이어 갈 세션의 전체 번호(/sessions 로 확인). 생략하면 새 세션")
    args = parser.parse_args()

    load_dotenv()  # 시작점에서 .env 를 한 번만 읽는다.
    logging.basicConfig(level=logging.ERROR)  # 진행 표시와 섞이지 않게 로그는 오류만 보인다.
    with ExitStack() as stack:  # build_engine 이 연 것(MCP 서버 연결, 체크포인트 DB)을 채팅이 끝날 때 닫는다.
        engine = build_engine(stack, provider=args.provider, stream=args.stream)
        if args.session and not SessionStore(engine.sessions_dir).exists(args.session):
            raise SystemExit(f"없는 세션입니다: {args.session}")
        session = open_session(engine, TerminalIO(), args.session)
        print(session.opened)
        print(f"대화를 시작합니다({'스트리밍' if engine.stream else '일괄 응답'}). 명령을 보려면 /help 를 입력하세요.")
        repl(session)


def repl(session) -> None:
    while True:
        agent = session.ctx.session.agent
        try:
            line = input("> " if agent == MAIN else f"[{agent}] > ").strip()  # 지금 대화 상대(C21 Q13)
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line == "/exit":
            break
        if line == "/help":
            print(HELP)
            continue
        session.handle(line)


if __name__ == "__main__":
    main()
