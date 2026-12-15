"""OpenAI 어댑터: 공통 형식과 Responses API 형식을 서로 변환한다.

조절 가능한 환경 변수: OPENAI_API_KEY, OPENAI_MODEL, OPENAI_MAX_OUTPUT_TOKENS
"""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import cache
from typing import Any

from openai import OpenAI  # 절대 import이므로 이 파일 이름(openai.py)과 충돌하지 않는다.

from ai_agent_dock.env import env_int, env_str

from . import client_options
from ..types import (
    AssistantMessage,
    LLMConfig,
    LLMRequest,
    LLMResponse,
    Message,
    Tool,
    ToolCall,
    ToolMessage,
    UserMessage,
)

DEFAULT_MODEL = "gpt-6-luna"


@cache
def _client() -> OpenAI:
    # OPENAI_API_KEY는 SDK가 환경에서 읽는다. 연결을 재사용하려고 한 번만 만든다.
    return OpenAI(**client_options())  # 제한 시간과 재시도는 .env로 정한다(C92 Q11).


def to_input(history: list[Message]) -> list[Any]:
    """공통 대화 이력을 Responses API의 input 항목 목록으로 바꾼다."""
    items: list[Any] = []
    for m in history:
        if isinstance(m, UserMessage):
            items.append({"role": "user", "content": m.content})
        elif isinstance(m, AssistantMessage):
            if m.raw:
                # 원본 항목(추론 항목 포함)을 그대로 돌려줘야 모델이 이전 판단을 이어 간다.
                items.extend(m.raw)
            else:
                if m.content:
                    items.append({"role": "assistant", "content": m.content})
                for c in m.tool_calls:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": c.id,
                            "name": c.name,
                            "arguments": json.dumps(c.arguments, ensure_ascii=False),
                        }
                    )
        elif isinstance(m, ToolMessage):
            items.append(
                {"type": "function_call_output", "call_id": m.tool_call_id, "output": m.content or ""}
            )
        else:
            raise ValueError(f"알 수 없는 메시지 종류: {type(m).__name__}")
    return items


def to_tools(tools: list[Tool]) -> list[dict[str, Any]]:
    # strict 기본값에 기대지 않고 명시한다. strict=True는 스키마 제약이 까다롭다.
    return [
        {
            "type": "function",
            "name": t.name,
            "description": t.description,
            "parameters": t.parameters,
            "strict": False,
        }
        for t in tools
    ]


def parse(response: Any) -> LLMResponse:
    """Responses API 응답을 공통 형식으로 바꾼다."""
    # 출력 한도에서 잘린 응답이면 Tool 인자가 불완전할 수 있다.
    truncated = None
    if getattr(response, "status", None) == "incomplete":
        truncated = "응답이 출력 토큰 한도에서 잘려 Tool 인자가 불완전하다"
    calls: list[ToolCall] = []
    for item in response.output:
        if item.type != "function_call":
            continue
        error = truncated
        try:
            args = json.loads(item.arguments or "{}")
            if not isinstance(args, dict):
                raise ValueError("인자가 JSON 객체가 아님")
        except ValueError as e:  # JSONDecodeError도 ValueError의 하위 클래스다.
            args, error = {}, error or f"잘못된 Tool 인자: {e}"
        calls.append(ToolCall(id=item.call_id, name=item.name, arguments=args, error=error))
    usage = getattr(response, "usage", None)  # 사용량이 없는 응답도 있으니 없으면 None으로 둔다.
    return LLMResponse(
        text=response.output_text or None,
        tool_calls=calls,
        raw=list(response.output),
        input_tokens=usage.input_tokens if usage else None,
        output_tokens=usage.output_tokens if usage else None,
        # OpenAI는 긴 앞부분을 자동으로 캐시한다. input_tokens에는 캐시분이 포함되어 있다.
        cached_input_tokens=getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", None),
    )


def config_from_env() -> LLMConfig:
    """환경 변수로 OpenAI 설정을 만든다. 없으면 기본값을 쓴다(출력 한도는 API 기본값)."""
    return LLMConfig(
        provider="openai",
        model=env_str("OPENAI_MODEL", DEFAULT_MODEL),
        max_output_tokens=env_int("OPENAI_MAX_OUTPUT_TOKENS"),
    )


def build_request(request: LLMRequest) -> dict[str, Any]:
    """요청 한 번의 입력으로 responses.create 인자를 만든다. 네트워크 호출은 하지 않는다."""
    kwargs: dict[str, Any] = {"model": request.config.model, "input": to_input(request.messages)}
    if request.config.max_output_tokens:
        kwargs["max_output_tokens"] = request.config.max_output_tokens
    if request.tools:
        kwargs["tools"] = to_tools(request.tools)
        if not request.allow_tool_calls:
            kwargs["tool_choice"] = "none"
    if request.system_prompt:
        kwargs["instructions"] = request.system_prompt
    return kwargs


def call(request: LLMRequest, on_text_delta: Callable[[str], None] | None = None) -> LLMResponse:
    """모델을 한 번 호출한다. on_text_delta를 주면 스트리밍으로 받으며 글자 조각이 올 때마다 호출한다."""
    kwargs = build_request(request)
    if on_text_delta is None:
        return parse(_client().responses.create(**kwargs))
    with _client().responses.stream(**kwargs) as stream:
        for event in stream:
            if event.type == "response.output_text.delta":
                on_text_delta(event.delta)
        # 글자 조각만 우리가 전달하고, 최종 응답은 SDK가 조립한 결과를 기존 parse()로 바꾼다(Tool 인자 포함).
        return parse(stream.get_final_response())
