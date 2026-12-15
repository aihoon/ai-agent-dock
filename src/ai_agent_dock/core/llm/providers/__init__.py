"""제공자별 어댑터. 각 모듈은 config_from_env()와 call(request, on_text_delta)을 제공한다."""

from ....env import env_float, env_int


def client_options() -> dict:
    """SDK client의 제한 시간과 재시도(C92 Q11). 재시도(연결 오류, 429, 5xx)는 SDK가 한다. 0이면 재시도하지 않는다."""
    return {"timeout": env_float("LLM_TIMEOUT", 120.0), "max_retries": env_int("LLM_MAX_RETRIES", 2, minimum=0)}
