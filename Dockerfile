# AI Agent Dock 서버(C92). 컨테이너 하나, 확장 없음.
#   docker build -t ai-agent-dock .
#   실행은 scripts/docker-run.sh (빌드까지 한다)
# .env는 이미지에 넣지 않고 실행할 때 --env-file로 넘긴다. data/(세션, 메모리, 색인, 체크포인트)는 볼륨이다.
# mcp.json, safety.json, hooks.json도 이미지에 넣지 않고 실행할 때 읽기 전용으로 연결한다(C92 Q19).
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/
# MCP 서버를 띄우는 npx(Node.js)와 uvx(Q19). mcp.json의 서버는 켤 때 내려받는다.
COPY --from=node:22-slim /usr/local/bin/node /usr/local/bin/node
COPY --from=node:22-slim /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev
COPY agents ./agents
COPY skills ./skills
COPY knowledge ./knowledge
COPY hooks ./hooks
# 컨테이너 안에서는 모든 주소로 열고, 밖에서는 -p 127.0.0.1:8000:8000으로 이 컴퓨터에만 연다.
ENV SERVER_HOST=0.0.0.0 SERVER_PORT=8000
EXPOSE 8000
CMD ["uv", "run", "--no-sync", "agent-dock-server"]
