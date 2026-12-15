#!/bin/sh
# Docker 이미지를 빌드하고 서버를 띄운다(C92 Q20). 사용: scripts/docker-run.sh [밖 포트, 기본 8000]
# .env를 넘기되 컨테이너 안에서 맞지 않는 값은 -e로 덮는다(-e가 --env-file보다 우선한다).
#   SERVER_HOST=0.0.0.0: 컨테이너 밖에서 붙게 한다. SERVER_PORT=8000: 컨테이너 안 포트는 고정, 밖 포트는 인자로 고른다.
# mcp.json, safety.json, hooks.json은 있으면 읽기 전용으로 연결한다(Q19). .env가 가리키는데 없으면 서버가 알리고 멈춘다.
# npm과 uv 캐시는 이름 있는 볼륨에 둬서 MCP 패키지를 켤 때마다 내려받지 않는다.
set -e
cd "$(dirname "$0")/.."
docker build -t ai-agent-dock .
set -- "${1:-8000}"
mounts=""
for f in mcp.json safety.json hooks.json; do
  [ -f "$f" ] && mounts="$mounts -v $PWD/$f:/app/$f:ro"
done
# shellcheck disable=SC2086
exec docker run --rm -p "127.0.0.1:$1:8000" --env-file .env \
  -e SERVER_HOST=0.0.0.0 -e SERVER_PORT=8000 \
  -v "$PWD/data:/app/data" $mounts \
  -v ai-agent-dock-npm:/root/.npm -v ai-agent-dock-uv:/root/.cache/uv \
  ai-agent-dock
