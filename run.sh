#!/usr/bin/env bash
#
# run.sh -- check CUDA, start the Qwen3-14B stack, wait until it is ready.
#
#   ./run.sh                 check GPU, start, wait for vLLM to be healthy
#   SKIP_GPU_CHECK=1 ./run.sh   skip the Docker GPU smoke test
#   WAIT_TIMEOUT=3600 ./run.sh  wait up to N seconds (default 2400)
#
# Day-to-day control (logs, down, restart) stays in ./stack.sh.
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

log() { printf '\n\033[1;34m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

command -v docker >/dev/null 2>&1 || die "docker is not installed."
docker info >/dev/null 2>&1 || die "cannot reach the Docker daemon (is it running? do you have permission?)."
docker compose version >/dev/null 2>&1 || die "Docker Compose v2 is required ('docker compose')."

if [ "${SKIP_GPU_CHECK:-0}" != "1" ]; then
  log "Checking that Docker can see a CUDA GPU..."
  docker run --rm --gpus all --entrypoint nvidia-smi \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility ubuntu:24.04 \
    --query-gpu=index,name,memory.total,driver_version --format=csv \
    || die "Docker cannot access an NVIDIA GPU. Install the NVIDIA driver and the NVIDIA Container Toolkit:
  https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html"
fi

if [ ! -f .env ]; then
  log "No .env found; creating one from .env.example"
  cp .env.example .env
fi

log "Building and starting vLLM..."
docker compose up -d --build vllm

log "Waiting for the model to load (first run downloads ~30GB)."
echo "    Follow along in another terminal: ./stack.sh logs vllm"
cid="$(docker compose ps -q vllm)"
[ -n "$cid" ] || die "the vllm container was not created."
deadline=$(( SECONDS + ${WAIT_TIMEOUT:-2400} ))
while :; do
  read -r status health restarts < <(docker inspect -f '{{.State.Status}} {{.State.Health.Status}} {{.RestartCount}}' "$cid")
  [ "$health" = "healthy" ] && break
  if [ "$restarts" -ge 3 ] || [ "$status" = "exited" ] || [ "$status" = "dead" ]; then
    docker compose logs --tail=60 vllm >&2
    die "vLLM keeps failing to start (see logs above). On CUDA out-of-memory, lower VLLM_MAX_MODEL_LEN in .env."
  fi
  if [ "$SECONDS" -ge "$deadline" ]; then
    die "vLLM was not healthy after ${WAIT_TIMEOUT:-2400}s. It is still running; check ./stack.sh logs vllm"
  fi
  sleep 10
done

log "vLLM is healthy. Starting Model Manager, Bifrost and Redis..."
docker compose up -d --build --wait

docker compose ps
log "Ready. Gateway: http://localhost:8080 (or BIFROST_PORT from .env), auth header: x-bf-vk"
