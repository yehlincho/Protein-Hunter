#!/bin/bash
# ==============================================================================
# ProteinHunter Docker Operations
# ==============================================================================
# Usage: ./docker/docker-ops.sh [command] [options]
#
# Commands:
#   build [--clean]     Build the proteinhunter image
#   run [SERVICE] [CMD] Run a service (default: proteinhunter)
#   attach              Attach a shell to a running container
#   stop                Stop a running container
#   pull                Pull image from registry (if REGISTRY is set)
#
# Services:
#   proteinhunter           Boltz + Chai examples (run_protein_hunter.py)
#   pdl1_e2e                PD-L1 all modalities + cross-validation
#   proteinhunter_validated Legacy full-stack with AF3 validation
#
# Examples:
#   ./docker/docker-ops.sh build
#   ./docker/docker-ops.sh run
#   ./docker/docker-ops.sh run pdl1_e2e
#   ./docker/docker-ops.sh run proteinhunter python boltz_ph/run_example.py
#   ./docker/docker-ops.sh attach
#   ./docker/docker-ops.sh stop
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

IMAGE="proteinhunter:latest"
CONTAINER_NAME="proteinhunter"
COMPOSE_FILE="$SCRIPT_DIR/docker-compose.yml"

# ==============================================================================
# GPU detection
# ==============================================================================

detect_gpu() {
    GPU_ARGS=()
    if ! command -v nvidia-smi &>/dev/null && [[ ! -e /dev/nvidia0 ]]; then
        echo "GPU detection: no NVIDIA GPU found, running CPU-only"
        return
    fi
    local ver
    ver=$(docker version --format '{{.Server.Version}}' 2>/dev/null || echo "0.0.0")
    if [[ "19.03.0" == "$(echo -e "$ver\n19.03.0" | sort -V | head -1)" ]]; then
        GPU_ARGS=(--gpus all)
        echo "GPU detection: --gpus all (Docker $ver)"
    else
        GPU_ARGS=(--runtime=nvidia)
        echo "GPU detection: --runtime=nvidia (Docker $ver)"
    fi
}

# ==============================================================================
# Commands
# ==============================================================================

cmd_build() {
    local clean=""
    [[ "${1:-}" == "--clean" ]] && clean="--no-cache"

    echo "=== Build ==="
    echo "Image:   $IMAGE"
    echo "Context: $PROJECT_DIR"
    [[ -n "$clean" ]] && echo "Cache:   disabled"
    echo ""

    DOCKER_BUILDKIT=1 docker build \
        $clean \
        --network host \
        -t "$IMAGE" \
        -f "$SCRIPT_DIR/Dockerfile" \
        "$PROJECT_DIR"

    echo ""
    echo "Done: $IMAGE"
}

cmd_run() {
    # First arg may be a service name or a direct command
    local service="proteinhunter"
    local -a cmd=()

    if [[ $# -gt 0 ]]; then
        case "$1" in
            proteinhunter|pdl1_e2e|proteinhunter_validated|af3)
                service="$1"; shift ;;
        esac
    fi
    cmd=("$@")

    # Resolve default command from service name
    if [[ ${#cmd[@]} -eq 0 ]]; then
        case "$service" in
            proteinhunter)           cmd=(python scripts/run_protein_hunter.py) ;;
            pdl1_e2e)                cmd=(python scripts/run_pdl1_e2e.py) ;;
            proteinhunter_validated) cmd=(python scripts/run_protein_hunter_with_validation.py) ;;
            af3)                     cmd=(python af3_ph/run_example.py) ;;
        esac
    fi

    # AF3 service: run inside the af3 conda env with correct CUDA paths
    if [[ "$service" == "af3" ]]; then
        local af3_env="/app/.conda/envs/af3"
        cmd=(
            conda run --prefix "$af3_env"
            env "PATH=${af3_env}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
                "XLA_FLAGS=--xla_gpu_cuda_data_dir=${af3_env}"
            "${cmd[@]}"
        )
    fi

    echo "=== Run ==="
    echo "Service:   $service"
    echo "Command:   ${cmd[*]}"
    echo ""

    # Unique name per invocation so parallel runs don't kill each other
    local cname="${CONTAINER_NAME}_${service}_$(date +%s)"

    detect_gpu

    # Volumes — shared across all services
    local -a volumes=(
        -v "$PROJECT_DIR:/app"
        -v "$PROJECT_DIR/LigandMPNN/model_params:/app/LigandMPNN/model_params:ro"
        -v "$HOME/.boltz:/root/.boltz:ro"
        -v "$PROJECT_DIR/results_boltz:/app/results_boltz"
        -v "$PROJECT_DIR/results_chai:/app/results_chai"
        -v "$PROJECT_DIR/results_af3:/app/results_af3"
    )

    # AF3 weights — only mount if available
    if [[ -d "$HOME/alphafold3" ]]; then
        volumes+=(-v "$HOME/alphafold3:/root/alphafold3")
        echo "AF3 weights: mounted from $HOME/alphafold3"
    else
        echo "AF3 weights: not found at $HOME/alphafold3 (skip for design-only runs)"
    fi

    # Environment
    local -a envs=(
        -e NVIDIA_VISIBLE_DEVICES=all
        -e NVIDIA_DRIVER_CAPABILITIES=compute,utility
        -e PYTHONPATH=/app
        -e PROTEINHUNTER_PYTHON=/usr/bin/python3
        -e AF3_PYTHON=/app/.conda/envs/af3/bin/python
    )

    echo "Starting container..."
    echo ""

    docker run \
        --rm \
        -it \
        --name "$cname" \
        --network host \
        --ipc host \
        --ulimit memlock=-1 \
        --ulimit stack=67108864 \
        "${GPU_ARGS[@]}" \
        "${volumes[@]}" \
        "${envs[@]}" \
        -w /app \
        "$IMAGE" \
        "${cmd[@]}"
}

cmd_attach() {
    local prefix="${CONTAINER_NAME}_${1:-proteinhunter}"

    echo "=== Attach ==="
    echo "Prefix: $prefix"

    local cid
    cid=$(docker ps --filter "name=${prefix}" --format '{{.ID}}' | head -1)

    if [[ -z "$cid" ]]; then
        echo "Error: no running container matching '$prefix'"
        echo ""
        echo "Running containers:"
        docker ps --format '  {{.Names}}\t{{.Image}}\t{{.Status}}'
        exit 1
    fi

    echo "Container ID: $cid"
    docker exec -it "$cid" /bin/bash
}

cmd_stop() {
    local prefix="${CONTAINER_NAME}_${1:-proteinhunter}"

    echo "=== Stop ==="
    local cids
    mapfile -t cids < <(docker ps --filter "name=${prefix}" --format '{{.ID}}')

    if [[ ${#cids[@]} -eq 0 ]]; then
        echo "No running containers matching '$prefix'"
        exit 0
    fi

    for cid in "${cids[@]}"; do
        local cname
        cname=$(docker ps --filter "id=${cid}" --format '{{.Names}}')
        docker stop "$cid"
        echo "Stopped: $cname"
    done
}

cmd_pull() {
    echo "=== Pull ==="
    echo "Image: $IMAGE"
    docker pull "$IMAGE"
    echo "Done"
}

# ==============================================================================
# Usage
# ==============================================================================

usage() {
    cat <<'EOF'
ProteinHunter Docker Operations

Usage: ./docker/docker-ops.sh [command] [options]

Commands:
  build [--clean]              Build the proteinhunter Docker image
  run [SERVICE] [CMD...]       Run a service (--rm always set)
  attach [SERVICE]             Open a shell in a running container
  stop [SERVICE]               Stop a running container
  pull                         Pull image from registry

Services (for run / attach / stop):
  proteinhunter            (default) run_protein_hunter.py
  af3                      af3_ph/run_example.py  (inside af3 conda env, CUDA paths set automatically)
  pdl1_e2e                 run_pdl1_e2e.py — all modalities + validation
  proteinhunter_validated  run_protein_hunter_with_validation.py

Examples:
  ./docker/docker-ops.sh build
  ./docker/docker-ops.sh build --clean
  ./docker/docker-ops.sh run
  ./docker/docker-ops.sh run proteinhunter python boltz_ph/run_example.py
  ./docker/docker-ops.sh run proteinhunter python chai_ph/run_example.py
  ./docker/docker-ops.sh run af3
  ./docker/docker-ops.sh run af3 python af3_ph/designer.py --output-dir results/af3/test ...
  ./docker/docker-ops.sh run pdl1_e2e
  ./docker/docker-ops.sh attach
  ./docker/docker-ops.sh attach pdl1_e2e
  ./docker/docker-ops.sh stop
EOF
}

# ==============================================================================
# Main
# ==============================================================================

if [[ $# -eq 0 ]]; then
    usage
    exit 0
fi

case "$1" in
    build)  shift; cmd_build "$@" ;;
    run)    shift; cmd_run "$@" ;;
    attach) shift; cmd_attach "$@" ;;
    stop)   shift; cmd_stop "$@" ;;
    pull)   shift; cmd_pull "$@" ;;
    *)      usage ;;
esac
