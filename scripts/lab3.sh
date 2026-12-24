#!/usr/bin/env bash
# Reuse the local RevoLab image without touching its running containers.
set -euo pipefail
cd "$(dirname "$0")/.."
image=${SIMTOOLREAL_IMAGE:-revolab3:snapshot}
cache="$PWD/.lab3"
mkdir -p "$cache"/{home,kit-cache,kit-logs,python}
chmod g+rwx "$cache"/{home,kit-cache,kit-logs,python}
if [[ ${1:-} == --setup ]]; then
    exec uv pip install --python python3 --target "$cache/python" --no-deps \
        -r docker/requirements-lab3.txt
fi
if [[ $# == 0 ]]; then
    echo "Usage: scripts/lab3.sh --setup | COMMAND [ARGS ...]" >&2
    exit 2
fi
args=(--rm --init --pull=never --shm-size=8g --device nvidia.com/gpu=all
    --user "isaaclab:$(id -g)" -w /work -v "$PWD:/work"
    -v "$cache/home:/home/developer" -v "$cache/kit-cache:/isaac-sim/kit/cache"
    -v "$cache/kit-logs:/isaac-sim/kit/logs"
    -e HOME=/home/developer -e NVIDIA_DRIVER_CAPABILITIES=all
    -e ACCEPT_EULA -e PRIVACY_CONSENT=N --entrypoint /bin/bash)
if [[ " $* " == *" --wandb_activate "* ]]; then
    args+=(-e WANDB_API_KEY -e WANDB_MODE)
fi
if [[ -t 0 ]]; then args+=(-it); fi
exec docker run "${args[@]}" "$image" /work/docker/lab3-entrypoint.sh "$@"
