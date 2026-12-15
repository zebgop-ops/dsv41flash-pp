#!/bin/bash
# Build another exllamav3 release for sm_80 next to the one in use, without touching exl3/src/exllamav3, exl3/wheel
# or exl3/site (those belong to the running server). Output: exl3/wheel-<tag>, unpacked to exl3/site-<tag>.
# usage: build-exllamav3-ref.sh <git ref, e.g. v1.7.4> <tag, e.g. 174>
set -eu
REF=$1; TAG=$2; HERE=${DSV41_RUN:-$(dirname "$(dirname "$(readlink -f "$0")")")}/exl3; IMG=${DSV41_IMG:-vllm/vllm-openai:deepseekv41-flash-0909}
SRC="$HERE/src/exllamav3-$TAG"
[ -d "$SRC/.git" ] || git clone -q https://github.com/turboderp-org/exllamav3.git "$SRC"
git -C "$SRC" fetch -q --tags origin && git -C "$SRC" checkout -q "$REF"
echo "exllamav3 at $(git -C "$SRC" rev-parse --short HEAD) ($REF)"
mkdir -p "$HERE/wheel-$TAG" "$HERE/site-$TAG"
docker run --rm -e CUDA_VISIBLE_DEVICES= -e TORCH_CUDA_ARCH_LIST=8.0 -e MAX_JOBS=${MAX_JOBS:-12} -e CUDA_HOME=/usr/local/cuda \
  -v "$SRC:/src:ro" -v "$HERE/wheel-$TAG:/wheel" -v "$HERE/site-$TAG:/site" --entrypoint bash "$IMG" -c '
    set -e; nvcc --version | tail -1; cp -r /src /build && cd /build
    PY_SITE=$(python3 -c "import site; print(site.getsitepackages()[0])")
    export CPATH="$PY_SITE/nvidia/cu13/include${CPATH:+:$CPATH}" CPLUS_INCLUDE_PATH="$PY_SITE/nvidia/cu13/include" C_INCLUDE_PATH="$PY_SITE/nvidia/cu13/include"
    pip wheel --no-deps --no-build-isolation --no-cache-dir -w /wheel . 2>&1 | tail -5
    rm -rf /site/* && python3 -m zipfile -e /wheel/exllamav3-*.whl /site && chown -R '"$(id -u):$(id -g)"' /wheel /site && ls /site'
