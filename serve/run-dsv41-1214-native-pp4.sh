#!/bin/bash
# deepseek-ai/DeepSeek-V4.1-Flash-1214 in its native formats (FP8 dense, MXFP4 experts): the unquantized reference
# for the 1214 EXL3 hybrid (run-dsv41-1214-pp4.sh). Same layout as the 1017 native server: 12 layers' experts on the
# CPU, partition 8,12,8,12, util 0.93, ~100 GB host RAM, ~13 tok/s decode, ~200 tok/s prefill. A measuring stick,
# not a server to work from; needs the full 475 GiB official checkpoint (revision 8108c1f4).
set -u
export DSV41_HF_REPO=${DSV41_HF_REPO:-deepseek-ai/DeepSeek-V4.1-Flash-1214}
export DSV41_NAME=${DSV41_NAME:-dsv41-1214n-pp}
export DSV41_PORT=${DSV41_PORT:-8010}
export DSV41_SERVED=${DSV41_SERVED:-DSv41Flash1214N}
export DSV41_UTIL=${DSV41_UTIL:-0.93}
export DSV41_PARTITION=${DSV41_PARTITION:-8,12,8,12}
export DSV41_CPU_EXPERT_LAYERS=${DSV41_CPU_EXPERT_LAYERS:-7,15-19,27,35-39}
export DSV41_MAXLEN=${DSV41_MAXLEN:-262144}
export DSV41_BATCHED=${DSV41_BATCHED:-1088}
exec "$(dirname "$(readlink -f "$0")")/run-dsv41-pp4.sh" "$@"
