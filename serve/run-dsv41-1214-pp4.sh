#!/bin/bash
# DeepSeek-V4.1-Flash-1214 (2026-12-14 weights refresh; same config/tokenizer/layout as 1017, new Engram tables) as a
# hybrid of four small sources, assembled by tools/make-hybrid-pack.py into a snapshot of symlinks:
#   routed experts   nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw (calibrated; K=3, layers 18-22 K=2: the 1017 pack's
#                    allocation, so the DSpark drafter fits on the last rank: 10,11,11,8, K=5)
#   everything else  DeepSeek's own bytes, 17 GiB in models--local--DSv41-1214-nonrouted-official (tools/extract-nonrouted.py)
#   Engram tables    shards 47/48 of deepseek-ai/DeepSeek-V4.1-Flash-1214
#   abliteration     attn.wo_b / ffn.shared_experts.w2 of OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored, laid over
#                    the official ones (tools/fetch-dense.py; its routed experts are the official bytes)
#   python3 -I tools/make-hybrid-pack.py <nonrouted dir> <official 1214 snapshot> <out> [dense.safetensors] --experts <nixlab snapshot>
# DSV41_1214_VARIANT=official serves the same experts with DeepSeek's own dense weights (no abliteration).
# DSV41_1214_EXPERTS=pixelml was PixelML's uncalibrated K=3 pack (+16.7% wikitext ppl, MMLU 78%; FINDINGS §13): its
# snapshots and the pack were deleted on 2026-12-14; the option needs the pack and a rebuilt snapshot to work again.
set -u
VARIANT=${DSV41_1214_VARIANT:-abliterated}
EXPERTS=${DSV41_1214_EXPERTS:-nixlab}
export DSV41_HF_REPO=${DSV41_HF_REPO:-local/DSv41-1214-EXL3-hybrid}
if [ "$EXPERTS" = pixelml ]; then SNAP=$VARIANT; else SNAP=$EXPERTS-$VARIANT; fi
export DSV41_SNAPSHOT=${DSV41_SNAPSHOT:-$SNAP}
SNAPDIR=/hf/hub/models--local--DSv41-1214-EXL3-hybrid/snapshots/$DSV41_SNAPSHOT
export DSV41_INDEX_FILTER=${DSV41_INDEX_FILTER:-$SNAPDIR}
# Engram tables and the drafter's token embedding are read through the snapshot's own index and links
export DSV41_ENGRAM_MODEL_DIR=${DSV41_ENGRAM_MODEL_DIR:-$SNAPDIR}
export DSV41_NAME=${DSV41_NAME:-dsv41-1214-pp}
export DSV41_PORT=${DSV41_PORT:-8009}
export DSV41_SERVED=${DSV41_SERVED:-DSv41Flash1214}
export DSV41_EXL3_DENSE=0      # no EXL3 dense linears: keep vLLM's aux streams and the shared-experts stream
# exllamav3 1.7.4 kernels (exl3/build-exllamav3-ref.sh v1.7.4 174): the cooperative MoE kernel is 13-22% faster per
# layer than 1.6.3's, same outputs (wikitext ppl +0.08%, CI includes 0). DSV41_EXL3_SITE=site goes back to 1.6.3.
export DSV41_EXL3_SITE=${DSV41_EXL3_SITE:-site-174}
export DSV41_SEQS=${DSV41_SEQS:-8}
if [ "$EXPERTS" = pixelml ]; then
  export DSV41_SPEC_METHOD=${DSV41_SPEC_METHOD:-ngram}
  export DSV41_PARTITION=${DSV41_PARTITION:-10,10,10,10}
else
  export DSV41_SPEC_METHOD=${DSV41_SPEC_METHOD:-dspark}
fi
# 8 concurrent requests with decodes spread over the 4 micro-batches: at most 2 requests per step, so the
# 4-request capture sizes cover it (the launcher's default for 8 would reserve a much larger graph pool).
if [ "$DSV41_SPEC_METHOD" = dspark ]; then
  export DSV41_PARTITION=${DSV41_PARTITION:-10,11,11,8}
  export DSV41_SPEC=${DSV41_SPEC:-5}
  [ "$DSV41_SPEC" = 5 ] && export DSV41_CG_SIZES=${DSV41_CG_SIZES:-[1,2,3,4,5,6,8,10,12,18,24]}
else
  export DSV41_PARTITION=${DSV41_PARTITION:-10,10,10,10}
  [ "${DSV41_SPEC:-3}" = 3 ] && export DSV41_CG_SIZES=${DSV41_CG_SIZES:-[1,2,3,4,6,8,12,16]}
fi
# the launchers sit side by side; find the next one next to this file instead of by an absolute path
exec "$(dirname "$(readlink -f "$0")")/run-dsv41-exl3-pp4.sh" "$@"
