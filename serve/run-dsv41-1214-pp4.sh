#!/bin/bash
# DeepSeek-V4.1-Flash-1214 (2026-12-14 weights refresh; same config/tokenizer/layout as 1017, new Engram tables) as a
# hybrid: EXL3 routed experts + every other tensor as DeepSeek stored it (the official non-routed tensors come from
# PixelML's pack, which carries them unchanged) + the official 1214 Engram shards, with the dense edits of
# OpenUncensored's abliteration (attn.wo_b / ffn.shared_experts.w2; its routed experts are the official bytes,
# checked by tools/fetch-dense.py) laid over them. Snapshots are built by tools/make-hybrid-pack.py:
#   python3 -I tools/fetch-dense.py OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored <dense.safetensors> deepseek-ai/DeepSeek-V4.1-Flash-1214
#   python3 -I tools/make-hybrid-pack.py <PixelML snapshot> <official 1214 snapshot with shards 47/48> <out> [dense.safetensors] [--experts <snapshot>]
# DSV41_1214_EXPERTS picks the routed experts:
#   nixlab  (default) nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw: calibrated, K=3 with layers 18-22 at K=2 (the 1017
#           pack's allocation), so the DSpark drafter fits on the last rank: 10,11,11,8, K=5, as run-dsv41-hybrid-pp4.sh.
#   pixelml PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw: uncalibrated K=3 everywhere (+16.7% wikitext ppl, MMLU 78%
#           vs 84% unquantized; FINDINGS §13), ~8 GiB more, no room for DSpark: n-gram on 10,10,10,10.
# DSV41_1214_VARIANT=official serves the same experts with DeepSeek's own dense weights (no abliteration).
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
exec /home/r/dsv41-run/run-dsv41-exl3-pp4.sh "$@"
