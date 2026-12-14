#!/bin/bash
# DeepSeek-V4.1-Flash-1214 (2026-12-14 weights refresh; same config/tokenizer/layout as 1017, new Engram tables) as a
# hybrid: PixelML's EXL3 routed experts (K=3 on all 40 layers, uncalibrated) + every other tensor as DeepSeek stored
# it, with the dense edits of OpenUncensored's abliteration (attn.wo_b / ffn.shared_experts.w2; its routed experts are
# the official bytes, checked by tools/fetch-dense.py) laid over them. Snapshot built by tools/make-hybrid-pack.py:
#   python3 -I tools/fetch-dense.py OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored <dense.safetensors> deepseek-ai/DeepSeek-V4.1-Flash-1214
#   python3 -I tools/make-hybrid-pack.py <PixelML snapshot> <official 1214 snapshot with shards 47/48> <out> [dense.safetensors]
# DSV41_1214_VARIANT=official serves the same experts with DeepSeek's own dense weights (no abliteration).
# Uniform K=3 is ~8 GiB more than the 1017 pack's mix (layers 18-22 at K=2), so the DSpark drafter (8.4 GiB on the
# last rank) does not fit next to it: n-gram drafting on 10,10,10,10.
set -u
VARIANT=${DSV41_1214_VARIANT:-abliterated}
export DSV41_HF_REPO=${DSV41_HF_REPO:-local/DSv41-1214-EXL3-hybrid}
export DSV41_SNAPSHOT=${DSV41_SNAPSHOT:-$VARIANT}
export DSV41_INDEX_FILTER=${DSV41_INDEX_FILTER:-/hf/hub/models--local--DSv41-1214-EXL3-hybrid/snapshots/$DSV41_SNAPSHOT}
export DSV41_ENGRAM_MODEL_DIR=${DSV41_ENGRAM_MODEL_DIR:-/hf/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/8108c1f477ea07125394e8be834696f6f9b13cfe}
export DSV41_NAME=${DSV41_NAME:-dsv41-1214-pp}
export DSV41_PORT=${DSV41_PORT:-8009}
export DSV41_SERVED=${DSV41_SERVED:-DSv41Flash1214}
export DSV41_EXL3_DENSE=0      # no EXL3 dense linears: keep vLLM's aux streams and the shared-experts stream
# exllamav3 1.7.4 kernels (exl3/build-exllamav3-ref.sh v1.7.4 174): the cooperative MoE kernel is 13-22% faster per
# layer than 1.6.3's, same outputs (wikitext ppl +0.08%, CI includes 0): prose 30 vs 26 tok/s, code edit 71 vs 66,
# 4 streams 99 vs 93, 24k prefill 2.8k vs 2.6k tok/s. DSV41_EXL3_SITE=site goes back to 1.6.3.
export DSV41_EXL3_SITE=${DSV41_EXL3_SITE:-site-174}
export DSV41_SPEC_METHOD=${DSV41_SPEC_METHOD:-ngram}
export DSV41_PARTITION=${DSV41_PARTITION:-10,10,10,10}
# 8 concurrent requests with decodes spread over the 4 micro-batches: at most 2 requests x 4 verify rows per step,
# so the 4-request capture sizes cover it (the launcher's default for 8 would reserve a much larger graph pool).
export DSV41_SEQS=${DSV41_SEQS:-8}
if [ "$DSV41_SPEC_METHOD" = ngram ] && [ "${DSV41_SPEC:-3}" = 3 ]; then
  export DSV41_CG_SIZES=${DSV41_CG_SIZES:-[1,2,3,4,6,8,12,16]}
fi
exec /home/r/dsv41-run/run-dsv41-exl3-pp4.sh "$@"
