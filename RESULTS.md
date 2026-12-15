# Results

All numbers from the production launcher defaults (`serve/run-dsv41-pp4.sh`: PP=4, partition
`8,12,8,12`, routed experts of layers 16-19 and 35-39 on the CPU via the native kernel, Engram
tables served from the NVMe checkpoint shards, `FULL_AND_PIECEWISE` CUDA graphs,
`--gpu-memory-utilization 0.97`, `--max-model-len 131072`, `--max-num-seqs 4`,
`--max-num-batched-tokens 2048`), measured 2026-09-11 on 4x CMP 170HX (GA100, sm_80, 64 GB
each after the VRAM unlock, PCIe Gen2 x4, no P2P), a 16-core Threadripper PRO 5955WX (Zen3,
AVX2 only) with 123 GB RAM, and a Samsung 990 PRO NVMe holding the checkpoint.

## Correctness

| check | tool | result |
|---|---|---|
| "The capital of France is" (raw completion) | curl | ` Paris.` |
| 17 * 23, capital of Australia (chat, reasoning parser) | `tools/smoke.py` | `391`, `Canberra` |
| ~2k-token raw prompt, "last item number" | `tools/plen.py 1450` | correct (`240`) |
| planted code at 55 % depth, 5,567 tokens | `tools/needle.py 6000` | recalled |
| planted code at 55 % depth, 29,067 tokens | `tools/needle.py 30000` | recalled |

Per-stage oracle on layer 0 (vLLM stage dumps vs a torch re-implementation of DeepSeek's
reference `model.py`, `ktests/ref_stages.py`), cosine similarity after the wo_a fix:

| stage | cosine |
|---|---|
| q / kv projections + RMSNorm | 1.0000 |
| fused Q RoPE + KV RoPE/UE8M0 cache insert | 1.0000 |
| gathered fp8 K rows (dequantized) | 0.9998 |
| Triton sparse prefill kernel (given vLLM's own q and K) | 1.0000 |
| output projection (inverse RoPE + wo_a einsum + wo_b) | 1.0000 (was 0.92 with ~2^-11 magnitude) |
| layer-1 attention end to end | 0.9999 |
| layer-0/1 MoE (router + Marlin MXFP4 experts + shared expert) | 0.99999 |

## Speed

| workload | result |
|---|---|
| single-stream decode, steady state (engine 10 s windows, 600-800-token generations) | 16.6-16.9 tok/s |
| 600-token completion, wall time including prefill | 36.4 s (16.5 tok/s) |
| 4 concurrent streams, 300 tokens each (`tools/bench.py 4`) | 24.3 tok/s aggregate (25-26 steady), 6.1 tok/s per stream |
| prefill, 5.5k-token prompt | ~99 tok/s |
| prefill, 29k-token prompt | ~106 tok/s (275 s to first token) |

History of the single-stream number, same checkpoint and outputs throughout:

| configuration | decode |
|---|---|
| 12 CPU layers on kt-kernel, `PIECEWISE` graphs | 8.1 tok/s |
| same, `FULL_AND_PIECEWISE` graphs | 8.1 tok/s (graphs were not the bottleneck) |
| 12 CPU layers on the native kernel | 10.9 tok/s |
| 9 CPU layers (staged Marlin repack, 8 GPU expert layers per rank) | 16.7 tok/s |

Where a ~60 ms decode step goes (in-worker torch profiler + per-rank timing, `FINDINGS.md`):
~22 ms in the 9 CPU-expert layers (2.4 ms each; the kernel streams FP4 at ~44 GB/s against a
measured ~52 GB/s DRAM ceiling on this host), ~27 ms of GPU device time across the four
ranks (~0.6 ms per layer: Marlin dense/MoE GEMMs, the Triton sparse decode, tilelang mHC),
and the rest in the three PCIe hops, host-callback bubbles and scheduling. kt-kernel's AVX2
MXFP4 path, used before, cost 5.7 ms per layer-step at any thread count. Prefill runs the CPU
experts on every prompt token of the 9 layers (1.8 s per 2048-token chunk), which is what
holds it near 100 tok/s.

## Speculative decoding (n-gram prompt lookup)

`DSV41_SPEC=K` turns on vLLM's n-gram drafter (`prompt_lookup_min` 5, `max` 8 by default; no draft
model, rejection sampling). Same launcher, same checkpoint; all numbers single-stream, greedy,
400 generated tokens, wall time including prefill (`tools/specbench.py`, thinking on) or streaming
with thinking off (`tools/itl.py`).

| workload | no speculation | K=3 | K=2 |
|---|---|---|---|
| code edit, 525-token prompt (thinking on): drafts accepted | – | 97% (2.91 tokens/step) | 97% (1.94 tokens/step) |
| code edit: wall incl. prefill | 31.6-32.2 s (12.4-12.7 tok/s) | 26.2 s (15.3 tok/s) | 27.9 s (14.3 tok/s) |
| code edit (thinking off), 529-token prompt, streaming | – | 23.3 s (129 steps for 400 tokens) | 27.9 s (14.3 tok/s)ITL |
| free prose (thinking on): drafts accepted | – | 80% of 15 drafted (5 draft steps in 400 tokens) | 92% of 12 drafted (6 draft steps) |
| free prose: wall incl. prefill | 23.8-24.5 s (16.3-16.8 tok/s) | 28.3 s (14.1 tok/s) | 27.9 s (14.3 tok/s) |
| free prose (thinking off), streaming, two runs | 21.8 / 25.2 s | 26.1 / 27.9 s | 27.9 s (14.3 tok/s)ITL |
| draft-less decode step (streaming windows) | 58-60 ms | 61-70 ms | 70-72 ms |
| top-5 logprobs vs eager, 3 probes × 3 positions | 0.000 | 0.000 | 0.000 |
| greedy code-edit output vs no-spec | – | identical | identical |

Where the time goes: a 1-token step costs ~65 ms with speculation on versus ~58 ms off, because
vLLM disables async scheduling for CPU n-gram drafting (FINDINGS.md §7); a 1+K-token verify step
costs ~2.5x a 1-token step because the CPU-expert layers stream every expert any row routes to.
Speculation therefore wins where drafts are accepted most of the time (code, edits, quoting) and
loses ~10% on free prose.

### DSpark (the checkpoint's own drafter, `DSV41_SPEC_METHOD=dspark`)

Streaming, thinking off, 300 generated tokens, wall time including prefill. DSpark runs with
layers 33-39 on the CPU (two more than the other rows) and confidence truncation at 0.7.

| workload | no speculation | n-gram K=3 | DSpark |
|---|---|---|---|
| free prose | ~18 s | ~20 s | 22.2 s (1.44 tokens/step, 106 ms/step) |
| code edit, 529-token prompt (copy-heavy) | ~31 s | ~23 s | 20.6 s (5.56 tokens/step) |
| fresh code (LRU cache + tests, nothing to copy) | ~19 s | ~19 s | 15.3 s (5.1 tokens/step, 85% of drafts accepted) |
| logprobs vs eager | 0.000 | 0.000 | text same; 0.5-0.9 nats at later positions (multi-row verify numerics) |
| greedy code-edit output vs no-spec | – | identical | identical |

Without truncation (`DSV41_DSPARK_CONF=0`) every step verifies 6 rows at ~265 ms: prose falls to
8.3 tok/s. The cost is the CPU-expert layers (~20 ms each per 6-row step, FINDINGS.md §8).

### REAP-272E, every expert on the GPUs (`serve/run-dsv41reap-pp4.sh`, :8005)

Same prompts as above, streaming with thinking off unless noted. The default is DSpark on a
10,10,11,9 partition (the draft sits on the 9-layer rank); n-gram uses 10,10,10,10. No CPU experts
either way. Numbers from a fresh boot after one warm-up request per prompt shape.

| workload | base model, n-gram (9 CPU layers) | REAP, n-gram K=3 | REAP, DSpark (default) |
|---|---|---|---|
| free prose, 400 tokens streaming | 26-28 s (14 tok/s) | 12.7-14.2 s (28-31 tok/s) | 10.3-12.0 s (33-39 tok/s) |
| code edit, 529-token prompt, 400 tokens streaming | 23.5 s | 6.0 s | 4.3 s (72 steps, ~110 tok/s decode) |
| fresh code (LRU cache + tests), 300 tokens streaming | 15.3 s (DSpark) | ~11 s | 3.4 s (63 steps, 4.7 tokens/step) |
| specbench prose / code-edit (thinking on, incl. prefill) | 13.6 / 14.8 tok/s | 28.3 / 43.3 tok/s | 29-34 / 51-94 tok/s |
| prefill, 525-token prompt | ~60 tok/s | ~500 tok/s | ~500 tok/s |
| prefill, 6k / 14k-token prompts (chunks pipelined, FINDINGS §9) | ~100 tok/s | – | 2.4k / 3.1k tok/s |
| prefill, 29k-token prompt (needle, recall OK; before the pipelining fix) | ~106 tok/s | 316 tok/s | 316 tok/s |
| KV pool at 131k max-model-len | 904k tokens | 4.7M tokens | 1.4M tokens |
| greedy code-edit output vs the base model | – | identical | identical |

Pruning cost per the model card: +4.1% text perplexity. On the three logprob probes the pruned
model produces the same texts with flatter distributions (up to 2.5-4.3 nats on the top token).
The 10,10,10,10 layout was checked against 8,12,8,12 (identical code-edit output, prose diverging
at char 429, i.e. the stack's usual kernel numerics) and with the 30k needle test.

### DeepSeek-V4.1-Flash-1017, abliterated (`serve/run-dsv41-1017-pp4.sh`, :8007)

`mrfakename/DeepSeek-V4.1-Flash-1017-abliterated`: DeepSeek's 2026-10-17 weights refresh (same config,
tokenizer and shard layout as 0909; all 48 shards differ) with a rank-2 refusal subspace projected out
of `attn.wo_b` and `ffn.shared_experts.w2`; shards 1-2 and 43-48 (embeddings, DSpark layers, Engram
tables) are the official 1017 bytes (Hub SHA-256 per shard). Served at utilization 0.93 (FINDINGS §4,
§10): 12 cold layers' experts on the CPU (7, 15-19, 27, 35-39) so that each rank keeps 7 GPU expert
layers, prefill chunk 1088 tokens, context 262,144. Same prompts as above, streaming with thinking
off unless noted, n-gram K=3.

| workload | 0909 base, 9 CPU layers, util 0.97 | 1017, 12 CPU layers, util 0.93 |
|---|---|---|
| free prose, 400 tokens streaming | 26-28 s (14 tok/s) | 30.6 s (13.1 tok/s) |
| code edit, 529-token prompt, 400 tokens streaming | 23.5 s | 27.2 s (123 steps, 97% drafts accepted) |
| specbench prose / code-edit (thinking on, incl. prefill) | 13.6 / 14.8 tok/s | 12.7 / 13.2 tok/s |
| KV pool | 904k tokens at 131k max-model-len | 4.26M tokens at 262k (16x a 256k request) |
| GPU used per rank while serving | 58.8 / 58.6 / 57.6 / 53.5 GiB weights, up to ~61 GiB | 56.3 / 57.7 / 57.1 / 60.1 GiB |
| after profiling, before KV | – | 54.3 / 53.8 / 53.2 / 56.8 GiB |
| host RAM | 81 GB serving, 87 GB peak | 99 GB serving, 107 GB peak |

The ~15% decode cost is the three extra CPU layers (~2.4 ms each per 1-row step, more per verify
row); the 10-layer attempt (7,16-19,35-39) measured 53.9 / 60.3 / 59.4 / 56.2 GiB after profiling and
vLLM found no KV room on ranks 1-2 at 0.93.

Quality so far (same harness and inputs as the 0909 base, `tools/quality.py`): wikitext-2 perplexity
2.753 vs 2.715 for the 0909 base (+1.4%, 67,131 tokens, 36 windows; the weights refresh and the
abliteration edit are not separable here). Code perplexity, MMLU-1000 and HumanEval+/MBPP+ were
interrupted when the GPUs were needed elsewhere and are pending (`tools/eval-1017.sh`,
`tools/eval-1017-code.sh` resume them against a running server).

### DeepSeek-V4.1-Flash-1017 EXL3 2.9 bpw, every expert on the GPUs (`serve/run-dsv41-exl3-pp4.sh`, :8008)

`LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw` through exllamav3 1.6.3 kernels built for sm_80
(FINDINGS §11): routed experts K=3 (layers 18-22 K=2) in exllamav3's cooperative MoE kernel for 1-8
tokens and its fused kernel with tiered row tiles for prefill; attention / shared-expert / compressor /
indexer linears reconstructed at load into Marlin W8A16 (`wo_a` into one bf16 batched matmul); the 6-bit
EXL3 head; Engram tables from the MXFP4 1017 snapshot. Partition 10,10,10,10, no CPU experts, utilization
0.91, 262,144-token window, no speculation, `FULL_DECODE_ONLY` graphs. Same prompts as above, streaming
with thinking off unless noted, warm server (the first requests after a boot compile shapes), SM clocks
left to the boost governor (1140-1470 MHz here; FINDINGS §11).

| workload | MXFP4 1017, 12 CPU layers | EXL3, first build | EXL3, final | REAP-272E, n-gram (reference) |
|---|---|---|---|---|
| free prose, 400 tokens streaming | 30.6 s (13.1 tok/s) | 24.0 s (16.7 tok/s) | 13.8 s (29 tok/s) | 12.7-14.2 s (28-31 tok/s) |
| code edit, 529-token prompt, 400 tokens streaming | 27.2 s | 12.0 s (n-gram on) | 14.4 s | 6.0 s |
| specbench prose / code-edit (thinking on, incl. prefill) | 12.7 / 13.2 tok/s | 12.5 / 25.6 tok/s | 27.7-29.8 / 27.8 tok/s | 28.3 / 43.3 tok/s |
| 4 concurrent prose streams, 200 tokens each | – | 22.6 tok/s aggregate | 66-71 tok/s aggregate | – |
| prefill 1.5k / 6k / 33k-token prompts | ~180-200 tok/s | 0.5k / 1.1k / – tok/s | 0.85k / 2.0k / 2.6k tok/s | 2.4k / 3.1k (6k / 14k) |
| KV pool | 4.26M tokens at 262k | 4.39M tokens | 3.75M tokens (14x a 262k request) | 4.7M at 131k |
| GPU used per rank while serving | 56.3 / 57.7 / 57.1 / 60.1 GiB (util 0.93) | 58.2 / 53.5 / 52.3 / 58.4 GiB | 58.8 / 54.3 / 52.9 / 59.2 GiB (util 0.91) | up to 59 GiB (util 0.93) |
| host RAM | 99 GB | ~16 GB | ~16 GB | ~16 GB |
| load to first request | ~7 min (CPU expert repack) | ~2.5 min | ~3 min | ~3 min |
| greedy code-edit output | – | identical to MXFP4 1017 | identical to the first EXL3 build | identical to base |

With n-gram speculation (the default since FINDINGS §11's speculation fixes; `DSV41_SPEC=0` for the
column above):

| workload | EXL3, no speculation | EXL3, n-gram K=3 (default) |
|---|---|---|
| code edit, 400 tokens streaming | 14.4 s | 7.3-7.9 s |
| specbench code edit (thinking on) | 27.8 tok/s | 57.8 tok/s |
| 4 concurrent code edits | – | 136-156 tok/s aggregate |
| 4 concurrent prose streams | 66-71 tok/s aggregate | 72-82 tok/s aggregate |
| free prose, one stream | ~29 tok/s | ~26 tok/s |
| KV pool | 3.75M tokens | 3.08M tokens (piecewise graphs) |

Per-layer kernel times behind it (isolated layer 23 on one card, CUDA-graph replay, `exl3/ubench/`):

| tokens | fused MoE kernel | cooperative MoE kernel | dense, EXL3 kernels | dense, Marlin W8A16 |
|---|---|---|---|---|
| 1 | 395 µs | 286-292 µs | 184 µs | 126 µs |
| 4 | 1265 µs | 858-923 µs | 281 µs | 126 µs |
| 8 | 2422 µs | 1747 µs | – | – |

Quality, same harness and inputs as the other rows of this file (`tools/quality.py`, paired per window):

| metric | 0909 base | MXFP4 1017 | EXL3 1017 | REAP-272E (0909) |
|---|---|---|---|---|
| wikitext-2 perplexity (67,131 tokens, 36 windows) | 2.7147 | 2.7530 (+1.4% vs base) | 2.8503 first build; 2.8512 final (+3.6% vs MXFP4 1017, per-window nll +0.035 ± 0.006; final vs first build −0.10%, CI includes 0) | 3.4821 (+28.3%) |
| Python stdlib code perplexity (30,589 tokens, 16 windows) | 1.3633 | not measured | 1.3775 (+1.0% vs base, +0.010 ± 0.006) | 1.3642 |
| MMLU-1000 (same questions, cloze) | 84.4% | not measured (interrupted) | 83.6% first build (McNemar p = 0.37); 83.3% final (p = 0.21); 83.2% final with n-gram speculation (p = 0.16; 980/1000 same answers as without) | 76.7% (p < 1e-4) |
| HumanEval+ / MBPP+ pass@1 | 93.9% / 84.9% | – | 92.7% / 84.4% (152/164, 319/378; final build with speculation; paired vs base p = 0.62 / 0.80) | 93.9% / 83.3% |
| GSM8K, first 200 (glm53-run harness: greedy, reasoning on, `####` answer) | – | – | 197/200 = 98.5% (0 truncated; 304 completion tokens per item; GLM53UM: 196/200 at 148) | – |

The pack's card reports +0.4% prose / +1.8% code perplexity on its own held-out sets; on wikitext the
3-bit trellis costs +3.5% here, an order of magnitude less than REAP's expert pruning (+28%), and the
MMLU difference to the unquantized 0909 base is not significant over 1000 paired questions (REAP's −7.7
points was, at p < 1e-4).

### 1017 hybrid: EXL3 routed experts + the abliterated checkpoint's FP8 dense weights, DSpark, 8 sequences (`serve/run-dsv41-hybrid-pp4.sh`, :8008, default)

Same box, prompts and harnesses as the EXL3 tables above; FINDINGS §12. Partition 10,11,11,8 (DSpark on the
last rank), utilization 0.91, 262,144-token window, prefix caching on, max-num-seqs 8.

| workload (warm) | EXL3 pack, n-gram K=3 | hybrid, n-gram K=3 | hybrid, DSpark K=5 (default) |
|---|---|---|---|
| free prose, 400 tokens streaming | 15.1-17.8 s | 14.8-15.0 s | 12.7-13.0 s |
| specbench prose / code edit (thinking on) | 25.9-26.4 / 57.8 tok/s | 26.2-27.2 / 58.0-65.5 tok/s | 31.7-32.0 / 68.5-69.4 tok/s |
| code edit, 529-token prompt, 400 tokens streaming | 7.3-7.9 s | 6.5-7.4 s | 5.7-5.8 s |
| 4 prose streams, 200 tokens each | 72-82 tok/s aggregate | 82-85 tok/s | 84-91 tok/s |
| 8 prose streams, 200 tokens each | – | – | 87 tok/s at 4 sequences, 144-145 tok/s at 8 |
| prefill 1.1k / 4.3k / 24k-token prompts | – | 0.79k / 1.78k / 2.57k tok/s | 0.73k / 1.69k / 2.33k tok/s |
| 6k-token follow-up on a cached prefix (TTFT) | 0.45 s | – | 0.44 s (cold 5.9 s) |
| KV pool | 3.08M tokens | 2.04M tokens | 1.23M tokens (4.7x a 262k request) |
| GPU used per rank while serving | 58.8 / 54.3 / 52.9 / 59.2 GiB | 57.2 / 53.1 / 51.8 / 58.8 GiB | 56.9 / 58.1 / 58.4 / 57.3 GiB |

Quality (paired with the earlier rows of this file):

| metric | 0909 base | MXFP4 1017 | EXL3 pack (final) | hybrid + DSpark |
|---|---|---|---|---|
| wikitext-2 perplexity | 2.7147 | 2.7530 | 2.8512 | 2.8200 (−1.09% vs the pack, per-window nll −0.0110 ± 0.0046; +2.4% vs MXFP4 1017) |
| MMLU-1000 | 84.4% | – | 83.2% | 84.0% (vs base p = 0.70; vs the pack p = 0.23) |
| GSM8K-200 | – | – | 197/200 (778 s) | 196/200 (568 s; one item differs, #119 truncated in both) |
| Python stdlib code perplexity | 1.3633 | – | 1.3775 | 1.3753 (+0.9% vs base, per-window nll +0.0084 ± 0.0056) |
| HumanEval+ pass@1 | 154/164 = 93.9% | – | 152/164 = 92.7% | 153/164 = 93.3% (vs base p = 1.00; vs the pack p = 1.00) |
| MBPP+ pass@1 | 321/378 = 84.9% | – | 319/378 = 84.4% | 321/378 = 84.9% (vs base p = 1.00; vs the pack p = 0.73) |
| needle, 28k tokens | – | – | recalled | recalled (also under a mixed 8-request load) |
| GPQA-Diamond (198, glm53-run prompt: greedy, 65,536-token budget, 6 concurrent) | – | – | – | 172/198 = 86.9% (12 hit the budget, all scored wrong; 8.5k tokens per item; GLM53UM 157/198 = 79.3%, paired p = 0.008) |

The hybrid is also abliterated, which the pure pack was not (its dense weights came from the original 1017).

The same benchmarks also show the DSpark speedup on reasoning-heavy batches of 6-8 requests: HumanEval+ generation
10 min (pure pack with n-gram: 22), MBPP+ 19 min (38), GSM8K-200 568 s (778).

The same benchmarks also show the DSpark speedup on reasoning-heavy batches of 6-8 requests: HumanEval+ generation
10 min (pure pack with n-gram: 22), MBPP+ 19 min (38), GSM8K-200 568 s (778).

### DeepSeek-V4.1-Flash-1214 hybrid (`serve/run-dsv41-1214-pp4.sh`, :8009)

PixelML's uncalibrated EXL3 K=3 routed experts + the official dense weights with OpenUncensored's abliteration
laid over them; n-gram K=3, 10,10,10,10, 8 sequences, 2.0M-token KV pool. FINDINGS §13.

| metric | 1017 hybrid (:8008) | 1214 unquantized | 1214 hybrid |
|---|---|---|---|
| wikitext-2 perplexity | 2.8200 | 2.8573 | 3.3336 (+16.7% vs unquantized 1214) |
| Python stdlib code perplexity | 1.3753 | – | 1.4812 |
| MMLU-1000 | 84.0% | 84.0% (first 300) | 78.5% (77.8% without the abliteration; 78.0% on those 300) |
| prose / code edit (specbench, thinking on) | 31.7-32.0 / 68.5-69.4 tok/s (DSpark) | ~13 tok/s | 26.2 / 65.7 tok/s (n-gram) |
| 4 prose streams | 84-91 tok/s | – | 92.8 tok/s |
| tools, vision, 29k needle | pass | – | 3 parallel tool calls, mmtest 5/5, recalled |
| **with nixlab's calibrated experts + DSpark + 1.7.4 kernels (the default)** | – | – | wikitext 2.9359 (+2.75% vs unquantized), MMLU-1000 83.9%; prose 35-36 / code edit 74-76 tok/s, 4 streams ~99, 8 streams 157, 24k prefill 2.56k tok/s, KV 1.24M tokens |
| PixelML experts with exllamav3 1.7.4 kernels (`DSV41_1214_EXPERTS=pixelml`) | – | – | prose 30.1 / code edit 71.0 tok/s, 4 streams 99, 8 streams 167, 24k prefill 2.82k tok/s; wikitext 3.3364 |

## Memory

| rank | layers | GPU weights + non-torch | KV pool |
|---|---|---|---|
| 0 | 0-7 (+ embed, Engram layer 1) | 58.8 GiB | shared pool: 933,214 tokens, 7.1x a 131k request |
| 1 | 8-19 (experts of 16-19 on CPU, Engram layer 14) | 58.6 GiB | |
| 2 | 20-27 (candidate source 20) | 57.6 GiB | |
| 3 | 28-39 (experts of 35-39 on CPU, shadow of kv source 20, lm_head) | 53.5 GiB | |

Host RAM: ~7.2 GB per CPU-expert layer (packed FP4 + E8M0 scales, the checkpoint's own
bytes) x 9 = ~65 GB, plus ~2 GB per worker; peak 87 GB during load (the staged repack
passes each expert tensor through pageable host memory), ~81 GB while serving. The two 94.6 GiB Engram
tables are never loaded: rows are `pread` from shards 47/48 through the page cache
(exact rows, ~4 M rows/s warm in the CPU test).

## Not done / known limits

- Speculation is n-gram prompt lookup (on by default, `DSV41_SPEC=0` to turn off). DSpark, the
  model's own drafter, stays off: this image has no `broadcast_drafts` for PP, the draft stack would
  need ~6.5 GiB on rank 3, and its verify steps would pay the same CPU-expert cost per row.
- Async scheduling is off whenever speculation is on (vLLM disables it for CPU n-gram), which is
  the ~7 ms/step cost on draft-less steps (FINDINGS.md §7).
- Context validated to 29k tokens; the launcher allows 131k and the model 1M. Prefill time
  (~65 tok/s) is the practical limit, not memory.
- The chat template has no thinking toggle; reasoning always comes back in
  `message.reasoning`, so budget `max_tokens` for it.
- 16 threads for the CPU experts (one per physical core); 32 (SMT) and active OpenMP waiting
  were both slower. The kernel is within ~15 % of the host's DRAM read bandwidth, so the
  remaining lever for decode is fewer CPU layers, not a faster kernel.
