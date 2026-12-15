# Findings

Root causes, in the order they cost boots (each boot is 7-8 minutes here: 475 GiB of shards,
12 layers of experts into kt-kernel, CUDA-graph capture). The boot-by-boot log is in
[PLAN.md](PLAN.md).

## 1. Garbage output with every kernel passing in isolation

**Symptom.** The server booted, every request completed, the text was garbage. Prompt
logprobs were wrong from position 1, so the per-token pipeline was broken, not context.
Every component passed on real weights when tested alone: dense MXFP8 Marlin, Marlin MXFP4
MoE (with the swiglu clamp), kt-kernel CPU experts, Engram rows, fp8 sm80 helpers, Triton
MQA logits, Triton sparse prefill/decode, the V4.1 cache quant round-trip, inverse RoPE,
the fused Q/KV RoPE insert op, hc_collapse, mHC tilelang vs torch. Engram-zero runs and
partitions without index-shadows were garbage too.

**Method.** A torch re-implementation of one block from DeepSeek's reference `model.py`,
fed with vLLM's own hooked inputs (`DSV41_DEBUG_DUMP`, `ktests/ref_layer0_v2.py`): MoE out
matched at cosine 0.99999, attention out at 0.92. Then per-stage dumps inside the Ampere
attention (`ampere_sparse.py`, `ktests/ref_stages.py`): q/kv projections 1.0000, RoPE insert
1.0000, gathered K 0.9998, sparse kernel 1.0000 given vLLM's own q/K, output projection 0.92
with mean |out| 0.00019 against 0.63 in the reference: the o_proj output was ~2^-11 too
small and block-wise distorted.

**Cause.** On SM8x the bmm-capable `wo_a` linear resolves to vLLM's MXFP8 *emulation*
kernel, which dequantizes the weight to bf16 at load but keeps the E8M0 `weight_scale`
parameter for its dtype asserts. The ROCm attention's `_get_cached_wo_a_bf16` sees a
`weight_scale` and multiplies the (already dequantized) weight by it again.

**Fix.** `DeepseekV41AmpereMLAAttention._o_proj` installs the bf16 weight as the cached einsum
operand directly (`wo_a._dsv4_wo_a_bf16`), so no scale is re-applied. Verified: o_proj cosine
1.0000, layer-1 attention 0.9999, correct chat answers.

## 2. Xid 31 MMU fault on rank 2 for prompts ≥ ~2k tokens

**Symptom.** 819-token prompts fine; 1,965 and 5,567 tokens killed worker 2 with `MMU Fault:
ENGINE GRAPHICS ... FAULT_PDE ACCESS_TYPE_VIRT_READ` at a 512 MB-aligned address, always on
the same GPU, always reported by the next Triton launch (`compute_slot_mapping`).

**Method.** `CUDA_LAUNCH_BLOCKING=1` and `TORCH_NCCL_ASYNC_ERROR_HANDLING=0` via the new
`DSV41_EXTRA_DOCKER` passthrough, so the traceback survives the NCCL watchdog; per-layer
stats (`DSV41_DEBUG_STATS=1`) to show rank 2 had not entered its forward; device syncs
before and after the PP receive and per KV-cache group around the slot-mapping kernel
(`DSV41_DEBUG_SYNC=1` in `gpu_worker.py`), plus a dump of every group's block-table
geometry; a standalone 4-GPU NCCL pipeline send/recv test up to 512 MB per hop (clean).

**Cause.** KV-cache group 5 is the compressor's `CircularBufferSpec` ring (block_size 8, one
block per request, table width padded to 16). The V1 model runner (which we must use: Engram
lookback ids are only handled there) runs the generic token→slot kernel on every non-Mamba
group; that kernel reads `block_table[req, pos // 8]`, i.e. up to 16k entries past a
16-entry row. On Hopper with the V2 runner this never happens (`slot_mapping_enabled = not
CircularBufferSpec`); on the V1 runner it is a silent out-of-bounds read until the address
leaves mapped memory. The compressor builder computes its own ring slots from the block
table, so the generic mapping was never used.

**Fix.** `overlay/patch_v1_circular.py`: `SlotMappingMode.NONE` for circular-buffer groups in
`may_reinitialize_input_batch`, mirroring the V2 runner. Verified at 1,965 / 5,567 / 29,067
prompt tokens.

## 3. PP cuts inside a kv-sharing group

V4.1 layers 3-7 read layer 2's compressed KV / indexer K caches, 9-13 read layer 8's, 15-19
layer 14's and 21-39 layer 20's, all through the forward context on the *same rank*. With
the decoder group (20-39) at 138 GiB, legal cuts alone cannot balance four 64 GB cards.
`overlay/hybrid/pp_shadow.py` re-instantiates the source layer's attention on the receiving
rank under the source's prefixes (so the KV manager allocates its caches there), ships the
source's post-norm attention input in `IntermediateTensors`, and replays kv_score →
compressor → insert_cache → indexer K (and, for index sources, the top-k). Layer 20's
candidate blocks travel the same way. Partition `7,7,10,16`: rank 1 shadows index source 2,
rank 3 shadows kv source 20.

## 4. Memory rules on 64 GB cards and a 123 GB host

- At most 7 GPU-expert layers per rank: 8 layers OOM'd in the Marlin MXFP4 repack
  (54 GiB of experts + ~4.5 GiB repack transient) at 62.4 GiB.
- kt-kernel keeps its own aligned copy of the FP4 weights and fp32-converted scales; the
  Python loader's tensors must be dropped after `load_weights` or each layer costs 13.4 GiB
  of RAM instead of 8.3 and the host swaps (the first request then hangs to the 300 s RPC
  timeout).
- `--max-num-batched-tokens 2048` bounds the Engram pinned staging, the kt-kernel prefill
  chunk and the sparse-prefill gather workspace (2.2 GiB for the ratio-1 layers).
- `DSV41_MEM_CAP_FRACTION=0.965` turns a near-top-of-card allocation into a clean OOM instead
  of an Xid-31 wedge that survives until reboot.

## 5. Getting from 8 to 16.7 tok/s (same outputs)

- **Full CUDA graphs did nothing** (8.1 either way): GPU device time is only ~27 ms of the
  step (in-worker `torch.profiler` via `DSV41_DEBUG_PROFILE=1`; this image has no
  `/start_profile` route). Per-rank timing (`DSV41_DEBUG_SYNC=1`, `DSV41_DEBUG_TIMING=1`)
  showed the CPU experts and the gaps around them were the rest.
- **kt-kernel's AVX2 MXFP4 MoE is one thread per expert.** 5.7-5.8 ms per layer-step at 8,
  16, 24 and 32 threads, linear in batch size: ~3 GB/s of packed weights per thread, compute-
  bound in the nibble decode. `overlay/hybrid/cpu_moe.cpp` splits every expert's rows across
  all threads (static schedule for decode so each thread streams contiguous rows, dynamic for
  prefill), decodes E2M1 through a byte LUT with the ×2 folded into the E8M0 scale, and
  accumulates in fp32: 2.4 ms per layer-step, ~44 GB/s against a measured ~52 GB/s DRAM
  ceiling (`bw` test, 16 threads). Exact against the torch reference (cosine 0.999999, max
  abs 1e-4 on outputs of magnitude 3e-3). 12 CPU layers: 10.9 tok/s.
- **The Marlin MXFP4 repack needs raw + packed on the GPU at once.** `prepare_moe_mxfp4_layer_
  for_marlin` builds the packed w13/w2 while the raw tensors are still referenced by the layer
  and by two caller frames: ~6.7 GiB of transient per layer, which is what limited a rank to
  7 expert layers (OOM at 62.4 GiB with 8). `overlay/hybrid/marlin_staged.py` copies the raw
  tensor to host memory, drops the GPU copy, and packs expert by expert into the preallocated
  output; `patch_marlin_staged.py` stops the callers from holding references. Bit-exact
  against vLLM's own prepare (`test_marlin_staged.py`). Result: 8 expert layers per rank,
  partition `8,12,8,12`, 9 CPU layers, 16.7 tok/s.
- **Pinned staging is a trap.** The first staged boot used pinned host buffers; torch's
  pinned allocator caches freed blocks for the life of the process, so each worker kept
  ~6.7 GiB locked and the host OOM-killed worker 3. Pageable staging fixed it (peak 87 GB).
- **Triton autotune under full-graph capture.** With `FULL_AND_PIECEWISE` the sparse
  indexer's paged MQA-logits kernel is captured; one autotune key (block size 128, finalized
  after the indexer's warmup ran with the placeholder 16) was missing, and the benchmark's
  device sync invalidated the capture. The warmup now covers 128, and `mqa_logits_triton.py`
  installs an `Autotuner._bench` guard that takes the first config (and logs the key) if a
  benchmark is ever requested during capture.

## 6. Smaller upstream issues met on the way

- **KV-cache tensor builder under PP** (`patch_kv_groups.py`): a projected group with no local
  layers keeps the global `UniformTypeKVCacheSpecs`, and the builder iterated that dict and
  allocated tensors for other ranks' compressor ring buffers (rank 3 died in KV allocation).
- **DeepGEMM gating** (`patch_mla_indexer.py`): `mla/indexer.py` gated on `has_deep_gemm()`
  (package importable) rather than `is_deep_gemm_supported()`, so the first request raised
  "Unsupported architecture" inside the metadata builder; the other ranks kept waiting on the
  PP receive, so the engine did not die and requests timed out instead.
- **kt-kernel under CUDA graphs**: only capture-registered batch sizes get persistent pinned
  I/O buffers; a graph captured with a temporary buffer replays against freed pinned memory
  (segfault in the worker thread). `install_cpu_experts` registers vLLM's capture sizes.
- **Weight iterator**: skipping the Engram tables and CPU layers' experts must happen inside
  the safetensors iterator (`patch_weight_iter.py`); filtering later still calls
  `get_tensor` on a 94 GiB table.
- **Pinned buffers under the CUDA default device**: `torch.empty(..., pin_memory=True)`
  without an explicit `device="cpu"` inside a worker lands on the GPU.

## 7. Speculative decoding under PP4 with CPU experts (n-gram, same outputs on code)

**What it buys.** Prompt-lookup (n-gram) drafts cost nothing to produce and are verified in one
forward pass. On this box a verify step with 1+K tokens is *not* cheap, though: the CPU-expert
layers stream the weights of every expert any row routes to, so a 4-row step moves up to 4x the
expert bytes (measured ~2.5x the wall time of a 1-row step). Speculation therefore pays only where
drafts are accepted most of the time — code edits, rewrites, quoting context — and costs a little
elsewhere. Numbers in RESULTS.md.

**What was broken, in the order it was found.** Every item below reproduced as garbage, a crash, or
a silent divergence from the eager reference (`tools/lpcheck.py` compares top-5 logprobs at three
positions against a saved eager run; `tools/specbench.py` compares greedy outputs against the
no-spec run and reads acceptance from `/metrics`).

1. *Non-last ranks have no drafter.* The V1 runner reads `self.drafter` on every rank; with PP the
   attribute only exists on the last one. `patch_v1_spec_pp.py` defines it as `None` first.
2. *Token bookkeeping across ranks.* Under PP the scheduler ships sampled tokens back to the
   workers (there is no direct last→first rank path). It shipped only the one token scheduled this
   step, so accepted draft tokens never reached ranks 0-2; the per-request token arrays drifted, and
   the next step indexed past the end. `patch_pp_spec_tokens.py` sends every token a worker has not
   seen yet, and the worker appends exactly those.
3. *Scheduling ahead of the output.* With the PP batch queue the scheduler could schedule a request
   again while its previous step was still in flight; with drafts pending that produced a batch made
   of drafts only, negative logits indices and a device assert. The same patch skips a request whose
   tokens are all in flight (non-async scheduling only).
4. *PIECEWISE graphs were captured without attention metadata.* The model gates Engram hashing and
   the PP shadow-source inserts on `attn_metadata`; during piecewise capture it is `None`, so both
   were baked into the graph as no-ops and decode logits depended on boot history.
   `patch_engram_piecewise.py` hands the model static (query_start_loc, slot_mapping, block_table)
   buffers of the Engram group, and `pp_shadow.py` runs its update as a breakable-cudagraph eager
   segment.
5. *Padded rows reached the CPU experts.* Graph padding (1 real row in a 4-row graph) ran full
   expert passes for the padding and changed the accumulation grouping of the real row.
   `patch_pad_mask.py` publishes `ForwardContext.is_padding` every step; `cpu_experts.py` masks the
   padded rows' routing (prose decode 7.0 → 12.7 tok/s at that point). Prefill-shaped batches are
   kept out of piecewise graphs (`patch_prefill_eager.py`).
6. *Capture sizes are rounded to multiples of K+1.* vLLM rounds every CUDA-graph capture size up to
   a multiple of `1 + num_speculative_tokens` whenever decode uses FULL graphs, so with K=3 the
   sizes 1, 2, 3 disappear and a draft-less step (one real token) replays a 4-row graph. The
   dispatcher also knows only one "uniform decode" query length (K+1), so 1-token steps fell to
   PIECEWISE graphs, whose eager attention/indexer/Engram segments cost ~35 ms of host time per
   step here. `patch_full_q1.py` adds a second family of FULL decode graphs with query length 1
   (`num_tokens == num_reqs`), dispatches draft-less steps to it, and skips the rounding
   (`DSV41_FULL_Q1=0` restores upstream behaviour). Logprobs on 1-token steps are then identical
   to eager (0.000 on every probe).

**What is left, and why it is structural.** A draft-less step still costs ~65 ms against ~58 ms
without speculation (streaming, thinking off). vLLM turns on *async scheduling* by default and
turns it off for CPU n-gram speculation. Without it the engine is synchronous: schedule → RPC →
rank-0 host prep (~4.5 ms) → the four-rank GPU chain → sample → a blocking `take_draft_token_ids`
RPC → next step; with it, the sampled token reaches ranks 0-2 by GPU broadcast and rank 0's prep
and launch for the next step overlap the current one. The GPU n-gram drafter keeps async
scheduling, but PP + async asserts `[num_reqs, 1]` sampled ids and its invalid-draft trimming
runs on every rank from a buffer only the last rank fills — it crashes on rank 0 as shipped.
Plumbing that through PP would recover at most the ~3 ms engine round trip, because rank 0's
prep must wait for the drafts anyway, so it was not pursued. The cross-rank timeline that
established this is `DSV41_DEBUG_TRACE=1` + `tools/tracetl.py` (steps 40-44: worker entry,
receive posted, launched, sent, GPU done, plus the engine's RPC issue time).

**Numerics.** Greedy output of the code-edit task is byte-identical with and without speculation.
Free prose diverges after a few hundred characters: a 4-row verify step evaluates the row with
different kernel tilings than a 1-row step, and this stack's eager path itself is not
batch-invariant (`tools/batchinv.py`: concurrent vs sequential prefill differs by up to 2.2 nats
on tail tokens with the same top-1). The deviations sit inside that envelope; rejection sampling
keeps the accepted tokens exactly those the 1+K-row verify pass would have sampled.

## 8. DSpark on the V1 runner (works; pays only on fresh code here)

DeepSeek-V4.1-Flash ships its own drafter: three MTP layers (`mtp.0-2`, 7.4 GiB in MXFP4 with 128
experts each) that draft a block of 5 tokens in one parallel pass and then sample them left to
right with a small Markov head. The image implements it only for the V2 model runner, and the V2
runner has no Engram lookback, which is why this port runs on V1. `overlay/hybrid/dspark_proposer.py`
subclasses V1's `DFlashProposer` and adds the DSpark specifics from the V2 speculator:

- anchor-as-first-prediction layout (N queries per request, every position sampled) instead of
  DFlash's 1+N with N mask slots;
- sequential Markov sampling (greedy) plus the checkpoint's confidence head, used for
  *adaptive truncation*: the draft is cut at the first position whose cumulative acceptance
  confidence drops below `DSV41_DSPARK_CONF` (0.7 by default; `/dump/dspark_conf` changes it at
  runtime), and the synchronous PP scheduler path simply verifies that many tokens, so
  low-confidence steps stay 1-2 rows;
- per-KV-group slot mappings and metadata, because the hybrid KV manager puts each of the draft's
  three sliding-window caches in its own group (V1 assumes one);
- loading under PP: only `mtp.*` tensors are read from the 475 GiB checkpoint (`_DSV41_ONLY_RE` in
  `weight_utils.py`), the token embedding is read from shard 2 on the last rank (the target's is a
  `PPMissingLayer` there), the LM head is aliased, the draft's parallel config is set to PP=1, the
  "V1 does not support dspark" check is bypassed, async scheduling is turned off under PP (its
  sampled-token broadcast assumes one token per request), and the eagle-family runner gates are
  guarded for ranks without a drafter.
- The draft attends over context through its sliding-window caches only (layers 40-42 have no
  compress ratio), non-causally within the block; the sparse-SWA builder already handles that.

`DSV41_SPEC_METHOD=dspark` selects it (K=5 fixed by `dspark_block_size`), with layers 33-39
moved to the CPU so the draft plus its 1 GiB embedding fit on rank 3.

**Why it does not replace n-gram here.** The draft is cheap (about 10 ms per step: inputs 4.9,
context insert 0.7, forward 1.9 in a piecewise graph, sampling 2.3). The verify step is not: a
6-row step costs about 265 ms, of which the cross-rank trace attributes ~95 ms to rank 1 and
~155 ms to rank 3, i.e. the CPU-expert layers at ~20 ms each. Six rows route to roughly 40
distinct experts per layer, and streaming those from host RAM sits at the DRAM ceiling; with 11
CPU layers that is ~220 ms. Moving the draft's own experts to the CPU to win back a target layer
nets to zero. Acceptance on free prose is modest (position 0: 68%, then 36/20/10/4%), so prose
loses even with truncation; fresh code accepts 85% of drafts (5.1 tokens per step) and gains.
Numbers in RESULTS.md.

## 9. The REAP-272E checkpoint: every expert on the GPUs

`LibertAIDAI/DeepSeek-V4.1-Flash-REAP-272E` keeps 272 of the 384 routed experts per layer
(router-weighted pruning; the card reports +4.1% text perplexity), same dense weights, same
Engram tables (not in the repo: link the base model's shards 47/48 in, *relatively*, because the
cache is bind-mounted at `/hf` inside the container; `link-reap-engram.sh`). Experts drop from
6.72 to 4.76 GiB per layer, which changes the memory arithmetic that shaped everything above.

- **Partition.** Legal PP cuts sit on KV/index-source layers (2, 8, 14, 20, 24, 28, 32, 36) and
  no 4-way split of those keeps every rank at 11 expert layers or fewer, so 8,12,8,12 would still
  need four layers on the CPU. The shadow plan turns out to handle cuts *inside* an index group:
  the later rank gets a shadow of the group's index source that replays its top-k (the helper
  that forbids such cuts was never wired in). With 10,10,10,10 rank 1 shadows source 8 and rank 3
  shadows 20 and 28, and all 40 layers' experts fit (~52 GiB per rank, KV pool 4.7M tokens).
  Validated against 8,12,8,12: same probe texts, identical greedy code-edit output, prose
  diverging at char 429 (the stack's usual kernel numerics).
- **Router.** vLLM's Triton DSv4 top-k kernel takes any expert count (it pads to a power of two
  and masks) but its admission check only allows 256 or 384, so 272 fell through to a CUDA
  kernel with a fixed expert table: `Unsupported expert number: 272`, the reason the card says
  the checkpoint "cannot run on vLLM". `patch_reap_router.py` relaxes the check.
- **Result.** With no CPU experts the decode step is ~37 ms and prefill runs at ~500 tok/s;
  speculative verify rows are cheap again, so DSpark (default here, on a 10,10,11,9 partition so
  its draft fits next to 9 layers on rank 3) reaches ~35 tok/s on prose and ~100 tok/s decode on
  code, and n-gram ~66 tok/s on copy-heavy code. Numbers in RESULTS.md.
- **Prefill.** With a drafter on, the engine core blocks in `take_draft_token_ids` after every
  batch, so a long prompt's 2048-token chunks went through the four ranks strictly one at a
  time: 1.4k tok/s, flat from 6k to 21k tokens, ~1.47 s per chunk = the sum of the four ranks.
  The overlay's `core.py` now skips that RPC for batches that do not complete a prompt
  (`DSV41_DRAFT_SKIP_PREFILL=1`), which lets the batch queue keep up to four chunks in flight:
  2.4k tok/s at 6k and 3.1k tok/s at 14k tokens, outputs unchanged. What remains is the per-rank
  chunk compute (~650 ms per 2048 tokens on the slowest rank) and the queue depth.

## 10. The 1017 checkpoint: what moved upstream in five weeks, and what was worth back-porting

`deepseek-ai/DeepSeek-V4.1-Flash-1017` (2026-10-17) is a weights-only update: `config.json`,
tokenizer and the 48-shard layout are byte-identical to the 0909 release, so the overlay loads it
unchanged. We serve `mrfakename/DeepSeek-V4.1-Flash-1017-abliterated` (the user's pick): a rank-2
refusal subspace projected out of `attn.wo_b` and `ffn.shared_experts.w2` in the 40 main layers
(requantized to FP8 with the original block scales); routed experts, embeddings, Engram tables and
the DSpark layers are the official 1017 bytes, and the repo ships its own Engram shards 47/48.
`serve/run-dsv41-1017-pp4.sh` wraps the launcher (container `dsv41-1017-pp`, :8007, `DSv41Flash1017`).

**Why not a newer vLLM.** Upstream merged the model (#56214, #56228) and has since moved it to
`vllm/models/deepseek_v41/`, renamed half the files our 27 anchor-based patches touch, and is 1,185
commits past v0.31.0; the official `deepseekv41-flash-0909` image is still the only DeepSeek-V4.1
image. Morrowmake's `vllm-cmp170hx` fork (0.32-dev, sm_80) serves GLM-5.3-Flash and
Qwen3.8-Flash-Next and has no DeepSeek-V4.1 code; its general pieces (packed PP hop, host
all-reduce, thin GEMMs) address costs that are not this model's floor here. The floor is the CPU
experts' DRAM bandwidth (§5), which no runner change moves. So the stack stays, and the upstream
delta was audited PR by PR for things that change outputs or memory on this layout:

| upstream | what it is | here |
|---|---|---|
| #56227 (merged 09-18) SWA-bounded replay | SWA caches leave prefix caching, the last 128 tokens of a prefix hit are recomputed; needs runner V2 | not a prefill win, V1 runner (Engram) → skipped |
| #62196 / #62199 (open) 1017 reference encoding | a user turn holding only tool results no longer ends the assistant turn (reasoning before a tool call is kept); content-block tool results stay structured; a literal image token in text is a 400 | `patch_encoding_1017.py` |
| 0909 image vs the reference encoder | the image's reasoning-effort table was low/high/xhigh/max = 25/50/75/100; DeepSeek's reference (0909 and 1017 alike) is low/high/max = 50/75/100 with `high` the default, so every default thinking request on this stack carried budget 50 instead of 75. Upstream main is now 50/75/75/100; #62226 adds `minimal`/`medium` | same patch: reference values, aliases |
| reference `latest_reminder` role | rendered by the image's encoder but rejected by its wrapper's role whitelist (#61446 fixes the Rust side) | same patch |
| #62208 (open) Engram at a stage entry | the first layer of a non-initial PP stage skipped its Engram injection; a partition starting a stage at layer 1 or 14 silently lost Engram | `patch_engram_stage_entry.py` (our partitions never cut there) |
| #61451, #58668, #46399 (merged) | spec-decode sampler micro-perf, stop-trimmed token accounting, dynamic-K guard | not on our paths |
| #61371 FlashMLA 2026.09.30 | Hopper kernels | n/a on sm_80 |

The encoder changes are checked against DeepSeek's own golden fixtures (`encoding/tests/` in the
1017 repo, five conversations covering tools, thinking, `latest_reminder`, quick-instruction tasks
and images): `ktests/test_encoding_1017.py` replays them through vLLM's tokenizer wrapper inside the
image. The unpatched image matches 2 of 5 (cases 1, 3, 4 fail: budget 50 vs 75, and the reminder
role); with the overlay all 5 match byte for byte.

**Memory at utilization 0.93.** Cards driven to 61-63 GiB have crashed on this box (§4), so the
1017 server runs at 0.93 like the REAP one. The base layout (8,12,8,12 with 9 CPU layers) left
rank 0 only 0.91 GiB of KV at 0.97, i.e. ~61 GiB in use; at 0.93 it cannot allocate a cache. The
wrapper therefore puts layer 7 (the last of rank 0) on the CPU as well and halves the prefill chunk
(1024 tokens; the eager-prefill activation peak is what the profiler reserves). The measured
per-rank numbers and the resulting speed are in RESULTS.md.

## 11. EXL3 experts and linears on sm_80: 3-bit weights, two deadlocks, one autotuner

The lossless speed ceiling of the unpruned model is set by the cold layers' experts on the CPU
(§5, §10); the only ways past it change the weights. REAP prunes experts (§9, −7.7 MMLU points);
re-quantizing to 3 bits keeps every expert. A home-made INT3 would not do: on real layer-20 experts
an asymmetric INT3 at the only group size that fits (g128, 3.15 bpw) perturbs each expert's output by
~40% RMS, three times what INT4 would add (`q3/int3study.py`). ExLlamaV3's trellis quantization is
the state of the art at 3 bits, and `LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw` exists: routed
experts at K=3 (layers 18-22 at 2), attention / shared experts / compressor / indexer at 5, indexer
`wk` 8, head 6, calibrated on 250 rows of exllamav3's default mix, and card-measured at +0.4% prose /
+1.8% code perplexity against the unquantized 1017. 196 GiB, so all 40 layers' experts fit the four
cards (4.75 GiB per layer, REAP's footprint) with a 10,10,10,10 partition and no CPU experts.

**Stack.** exllamav3 v1.6.3 compiled for sm_80 inside the 0909 image (`exl3/build-exllamav3.sh`;
its GEMM kernel has `__CUDA_ARCH__ > 890` branches with Ampere fallbacks). `overlay/exl3/dsv41_exl3.py`
is a port of Mia'a AI Lab's EXL3 overlay for the same image (their GB10 kit): `Exl3Config` registered
as `--quantization exl3`; `Exl3MoEMethod` keeps the experts packed (`w13_*`/`w2_*` trellis, suh, svh,
mul1 marker) and runs them through `exllamav3_ext.exl3_moe` (the fused trellis MoE kernel, 1.6.x ABI:
float K, `num_active`, deterministic scratch off, 16-row tiles; experts above 128 rows in a prefill chunk
take 128-row tiles of the same kernel); `Exl3LinearMethod` makes every packed dense matrix a
`LinearEXL3` (merged linears keep one per shard, `wo_a` one per o-group from `wo_a.slice.i.*`).
`patch_exl3.py` wires the registry and override order, the packed `head.*` names, the slice loader,
the compressor and indexer quant configs, and an EXL3 branch in the Ampere o-projection (inverse RoPE,
then the grouped EXL3 `wo_a`, instead of the bf16 einsum). The pack has no Engram tables; the SSD row
store reads them from the 1017 MXFP4 snapshot (`DSV41_ENGRAM_MODEL_DIR`; its shards 47/48 are
byte-identical to the official 1017's). Everything loads in ~70 s; the model answered correctly on the
first boot that got past warmup.

**Deadlock 1: one lock buffer, many streams.** The first graph-mode boots hung in the CUDA-graph
warmup with the two Engram ranks at 100% GPU while ranks 2 and 3 finished; eager mode and
`CUDA_LAUNCH_BLOCKING=1` both served fine. Ruled out: SM co-residency of the fused kernel's spinning
group barriers (`EXL3_MOE_NUM_ACTIVE=1` leaves 38 of 70 SMs free and still hung; all four cards have
70 SMs), the Engram SSD host callback (`DSV41_ENGRAM_ZERO=1` still hung), the Engram hash kernel's
binary search (converges on any data). The cause is in exllamav3: `exl3_gemm` (split-K reductions)
and `exl3_moe` (group barriers) both take `DevCtx::get_locks(device)`, one lock array per device,
which is safe in exllamav3's single-stream engine. This model forks EXL3 linears onto side streams:
the attention input projections (the compressor's kv-score, an EXL3 `fused_wkv_wgate`, on aux
stream 0) and vLLM's shared-experts stream, where the EXL3 shared-expert GEMMs run concurrently with
`exl3_moe`. Two EXL3 kernels on different streams corrupt the shared locks and spin forever; the
Engram ranks add one more concurrent projection and lost the race first. Fix: no aux streams and
`VLLM_DISABLE_SHARED_EXPERTS_STREAM=1` whenever the EXL3 pack is active (patch `dsv41 exl3 streams`).
The overlap it gives up is two small GEMMs per layer.

**Autotune inside capture.** `exl3_gemm` autotunes its cooperative kernel configuration per (rows,
k, n, K, ...) the first time it sees a shape, with timed launches and event syncs; inside a CUDA-graph
capture that is `operation not permitted when stream is capturing` (`coop_autotune.cu`). vLLM's
eager warmup covers most shapes before capture, but not all paths (the PP shadow layers' indexer
`wq_b` reached capture untuned once). Two measures: every dense `LinearEXL3` is run at rows
1,2,3,4,6,8,12,16 right after load (`EXL3_PRETUNE_ROWS`; the capture sizes), and exllamav3's tuning
cache persists on the host (`EXLLAMAV3_TUNE_CACHE` → `exl3/tune-cache/coop_autotune_v1.bin`), so
later boots start tuned.

**Per-expert Python loop is not graph-safe.** `EXL3_FUSED_MOE=0` (unique-expert `LinearEXL3`
loop) needs host syncs (`torch.unique(...).tolist()`) and fails capture with
`cudaErrorStreamCaptureInvalidated`; it remains a correctness reference for eager runs only.

**Speed, second round: profile first.** The first serving build decoded at 49 ms/step without speculation
and four concurrent streams barely beat one (22.6 tok/s aggregate). The in-worker profiler
(`DSV41_DEBUG_PROFILE=1`, now with `DSV41_DEBUG_PROFILE_T=<token counts>`) put ~11 ms of GPU time on each
rank per token: the fused MoE kernel 4.5 ms (450 µs per layer for 6 experts), dense EXL3 GEMVs 3.0 ms, the
rest the base stack. A per-pipe microbenchmark (`exl3/ubench/pipes.cu`) shows this card runs FFMA, IMAD,
DP4A and HFMA2 at full GA100 rate (no FMA throttle here), and Nsight Compute (`exl3/ubench/moe_layer.py`
under the host's ncu) shows the fused MoE kernel at 12% of DRAM bandwidth and 56% issue-slot use, ~10
thread-instructions per weight decoded, 25% occupancy (128 registers), stalls dominated by fixed-latency
dependencies and inter-block group barriers. Trellis decode is arithmetic-bound on A100-class silicon,
which has little ALU per byte of bandwidth compared with the consumer GPUs EXL3 targets: the 2-bit layers
cost exactly as much as the 3-bit ones, and each extra token in a batch adds the decode of ~4-5 more experts.
What moved the numbers, each verified against the previous build:

| change | effect |
|---|---|
| exact expert count at 1 token (`num_active` = top-k) | 6 groups of 11 SMs instead of 8 groups of 8 with two idle: 450 → 350 µs per layer |
| `wo_a` rebuilt once into the bf16 `[G, out, in]` operand of the inverse-RoPE einsum | 8 latency-bound GEMV launches per layer → one batched matmul; dense 3.0 → 1.8 ms per rank; rel. err vs the packed kernel 3e-3 (bf16 rounding) |
| tiered prefill MoE (16/32/64-row tiles by expert load, reconstruct + GEMM above 256 rows) | the 16-row kernel re-decoded hot experts once per 16 rows; prefill 1.46k → 2.61k tok/s at 33k tokens; wikitext ppl 2.8503 → 2.8541 (noise) |
| exllamav3's cooperative MoE kernel for 1-8 tokens (`exl3_moe_coop`: two launches, no group barriers) | 1.35-1.77x faster than the fused kernel per layer, outputs equal to 2e-3; graph-safe (self-resetting counters) |
| dense linears re-stored as Marlin W8A16 (8-bit, bf16 scale per 128 inputs; not the head) | bandwidth- instead of ALU-bound: 1.46x per layer at 1 token, 2.24x at 4; re-rounding error 0.65%; wikitext ppl −0.10% (CI includes 0) |
| n-gram speculation off for this build | async scheduling stays on (with it off each step pays four serial host-prep + PCIe hops, ~13 ms), and a 4-token verify step costs ~2.5x a 1-token step on EXL3 |

Net: prose decode 16.7 → ~29 tok/s, four streams 22.6 → ~70 tok/s aggregate, prefill ~2.6k tok/s.
The cooperative kernel's split-K / tile-width knobs (`EXL3_MOE_COOP_KSPLIT`, `EXL3_MOE_COOP_WIDE`) were
swept; its defaults are best on this card.

**Speculative decoding on the EXL3 build.** n-gram drafting (K=3) is synchronous in vLLM (CPU drafter:
no async scheduling), and on the first EXL3 build it lost on prose and batches. After the speed round the
verify step got cheap enough (a 4-token MoE step 858 µs per layer vs 286 at 1 token; dense flat) that code
edits ran 2x faster, but four concurrent prose streams fell from ~70 to ~43 tok/s and occasionally to 30.
Async speculation would not help this model: vLLM's async path verifies a fixed K+1 rows per request on
every step, drafts or not, and EXL3 rows are expensive. Three engine/scheduler fixes instead, each with
the measurement that pointed at it:

1. **Deferred per-batch draft fetch** (`core.py`, `DSV41_DEFER_DRAFT=1`). With a drafter the engine called
   `take_draft_token_ids` after every batch it launched, blocking until that batch had crossed all four
   stages: the PP batch queue never held more than one real batch. The fetch is now a non-blocking RPC
   issued right after the batch's `sample_tokens` (the worker answers RPCs in order, so it returns that
   batch's drafts before the next batch can overwrite them) and applied when the batch's result is popped,
   just before its requests become schedulable again. Queue depth went from ~1 to 4.00.
2. **Input-buffer guard under PP** (`patch_pp_input_event.py`). With several batches queued per rank in
   synchronous mode, a rank's stream can still wait on an upstream receive for batch k-1 while the CPU
   writes batch k+1 into the pinned staging tensors that batch k's queued H2D copies have not read yet.
   It surfaced as a device-side assert in `repeat_interleave` (GPU `query_start_loc` total ≠ CPU total)
   and an Xid 43 on rank 2 under four streams. vLLM only creates `prepare_inputs_event` for async
   scheduling; it is now created whenever PP > 1. The same race was latent in the prefill-chunk
   pipelining of §9.
3. **Decodes spread over the micro-batches** (`patch_pp_spread.py`, `DSV41_PP_SPREAD=1`, the idea of
   Morrowmake's `VLLM_PP_SPREAD_DECODES`). Requests that arrive together stayed in lockstep in one batch:
   no overlap between stages, and with drafts a 4-request step had up to 16 verify rows, past the
   cooperative MoE kernel's 8-row range (the fused kernel takes ~4 ms per layer there). At most
   ceil(running / pp_size) decodes are scheduled per step, so four requests ride four micro-batches.

| workload (warm, 3 passes) | no speculation | n-gram K=3 with the three fixes |
|---|---|---|
| code edit, 529-token prompt, 400 tokens streaming | 14.4 s | 7.3-7.9 s |
| specbench code edit (thinking on, incl. prefill) | 27.8 tok/s | 57.8 tok/s |
| 4 concurrent code edits, 400 tokens each | – | 136-156 tok/s aggregate |
| 4 concurrent prose streams, 200 tokens each | 66-71 tok/s aggregate | 72-82 tok/s aggregate |
| free prose, one stream | ~29 tok/s | ~26 tok/s |

Greedy code-edit output is byte-identical with and without speculation; prose diverges after ~200
characters, the stack's usual batch-shape numerics (§7). The remaining single-stream prose cost is the
synchronous host round trip on draft-less steps: ~4 ms of rank-0 attention-metadata building and ~2-3 ms
of output path (py-spy on the workers; the rest of the step is GPU time).

**Clocks.** Under pipeline-parallel decode each card is busy only part of every step, and the boost
governor holds the SM clock at 1140 MHz of a possible 1695 MHz with no throttle reason active; under denser
load it drifts up to ~1470 MHz. That is the ±30% run-to-run spread in single-stream numbers, and with
arithmetic-bound kernels a locked clock (`nvidia-smi -lgc 1695`, root) is worth up to ~1.5x more. Not done
here: it is a host setting for the owner of the cards.

**Memory at utilization 0.91.** 58.2 / 53.5 / 52.3 / 58.4 GiB per rank serving, KV pool 4.39M tokens
at a 262,144-token window (0.93 put ranks 0 and 3 at 60.1-60.5 GiB, too close to the 61-63 GiB where
cards have crashed). Numbers in RESULTS.md.

## 12. EXL3 experts with the original dense weights, DSpark, 8 sequences

Follow-ups taken from comparing this stack with CurtisAccelerate's EXL3 CMP-170HX kit, keeping PP4.

**Hybrid checkpoint.** Only the routed experts have to shrink to fit four 64 GB cards; the EXL3 pack also
re-quantizes attention, shared experts, compressor, indexer and head (5-6 bits), and our loader then
re-stored those as Marlin W8A16, i.e. 8-bit storage carrying 5-bit error. The original FP8 tensors take
the same ~1 byte per weight, run on the same Marlin kernel family on sm_80 (MXFP8 linears; `wo_a`
through the emulation path into one bf16 bmm), and carry no extra error. The head goes back to bf16
(+0.8 GiB on the last rank). There is a second reason: the abliteration edited only `attn.wo_b` and
`ffn.shared_experts.w2` (rank-2 projection, requantized to FP8 with the original scales), and the
routed experts are bit-identical to the original 1017. The EXL3 pack was quantized from the original,
so the pure-EXL3 server was *not* abliterated; the hybrid is, with experts that are the right ones for it.

- `tools/make-hybrid.py` builds a snapshot of relative symlinks into both HF snapshots (48 FP8 shards,
  40 EXL3 shards that hold routed experts), a merged `model.safetensors.index.json` (main-layer
  `ffn.experts.*` from the pack, everything else, `mtp.*` included, from the base) and a `config.json`
  whose quantization is `exl3` with `scope: routed_experts_only` and the base's FP8 config as
  `non_routed_quantization`.
- Both checkpoints name norms, gates, embeddings and attention sinks identically, so the loader would
  read every tensor of every listed shard and keep the last one. `patch_index_filter.py` makes
  `safetensors_weights_iterator` take a tensor only from the shard the index names
  (`DSV41_INDEX_FILTER=<snapshot>`).
- `Exl3Config` in hybrid scope builds an inner `DeepseekV4FP8Config` and delegates everything except the
  main layers' `RoutedExperts` to it; compressor `fused_wkv_wgate` and indexer `wk` (bf16 in the
  checkpoint, but given the quant config by the EXL3 patch) get `UnquantizedLinearMethod`, the head none;
  attribute reads (`weight_block_size`, `is_scale_e8m0`) fall through to the inner config. With no EXL3
  dense layers left, `DSV41_EXL3_DENSE=0` keeps vLLM's aux streams and the shared-expert stream.
- Result (same harness, paired over the 36 wikitext windows): perplexity 2.8200 vs 2.8512 for the pure
  pack (−1.09%, per-window nll −0.0110 ± 0.0046), against 2.7530 for the MXFP4 1017: a third of the
  quantization gap closed. Speed unchanged (prose 26-27 tok/s, code edit 58-65 tok/s with n-gram),
  prefill unchanged, needle at 28k recalled.

**DSpark instead of n-gram.** With every expert on the GPUs, verify rows are cheap (the cooperative MoE
kernel now covers up to 42 tokens), so the model's own drafter pays on prose too. It taps layers 37-39 and
needs 8.4 GiB with its embedding on the last rank: 10,11,11,8 fits it (cuts at 10 and 21 sit inside index
groups, covered by the shadow plan; 53.0-54.3 GiB per rank before KV, pool 1.26M tokens). The draft
loads with the original FP4/FP8 kernels (its layers are numbered 40-42, outside the hybrid's EXL3 range).

| workload (warm) | hybrid, n-gram K=3 | hybrid, DSpark K=5 |
|---|---|---|
| free prose, 400 tokens streaming | 14.8-15.0 s | 12.7-12.9 s |
| specbench prose (thinking on) | 26.2-27.2 tok/s | 31.7-32.0 tok/s (89% of drafted accepted, 1.1-1.15/step) |
| code edit, 400 tokens streaming | 6.5-7.4 s | 5.7-5.8 s |
| specbench code edit | 58.0-65.5 tok/s | 68.5-69.4 tok/s (4.7 tokens/step) |
| 4 prose streams, 200 tokens each | 81.7-84.6 tok/s aggregate | 87.7-90.8 tok/s aggregate |
| prefill 1.1k / 4.3k / 24k tokens | 0.79k / 1.78k / 2.57k tok/s | 0.73k / 1.69k / 2.33k tok/s |

Prefill pays 5-9% for the two 11-layer ranks. A prefix-cache hit does not cost acceptance (cold and hit
code edits: 4.84 / 4.76 tokens per step, identical text), and the cache cut a 6k-token follow-up's TTFT
from 5.9 s to 0.44 s.

**max-num-seqs 8.** With 8 sequences the launcher's capture list grew to 48 rows (8 requests x K+1) and
the estimated CUDA-graph pool to 8.4 GiB per rank, leaving no KV ("No available memory for the cache
blocks"). Under decode spreading a step never carries more than ceil(8/4) = 2 requests, i.e. 12 verify
rows, so the 4-request list `[1,2,3,4,5,6,8,10,12,18,24]` covers it (1.34 GiB pool, 1.23M-token KV).
8 prose streams: 144-145 tok/s in one wave vs 86-89 tok/s in two; single-stream numbers unchanged. A mixed
load (6 concurrent code edits + a 29k needle + an 8.6k prefill) completed with no errors or Xid.

**Adjacent images deadlock a request (found 2026-11-07, three weeks into serving).** A client that
sends several screenshots in one message got no answer for 26 minutes: its requests sat in RUNNING
with zero tokens scheduled and the GPUs idle, while text requests kept being served at full speed.
Cause: the scheduler frees an image's encoder-cache entry only once
`image_end + num_prefill_lookahead <= num_computed_tokens`, and every eagle-family drafter (DSpark
included) sets the lookahead to 1. The encoder cache holds one ~1,000-token image (budget 1088 =
`max_num_batched_tokens`). With two images and no text between them the prefill chunk ends at the
second image's start, which is the first image's end: the first entry is never freed (end + 1 >
computed), the second image can never be allocated, and `_try_schedule_encoder_inputs` returns 0
tokens for the request forever. Nothing is logged. The n-gram build (lookahead 0) did not have it;
one image, small images, or text between the images are fine. Upstream vLLM has since dropped the
deferral ("the drafter only reads ahead of num_computed_tokens"); `patch_mm_free.py` back-ports
that condition (our DSpark proposer never reads image embeddings, `inputs_embeds=None`).
`tools/mmtest.py` reproduces the case and is the check after a restart.

**Not done: a packed PP hop.** Morrowmake's `VLLM_PP_PACKED_HOP` copies a hop's tensors into one buffer
and sends it with one NCCL op (V2 runner). Here a hop carries the mHC streams, `pre_mix`, shadowed
index-source activations and candidate blocks. Measured between two cards (NCCL over host shared memory,
~1.6 GB/s): 1 token 144 → 49 µs, 6 tokens 264 → 232 µs, 12 tokens 482 → 453 µs, a 1088-token prefill
chunk 38.8 ms either way. At most ~0.3 ms of a ~36 ms decode step over three hops; prefill hops are
bandwidth-bound. The CPU-side metadata round trip it also removes stays ahead of the GPU in our traces.

**Self-check.** The one-time tiered-prefill comparison used to run on the memory-profiling pass
(placeholder activations, all tokens on 6 experts) and always logged NaN; it now waits for finite input.

## 13. The 1214 checkpoint: an uncalibrated expert pack costs six MMLU points

`deepseek-ai/DeepSeek-V4.1-Flash-1214` (2026-12-14) is again a weights-only refresh: `config.json` and the
tokenizer are byte-identical to 1017, every weight shard changed, including the Engram tables (range-sampled
against 1017: different, so 1214 needs its own shards 47/48). The reference `encoding.py` changed 224 lines, all
of it special-token span tracking (a literal control token inside user or tool text is tokenized as text); the
rendered prompts are byte-identical on DeepSeek's five test cases, so the 1017 encoder port is unchanged. Three
parallel tool calls in one turn come back as three `tool_calls` through the existing parser.

**Building the hybrid without the 475 GiB checkpoint.** `PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw` already has
our hybrid's layout (EXL3 routed experts, everything else the official bytes, no Engram), so
`tools/make-hybrid-pack.py` links its shards, the two official Engram shards and, optionally, a file of
replacement dense tensors, and writes the merged index from the shards' own headers (the pack's index lists
46,080 `.mcg` names its files do not hold). The abliteration comes from
`OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored`: `tools/fetch-dense.py` pulls only its 1,251 non-routed
main-layer tensors (6.7 GiB) with HTTP range requests and first checks 200 routed-expert tensors across all 40
layers against the official repo (identical: it edits `attn.wo_b` and `shared_experts.w2` only).
`yetalabs/...-Abliterated` edits routed experts' `w2` in layers 10-25 and cannot be paired with an expert pack.

**The pack is lossy, and the proof needed the unquantized model.** Same harness as §11-12:

| build | wikitext-2 ppl | MMLU |
|---|---|---|
| 1017 unquantized (MXFP4 experts) | 2.7530 | – |
| 1017 hybrid, LibertAI calibrated pack | 2.8200 (+2.4%) | 84.0% of 1000 |
| 1214 unquantized (MXFP4 experts, 12 CPU layers, `serve/run-dsv41-1214-native-pp4.sh`) | 2.8573 | 84.0% of 300 |
| 1214 hybrid, PixelML pack, official dense | 3.3349 (+16.7%, nll +0.154 ± 0.011) | 77.8% of 1000; 77.3% on the same 300 (p = 0.001) |
| 1214 hybrid, PixelML pack, abliterated dense | 3.3336 | 78.5% of 1000 (vs official dense p = 0.34) |

So the refresh itself moves wikitext by +3.8% and MMLU not at all, the abliteration is free, and the pack costs
+16.7% perplexity and about six MMLU points. Its card says why: identity Hessian, no calibration, "quality not
yet measured". A 3-bit trellis fitted to the weights alone is seven times worse on perplexity than one fitted to
activations at slightly fewer bits. Python stdlib code perplexity moves less (1.4812 vs 1.3753 for the 1017
hybrid, +7.7%).

**Memory.** K=3 on all 40 layers is ~8 GiB more than LibertAI's 1017 mix (layers 18-22 at K=2): 53.4 / 52.1 /
52.5 / 54.0 GiB per rank before KV on 10,10,10,10, KV pool 2.0M tokens, and no room for the 8.4 GiB DSpark
drafter, so n-gram drafting (prose 26 tok/s, code edit 66 tok/s, 4 streams 93 tok/s aggregate).

**No calibrated alternative yet.** `BobClawblaw/...-EXL3-2.5bpw-dense6bpw-mcg` is calibrated (full Hessians,
+2.9% wikitext on its card) but its trellis is 40 words per tile, a half-integer rate, with the `mcg` codebook;
exllamav3 decodes half-integer rates with `mul1` only (still true in 1.7.4), so it is a TensorFold-only dialect.

**A calibrated pack fixes it (same day).** `nixlab/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw` (exllamav3 1.7.4,
250 x 2048 calibration, `mul1`, integer rates, the 1017 pack's allocation: routed experts K=3 with layers 18-22 at
K=2; built from the same official bytes, the two upstream revisions differ only in the README).
`make-hybrid-pack.py --experts` takes only its routed experts and reads the K map per layer from the trellis shapes;
the official non-routed tensors were first taken from PixelML's pack and then copied out of it into one 17 GiB
file (`tools/extract-nonrouted.py`, 3,913 tensors read back identical), so the 208 GiB pack could be deleted. Wikitext perplexity 2.9359: +2.75% over the
unquantized 1214 (nll +0.027 +- 0.006), against +16.7% for the identity-Hessian pack; MMLU-1000 83.9% (PixelML
experts 78.5%, p < 1e-4; 1017 hybrid 84.0%, p = 1.0; unquantized 1214 on the common 300: 82.3% vs 84.0%, p = 0.30).
With the K=2 layers back, the DSpark drafter fits on 10,11,11,8 exactly as for 1017 (53.0-54.3 GiB per rank before
KV, pool 1.24M tokens): prose 35-36 tok/s, code edit 74-76, 4 streams ~99, 8 streams 157, 24k prefill 2.56k tok/s
with the 1.7.4 kernels of section 14. The Engram store and the drafter's token embedding are now read through the
snapshot's own index (`DSV41_ENGRAM_MODEL_DIR` = the snapshot), so nothing needs the full official checkpoint.

**Two regressions the EXL3 patches had left in native-format servers**, found when the unquantized baseline
would not boot: the quantization registry imported `dsv41_exl3` whenever vLLM walked all methods to detect a
checkpoint (the module is mounted only for EXL3 servers; now a stub that never matches), and the compressor
`fused_wkv_wgate` and indexer `wk` layers, bf16 in the checkpoint, were handed the FP8 quant config (now only an
`Exl3Config`). The 1017 native server (:8007) was broken by the same two since October.

## 14. December upstream audit: one hole closed, one free speedup

Audit of vLLM v0.32-v0.35, exllamav3 1.7 and the CMP 170HX forks against this stack (0909 image + overlay, V1
runner, PP4 on x4 links).

**Control tokens in client text were real control tokens** (`patch_special_tokens.py`, back-port of
vllm-project/vllm#68468). The V4.1 tokenizer rendered the conversation to one string and encoded it, so
`<｜User｜>` / `<｜Assistant｜>` / `<think>` / the DSML markers written inside a user message, a tool result, a tool
definition or a tool-call argument came out as the control tokens: a tool result with a fake user and assistant
marker produced three real user turns instead of two. Now every added token in client text is wrapped in
per-request sentinels before rendering; the prompt is split at the sentinels, template-emitted control tokens
keep their ids and everything else is encoded by a copy of the tokenizer without the added vocabulary (the
reference encoder's 1214 "special spans", done the way upstream did it). Assistant text keeps the eight grounding
tokens. `ktests/test_special_tokens.py` against the pre-patch tokenizer: clean prompts token-identical in six
configurations, injected text adds no control tokens (29 vs 29; 59 before) and decodes to the same characters,
tool definitions covered, `tokenize=False` cannot be used to get the text re-tokenized; DeepSeek's five golden
encoding cases still pass. Rendering a 201-message history with a marker in every tool result takes 44 ms
(315 ms on the old path). This closes forged turns, not prompt injection: the abliterated 1214 build still obeys
a plain-text "new instruction" planted in a tool result.

**Encoder-cache references of a waiting request** (`patch_mm_free.py`, the applicable part of #70242): a waiting
request that took a cache hit and then could not be scheduled kept its reference. In this configuration (drafter
look-ahead at most 1, images always separated by at least one token) the path is hard to reach; the fix is three
lines. #72409 (open, the running-queue counterpart under KV exhaustion) is not applied. Upstream's own fix for the
adjacent-image deadlock of §12 is #60553.

**exllamav3 1.7.4 kernels** (`exl3/build-exllamav3-ref.sh v1.7.4 174`, `DSV41_EXL3_SITE=site-174`, default for the
1214 server). 1.7 reworked the block-sparse MoE kernel shapes for K=3 (coalesced warp loads, no register spills).
`exl3_moe` and `exl3_moe_coop` gained an `act_limit2` argument and `exl3_moe` a trailing `order`; the overlay
passes them when the extension has `exl3_moe_rows` (`_abi17`). Layer 23 of the 1214 pack, one card, CUDA-graph
replay:

| tokens | cooperative, 1.6.3 | cooperative, 1.7.4 | fused (both) |
|---|---|---|---|
| 1 | 253 µs | 199 µs (−22%) | 376 µs |
| 4 | 872 µs | 756 µs (−13%) | 1270 µs |
| 16 | 3191 µs | 2709 µs (−15%) | 3990 µs |
| 42 | 6886 µs | 5872 µs (−15%) | 8350 µs |

Outputs agree with the per-expert reference loop to 2e-3 - 7e-3 (1.6.3: 1.2e-2); wikitext perplexity 3.3336 →
3.3364 (+0.08%, per-window nll +0.0008 ± 0.0017). Served: prose 26.2 → 30.1 tok/s, code edit 65.7 → 71.0, 4 streams
92.8 → 99.2, 8 streams 167, 24k prefill 2.57k → 2.82k tok/s.

**Tool-call parser** (`patch_parser_tools.py`, `ktests/test_tool_parser.py`: 16/16, the shipped parser fails 4).
The 0909 parser streamed a string argument only when a delta contained `>`: measured on the server, an 80 s
`write_file` call arrived as 20 SSE chunks with silences of up to 18.5 s, and text without `>` would be silent until
its closing tag, which is what trips a client's stream-idle timeout. Back-ported from vllm#58780 with the engine hook
of #61253: an `arg_value_extender` streams every delta of an open `string="true"` value as escaped JSON text without
reconverting (9,260 characters in 32-character chunks: 293 argument deltas instead of 5, exact round trip at chunk
sizes 1 / 7 / 32 / 4096, values containing markup included). Also: a parameter without the `string` attribute is
kept (it was dropped, leaving a call with `{}`); `<｜DSML｜ tool_calls>` (V4's wrapper name with V4.1 spacing, #62517)
opens a tool block instead of leaking into `content`; an invoke without the wrapper is still a call; text after the
block is dropped. This engine takes one literal per terminal, so the opener variant is a second terminal with the
first one's transitions. #73288 and #73873 (open upstream) are not ported.

**Looked at, not taken.** #60613 (no caller passes `out=` here), #65926 (fallback kernels only), tokenizer
deep-copy / prefix-token-cache work (#73046, #71502: render + tokenize is 0.3 s for a 184k-token history),
everything Blackwell / ROCm / FlashInfer / PCP / all-reduce, V2-runner PP transport (#70919, #71295). Upstream has
merged Engram at a PP stage entry (#62208), the 1017 encoder (#62199) and DSpark under PP (#66063, V2 runner) but
still has no Ampere sparse-MLA path (#64783 open) and no image newer than 0909.

**The hardware ceiling.** Morrowmake's `dsv41-flash-cmp170hx-recipe` 1.0.2 serves the same 1017 hybrid on four of
these cards with tensor parallelism at 297 tok/s (code) / 170 (prose) for one user and up to 868 at eight, on PCIe
Gen2 **x16** links (cards with the x16 capacitor modification); on x4 "it is bus-bound and far slower". This box
negotiates width 4 of 16, which is why it runs pipeline-parallel.

## Diagnostic switches (all off by default)

| switch | effect |
|---|---|
| `DSV41_CG=NONE` | no CUDA graphs (eager), for tracebacks that point at the right kernel |
| `DSV41_EXTRA_DOCKER="-e CUDA_LAUNCH_BLOCKING=1 -e TORCH_NCCL_ASYNC_ERROR_HANDLING=0"` | synchronous launches; the exception is logged before the NCCL watchdog aborts |
| `DSV41_DEBUG_STATS=1` | per-layer \|h\| / residual stats every step (each line syncs) |
| `DSV41_DEBUG_DUMP=/dump`, `DSV41_DEBUG_DUMP_LAYERS=0,1,2` | attn/ffn input+output dumps for 1 < T ≤ 64 batches, plus per-stage attention dumps for `ktests/ref_stages.py` |
| `DSV41_DEBUG_SYNC=1` | device syncs around the PP receive and per KV group in slot mapping; logs block-table geometry and per-step recv-wait/forward times |
| `DSV41_DEBUG_TIMING=1` | per-layer wall time (with syncs) every 16th decode step |
| `DSV41_DEBUG_PROFILE=1` | wraps the 41st decode step in `torch.profiler` and logs the top kernels by device time per rank |
| `DSV41_DEBUG_SPEC=1` | logs every small batch's CUDA-graph dispatch (tokens, requests, uniform, mode, descriptor) |
| `DSV41_DEBUG_ENGRAM=1` | checks the static Engram metadata buffers against the live attention metadata every step |
| `DSV41_DEBUG_GDUMP=/dump` | graph-safe per-layer / sub-block activation dumps (`cudaLaunchHostFunc` + pinned buffers), compared with `ktests/diff_gdump.py` |
| `DSV41_DEBUG_CORE=1` | engine-core phase means (schedule, RPC issue, wait, take_draft, update) every 32 real steps |
| `DSV41_DEBUG_TRACE=1` | cross-rank timeline of decode steps 40-44 (worker entry, receive posted, launched, sent, GPU done, engine issue) rendered by `tools/tracetl.py` |
| `DSV41_FULL_Q1=0` | upstream behaviour under speculation: capture sizes rounded to K+1, draft-less steps in PIECEWISE graphs |
| `DSV41_PREFILL_EAGER=0` | let prefill-shaped batches use piecewise graphs |
| `DSV41_DEBUG_DSPARK=1` | per-phase timing of the DSpark draft step (with syncs), every 32 calls |
| `CPU_MOE_TRACE=1` | the native CPU kernel prints its phase times |
| `DSV41_ENGRAM_ZERO=1` | Engram lookups return zeros (isolates the SSD path) |
| `DSV41_MHC_TORCH=1` | torch mHC instead of tilelang |
