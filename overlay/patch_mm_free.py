#!/usr/bin/env python3
"""Encoder-cache deadlock with adjacent images under an eagle-family drafter (DSpark here).

The image's scheduler frees a request's encoder-cache entry (an image's embeddings) only once
`image_end + num_prefill_lookahead <= num_computed_tokens`; with DSpark the lookahead is 1. The
encoder cache holds one ~1,000-token image (budget 1088 = max_num_batched_tokens). Two images with
no text between them: the chunk stops at the second image's start (= the first image's end), the
first entry is never freed (end + 1 > computed), the second can never be allocated, and the request
sits in RUNNING forever with 0 tokens scheduled while other requests are served. Upstream vLLM has
since dropped the deferral ("the drafter only reads ahead of num_computed_tokens, so it cannot
reference this input"); this is that condition. Our DSpark proposer never reads encoder embeddings
(inputs_embeds=None). Reproduced with tools/mmtest.py. usage: <v1/core/sched/scheduler.py>"""
import sys
p = sys.argv[1]; s = open(p).read()
DONE_FREE = "dsv41 mm free" in s
old = '''        # Defer the free by the drafter's look-ahead so an entry stays
        # referenced until the drafter's read-ahead has also passed it,
        # mirroring the shift the encoder scheduling path applies.
        spec_lookahead = self.num_prefill_lookahead
'''
new = '''        # dsv41 mm free: no deferral by the drafter's look-ahead (as upstream now does). With the
        # deferral, two adjacent images deadlock a request: the chunk ends at the second image's
        # start, the first image's entry is never freed, the second never fits the encoder cache.
        # The drafter reads only ahead of num_computed_tokens, and ours never reads image embeddings.
        spec_lookahead = 0
'''
if DONE_FREE:
    print("already patched (free without look-ahead)")
else:
    assert s.count(old) == 1, s.count(old)
    s = s.replace(old, new); print("patched", p, "(free without look-ahead)")

# vllm-project/vllm#70242 (merged 2026-12-07), the part that applies to this scheduler: a WAITING request that got
# an encoder-cache hit and then cannot be scheduled this step kept its reference, so the entry could not be
# evicted for anybody else until that request ran. Release it; the next attempt takes the hit again.
old_w = '''                    if num_new_tokens == 0:
                        # The request cannot be scheduled.
                        break

                # During async KV load, no forward pass is run yet.
'''
new_w = '''                    if num_new_tokens == 0:
                        # The request cannot be scheduled.
                        # dsv41 mm waiting free: drop encoder-cache hits pinned while planning it
                        if request.has_encoder_inputs and not self.is_encoder_decoder:
                            self.encoder_cache_manager.free(request)
                        break

                # During async KV load, no forward pass is run yet.
'''
if "dsv41 mm waiting free" in s:
    print("already patched (waiting free)")
else:
    assert s.count(old_w) == 1, s.count(old_w)
    s = s.replace(old_w, new_w); print("patched", p, "(waiting free)")
open(p, "w").write(s)
