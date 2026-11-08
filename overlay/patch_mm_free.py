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
if "dsv41 mm free" in s:
    print("already patched"); sys.exit(0)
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
assert s.count(old) == 1, s.count(old)
open(p, "w").write(s.replace(old, new)); print("patched", p)
