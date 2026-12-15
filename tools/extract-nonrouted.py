#!/usr/bin/env python3
"""Copy every tensor that is NOT a main-layer routed expert out of a DeepSeek-V4.1 checkpoint or routed-expert EXL3
pack into one safetensors file, and lay out a small "pack" directory around it (index, config, tokenizer files) that
tools/make-hybrid-pack.py accepts as its first argument. Used to drop a 208 GiB pack that was only kept for the ~20 GiB
of official non-routed tensors it carries. Every copied tensor is read back and compared with its source.
usage: extract-nonrouted.py <source snapshot> <official snapshot (config, tokenizer, shards 47/48)> <out dir>"""
import hashlib, json, os, re, shutil, struct, sys

src, official, out = (os.path.abspath(p) for p in sys.argv[1:4])
N_MAIN = 40
ROUTED = re.compile(r"^layers\.(\d+)\.ffn\.experts\.\d+\.")
is_routed = lambda k: (m := ROUTED.match(k)) is not None and int(m.group(1)) < N_MAIN

def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; return json.loads(f.read(n)), 8 + n

entries = []   # (name, dtype, shape, file, absolute offset, size)
for f in sorted(x for x in os.listdir(src) if x.endswith(".safetensors")):
    h, base = header(os.path.join(src, f))
    for k, v in h.items():
        if k == "__metadata__" or is_routed(k) or ".engram.embed." in k:
            continue
        a, b = v["data_offsets"]; entries.append((k, v["dtype"], v["shape"], f, base + a, b - a))
entries.sort(key=lambda e: e[0])
assert len({e[0] for e in entries}) == len(entries), "duplicate tensor names across shards"
total = sum(e[5] for e in entries)
print(f"{len(entries)} non-routed tensors, {total/2**30:.2f} GiB, from {len({e[3] for e in entries})} shards", flush=True)

os.makedirs(out, exist_ok=True)
name = "native-nonrouted.safetensors"
meta, off = {"__metadata__": {"source": src, "format": "pt"}}, 0
for k, dt, shape, _, _, size in entries:
    meta[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + size]}; off += size
hj = json.dumps(meta, separators=(",", ":")).encode(); hj += b" " * (-len(hj) % 8)
digests = {}
with open(os.path.join(out, name + ".part"), "wb") as w:
    w.write(struct.pack("<Q", len(hj))); w.write(hj)
    for k, _, _, f, pos, size in entries:
        with open(os.path.join(src, f), "rb") as r:
            r.seek(pos); data = r.read(size)
        assert len(data) == size, k
        digests[k] = hashlib.sha256(data).digest(); w.write(data)
os.replace(os.path.join(out, name + ".part"), os.path.join(out, name))
# read back and compare
h, base = header(os.path.join(out, name)); bad = 0
with open(os.path.join(out, name), "rb") as r:
    for k, _, _, _, _, size in entries:
        a, b = h[k]["data_offsets"]; r.seek(base + a)
        bad += hashlib.sha256(r.read(b - a)).digest() != digests[k]
assert bad == 0, f"{bad} tensors differ after the copy"
print(f"verified: {len(entries)} tensors read back identical", flush=True)

# the pack layout make-hybrid-pack.py expects
oi = json.load(open(os.path.join(official, "model.safetensors.index.json")))["weight_map"]
wm = {k: name for k, *_ in entries}
wm.update({k: v for k, v in oi.items() if ".engram.embed." in k})
json.dump({"metadata": {"extracted_from": src}, "weight_map": dict(sorted(wm.items()))},
          open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)
for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
    shutil.copy2(os.path.join(official, f), os.path.join(out, f))
if os.path.isdir(os.path.join(official, "encoding")) and not os.path.exists(os.path.join(out, "encoding")):
    shutil.copytree(os.path.join(official, "encoding"), os.path.join(out, "encoding"))
print("wrote", out, "->", sorted(os.listdir(out)))
