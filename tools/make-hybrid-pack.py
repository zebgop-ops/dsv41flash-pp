#!/usr/bin/env python3
"""Hybrid snapshot from a routed-expert EXL3 pack that already carries the official non-routed tensors
(PixelML/DeepSeek-V4.1-Flash-1214-EXL3-3bpw): link the pack's shards, the Engram shards 47/48 from the official
checkpoint the pack was made from, and optionally a small safetensors file of replacement dense tensors
(tools/fetch-dense.py, e.g. an abliteration's edits); write a merged model.safetensors.index.json, a config.json
with quantization exl3 / scope routed_experts_only, and a uniform exl3_k_map.json. Serve it with
DSV41_INDEX_FILTER=<out> so each tensor is read from the file the index names (the dense file overrides the
pack's copies of the same names). Everything is relative symlinks: the HF cache is bind-mounted at /hf.
With --experts <snapshot> the routed experts come from a second EXL3 pack instead (e.g. a calibrated one whose own
dense tensors are EXL3 and are not used): the first pack then only supplies the official non-routed tensors.
The K map is read per layer from the trellis shapes.
usage: make-hybrid-pack.py <pack snapshot> <official snapshot with shards 47/48> <out dir> [dense.safetensors] [--experts <snapshot>]"""
import json, os, re, struct, sys

argv = sys.argv[1:]
experts = None
if "--experts" in argv:
    i = argv.index("--experts"); experts = os.path.abspath(argv[i + 1]); del argv[i:i + 2]
pack, official, out = (os.path.abspath(p) for p in argv[:3])
dense = os.path.abspath(argv[3]) if len(argv) > 3 else None
N_MAIN = 40
ROUTED = re.compile(r"^layers\.(\d+)\.ffn\.experts\.\d+\.")

def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; return json.loads(f.read(n))

pi = json.load(open(os.path.join(pack, "model.safetensors.index.json")))["weight_map"]
have = {f for f in os.listdir(pack) if f.endswith(".safetensors")}
missing = sorted({v for v in pi.values()} - have)
assert all(os.path.exists(os.path.join(official, f)) for f in missing), f"not in pack or official: {missing}"

# the index of this pack lists names its shards do not hold (.mcg next to .mul1): keep what the files hold
wm = {}
for f in sorted(have | set(missing)):
    src = pack if f in have else official
    for k in st_header(os.path.join(src, f)):
        if k != "__metadata__":
            assert k not in wm, f"{k} in both {wm[k]} and {f}"
            wm[k] = f
stale = sorted(set(pi) - set(wm)); absent = sorted(set(wm) - set(pi))
is_routed = lambda k: (m := ROUTED.match(k)) is not None and int(m.group(1)) < N_MAIN
exp_dir, exp_files = pack, {}
if experts:   # routed experts from the second pack; the first keeps only its non-routed tensors
    exp_dir = experts
    for k in [k for k in wm if is_routed(k)]:
        del wm[k]
    for f in sorted(x for x in os.listdir(experts) if x.endswith(".safetensors")):
        names = [k for k in st_header(os.path.join(experts, f)) if k != "__metadata__" and is_routed(k)]
        if names:
            assert f not in have and f not in missing, f"shard name {f} exists in both packs"
            exp_files[f] = names
            for k in names:
                wm[k] = f
routed = [k for k in wm if is_routed(k)]
assert routed and all(k.rsplit(".", 1)[1] in ("trellis", "suh", "svh", "mul1", "mcg") for k in routed), "routed experts are not all EXL3"
assert {int(ROUTED.match(k).group(1)) for k in routed} == set(range(N_MAIN))
layer_k = {}   # bits per layer, from every routed trellis
for f in sorted({wm[k] for k in routed if k.endswith(".trellis")}):
    for k, v in st_header(os.path.join(exp_dir, f)).items():
        if k.endswith(".trellis") and is_routed(k):
            kk = v["shape"][-1] / 16
            assert kk == int(kk), f"{k}: half-integer rate {kk} (not supported with this codebook)"
            layer_k.setdefault(int(ROUTED.match(k).group(1)), set()).add(int(kk))
assert all(len(v) == 1 for v in layer_k.values()), {l: v for l, v in layer_k.items() if len(v) > 1}
layer_k = {l: next(iter(v)) for l, v in sorted(layer_k.items())}

os.makedirs(out, exist_ok=True)
def link(src_path, name):
    dst = os.path.join(out, name)
    if os.path.lexists(dst): os.remove(dst)
    os.symlink(os.path.relpath(src_path, out), dst)
for f in sorted(have): link(os.path.join(pack, f), f)
for f in sorted(exp_files): link(os.path.join(experts, f), f)
for f in missing: link(os.path.join(official, f), f)
n_dense = 0
if dense:
    name = "dense-override.safetensors"; link(dense, name)
    for k in st_header(dense):
        if k == "__metadata__": continue
        assert k in wm and not ROUTED.match(k), f"override {k} is not a non-routed tensor of the pack"
        wm[k] = name; n_dense += 1
for f in ("tokenizer.json", "tokenizer_config.json", "encoding", "chat_template.jinja"):
    src = next((os.path.join(d, f) for d in (pack, official) if os.path.exists(os.path.join(d, f))), None)
    if src: link(src, f)

json.dump({"metadata": {"hybrid": {"pack": pack, "experts": experts, "official": official, "dense": dense, "routed_layers": N_MAIN}},
           "weight_map": dict(sorted(wm.items()))}, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=1)
cfg = json.load(open(os.path.join(pack, "config.json")))
pq = json.load(open(os.path.join(exp_dir, "config.json")))["quantization_config"]
ocfg = json.load(open(os.path.join(official, "config.json")))
bits = sum(layer_k.values()) / len(layer_k)
marker = {k.rsplit(".", 1)[1] for k in routed} & {"mul1", "mcg"}
assert marker == {pq.get("codebook", "mul1")}, f"codebook markers {marker} vs config {pq.get('codebook')}"
cfg["quantization_config"] = {"quant_method": "exl3", "avg_bits": round(bits, 3), "codebook": pq.get("codebook", "mul1"),
                              "scope": "routed_experts_only", "num_main_layers": N_MAIN,
                              "non_routed_quantization": ocfg["quantization_config"]}
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
json.dump({"codebook": pq.get("codebook", "mul1"), "num_hidden_layers": N_MAIN, "routed": {str(l): k for l, k in layer_k.items()}},
          open(os.path.join(out, "exl3_k_map.json"), "w"))
ksum = ", ".join(f"K={k}: {sum(1 for v in layer_k.values() if v == k)} layers" for k in sorted(set(layer_k.values())))
print(f"{len(wm)} tensors in {len(set(wm.values()))} files: {len(routed)} EXL3 routed-expert tensors ({ksum}), "
      f"{len(missing)} shards from the official checkpoint, {n_dense} dense overrides; "
      f"{len(stale)} index-only names dropped, {len(absent)} file-only names added -> {out}")
