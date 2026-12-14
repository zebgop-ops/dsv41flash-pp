#!/usr/bin/env python3
"""Fetch only the non-routed main-layer tensors of a DeepSeek-V4.1 checkpoint on the Hub (attention, shared
experts, norms, gates, hc_*, Engram projections: ~170 MiB per layer) into one local safetensors file, with HTTP
range requests instead of a 475 GiB download. Used to take an abliteration's dense edits and pair them with an
EXL3 routed-expert pack (FINDINGS §12-13). Also spot-checks that the repo's routed experts equal a reference
repo's (an abliteration that edits routed experts cannot be combined with an expert pack).
usage: fetch-dense.py <repo> <out.safetensors> [reference repo for the routed-expert check]"""
import concurrent.futures as cf, json, re, struct, sys, time, urllib.request, urllib.error

repo, out = sys.argv[1], sys.argv[2]
ref = sys.argv[3] if len(sys.argv) > 3 else None
N_MAIN = 40
UA = {"User-Agent": "fetch-dense"}

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k): return None
_noredir = urllib.request.build_opener(NoRedirect)
_cdn = {}
def cdn_url(repo, fname):
    """Resolve the signed CDN URL once per file; ranges then go straight to the CDN."""
    key = (repo, fname)
    if key not in _cdn:
        url = f"https://huggingface.co/{repo}/resolve/main/{fname}"
        for _ in range(5):
            try:
                _noredir.open(urllib.request.Request(url, headers=UA), timeout=60); _cdn[key] = url; break
            except urllib.error.HTTPError as e:
                loc = e.headers.get("Location")
                if e.code in (301, 302, 303, 307, 308) and loc:
                    if loc.startswith("/"): url = "https://huggingface.co" + loc; continue
                    _cdn[key] = loc; break
                raise
    return _cdn[key]
def get(repo, fname, start, end):
    for attempt in range(6):
        try:
            req = urllib.request.Request(cdn_url(repo, fname), headers={**UA, "Range": f"bytes={start}-{end}"})
            data = urllib.request.urlopen(req, timeout=300).read()
            assert len(data) == end - start + 1, (len(data), end - start + 1)
            return data
        except Exception as e:
            _cdn.pop((repo, fname), None); time.sleep(2 + 3 * attempt); err = e
    raise RuntimeError(f"{repo}/{fname} [{start}-{end}]: {err}")
def index(repo):
    return json.loads(urllib.request.urlopen(urllib.request.Request(
        f"https://huggingface.co/{repo}/resolve/main/model.safetensors.index.json", headers=UA), timeout=120).read())["weight_map"]
_hdr = {}
def header(repo, fname):
    if (repo, fname) not in _hdr:
        n = struct.unpack("<Q", get(repo, fname, 0, 7))[0]
        _hdr[(repo, fname)] = (json.loads(get(repo, fname, 8, 8 + n - 1)), 8 + n)
    return _hdr[(repo, fname)]

wm = index(repo)
layer_of = lambda k: int(m.group(1)) if (m := re.match(r"layers\.(\d+)\.", k)) else None
want = sorted(k for k in wm if layer_of(k) is not None and layer_of(k) < N_MAIN
              and ".ffn.experts." not in k and ".engram.embed." not in k)
files = sorted({wm[k] for k in want})
print(f"{repo}: {len(want)} non-routed main-layer tensors in {len(files)} shards", flush=True)
with cf.ThreadPoolExecutor(8) as ex:
    list(ex.map(lambda f: header(repo, f), files))
entries = []
for k in want:
    h, base = header(repo, wm[k]); e = h[k]; a, b = e["data_offsets"]
    entries.append((k, e["dtype"], e["shape"], wm[k], base + a, b - a))
total = sum(e[5] for e in entries)
print(f"{total/2**30:.2f} GiB to fetch", flush=True)

if ref:   # routed experts must be the reference's bytes
    rwm = index(ref); bad = 0; n = 0
    def chk(name):
        h1, b1 = header(repo, wm[name]); h2, b2 = header(ref, rwm[name])
        e1, e2 = h1[name], h2[name]
        if (e1["dtype"], e1["shape"]) != (e2["dtype"], e2["shape"]): return name, False
        size = e1["data_offsets"][1] - e1["data_offsets"][0]; off = (size // 3) // 4096 * 4096; ln = min(131072, size - off)
        return name, get(repo, wm[name], b1 + e1["data_offsets"][0] + off, b1 + e1["data_offsets"][0] + off + ln - 1) == \
                     get(ref, rwm[name], b2 + e2["data_offsets"][0] + off, b2 + e2["data_offsets"][0] + off + ln - 1)
    names = [f"layers.{L}.ffn.experts.{e}.{w}.weight" for L in range(N_MAIN) for e, w in ((7, "w2"), (191, "w2"), (300, "w1"), (300, "w3"))]
    names += [f"layers.{L}.ffn.experts.191.w2.scale" for L in range(N_MAIN)]
    with cf.ThreadPoolExecutor(8) as ex:
        for name, same in ex.map(chk, names):
            n += 1; bad += not same
            if not same: print("  routed expert differs from reference:", name, flush=True)
    print(f"routed-expert check vs {ref}: {n - bad}/{n} sampled tensors identical", flush=True)
    if bad: sys.exit(f"{repo} edits routed experts: not usable with an expert pack")

# write: 8-byte header length, JSON header, raw tensor bytes in order
meta, off = {"__metadata__": {"source": repo, "format": "pt"}}, 0
for k, dt, shape, _, _, size in entries:
    meta[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + size]}; off += size
hj = json.dumps(meta, separators=(",", ":")).encode(); hj += b" " * (-len(hj) % 8)
t0 = time.time(); done = 0
def fetch(e): return get(repo, e[3], e[4], e[4] + e[5] - 1) if e[5] else b""
with open(out + ".part", "wb") as f, cf.ThreadPoolExecutor(8) as ex:
    f.write(struct.pack("<Q", len(hj))); f.write(hj)
    for i, data in enumerate(ex.map(fetch, entries)):     # map keeps order
        f.write(data); done += len(data)
        if (i + 1) % 200 == 0 or i + 1 == len(entries):
            print(f"  {i+1}/{len(entries)} tensors, {done/2**30:.2f} GiB, {done/2**20/(time.time()-t0):.0f} MiB/s", flush=True)
import os; os.replace(out + ".part", out)
print("wrote", out, flush=True)
