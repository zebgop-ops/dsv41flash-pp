#!/usr/bin/env python3
"""Multimodal smoke test: generated PNGs through /v1/chat/completions, each case with a hard timeout.
Case 3 (two large images with no text between them) hung forever before overlay/patch_mm_free.py.
usage: mmtest.py [url] [model]          exit code = number of failed cases"""
import base64, json, struct, sys, time, urllib.request, zlib

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8008"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "DSv41Flash1017EXL3"

def png(w, h, seed):
    rows = b"".join(b"\x00" + bytes(v for x in range(w) for v in ((x*7+seed) % 256, (y*5+seed) % 256, (seed*37) % 256)) for y in range(h))
    def chunk(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 1)) + chunk(b"IEND", b""))

def request(images, gap, timeout=60):
    content = []
    for i, (w, h) in enumerate(images):
        if i and gap:
            content.append({"type": "text", "text": gap})
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png(w, h, i)).decode()}})
    content.append({"type": "text", "text": "Describe the colors in these images in one sentence."})
    body = {"model": MODEL, "max_tokens": 40, "temperature": 0, "messages": [{"role": "user", "content": content}],
            "chat_template_kwargs": {"thinking": False}}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        r = json.load(urllib.request.urlopen(req, timeout=timeout))
        return True, time.time() - t0, r["usage"]["prompt_tokens"], (r["choices"][0]["message"].get("content") or "")[:60]
    except Exception as e:
        return False, time.time() - t0, 0, f"{type(e).__name__}: {e}"[:80]

GAP = "Here is the first screenshot, taken before the change. The next one was taken afterwards."
CASES = [("one large image", [(4000, 3000)], ""),
         ("two small images, adjacent", [(64, 64), (64, 64)], ""),
         ("two large images, adjacent", [(4000, 3000), (4000, 3000)], ""),
         ("three large images, adjacent", [(4000, 3000), (4000, 3000), (4000, 3000)], ""),
         ("two large images, text between", [(4000, 3000), (4000, 3000)], GAP)]
failed = 0
for name, images, gap in CASES:
    ok, dt, ptok, text = request(images, gap)
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name:34s} {dt:5.1f}s  {ptok:5d} prompt tokens  {text!r}", flush=True)
print(f"{len(CASES) - failed}/{len(CASES)} passed")
sys.exit(failed)
