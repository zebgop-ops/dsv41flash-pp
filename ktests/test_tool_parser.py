"""DeepSeek V4.1 tool-call parser checks (overlay/patch_parser_tools.py). Run in the serving image on CPU, once
without the overlay parser files (old behaviour) and once with them mounted; prints one line per check.
usage: test_tool_parser.py <tokenizer dir>"""
import json, sys
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.deepseek_v41 import DeepSeekV41Parser
from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer

tok = DeepseekV41Tokenizer.from_pretrained(sys.argv[1])
TOOLS = [{"type": "function", "function": {"name": "write_file", "description": "w", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "mode": {"type": "integer"}}, "required": ["path", "content"]}}},
         {"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
REQ = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}], tools=TOOLS)
KW = {"thinking": False}

def new_parser():
    return DeepSeekV41Parser(tok, REQ.tools, chat_template_kwargs=KW)

def nonstream(text):
    r, c, calls = new_parser().parse(text, REQ, enable_auto_tools=True)
    return c, [(f.name, f.arguments) for f in (calls or [])]

def stream(text, n):
    """Feed the text in n-character chunks; returns content, calls [(name, args)], number of argument deltas."""
    p = new_parser(); p.initialize_streaming()
    content, calls, n_arg = "", {}, 0
    def take(d):
        nonlocal content, n_arg
        if d is None: return
        content += d.content or ""
        for tc in d.tool_calls or []:
            slot = calls.setdefault(tc.index, ["", ""])
            if tc.function and tc.function.name: slot[0] += tc.function.name
            if tc.function and tc.function.arguments: slot[1] += tc.function.arguments; n_arg += 1
    for i in range(0, len(text), n):
        take(p.parse_delta(text[i:i + n], [], REQ, finished=False))
    take(p.finish_streaming())
    return content, [tuple(calls[k]) for k in sorted(calls)], n_arg

P, C = "<｜DSML｜ parameter", "</｜DSML｜ parameter>"
def block(inner, opener="<｜DSML｜ calls>", closer="</｜DSML｜ calls>"):
    return f"\n\n{opener}\n{inner}\n{closer}"
def invoke(name, params):
    return f'<｜DSML｜ invoke name="{name}">\n' + "\n".join(params) + "\n</｜DSML｜ invoke>"
body = "".join(f"def f{i}(x):\n    return x * {i}  # plain line without the closing bracket char\n" for i in range(120))
long_call = block(invoke("write_file", [f'{P} name="path" string="true">primes.py{C}', f'{P} name="content" string="true">{body}{C}', f'{P} name="mode" string="false">420{C}']))
want = {"path": "primes.py", "content": body, "mode": 420}

results = []
def check(name, ok, detail=""):
    results.append(ok); print(("PASS " if ok else "FAIL ") + name + ("  | " + detail if detail else ""), flush=True)

c, calls = nonstream(long_call)
check("non-streaming: long call parsed", len(calls) == 1 and json.loads(calls[0][1]) == want and not (c or "").strip())
for n in (1, 7, 32, 4096):
    c, calls, n_arg = stream(long_call, n)
    ok = len(calls) == 1 and calls[0][0] == "write_file" and json.loads(calls[0][1] or "{}") == want and not c.strip()
    check(f"streaming in {n}-char chunks: exact round trip", ok, f"{n_arg} argument deltas")
c, calls, n_arg = stream(long_call, 32)
check("a long string argument streams incrementally (many deltas)", n_arg > 50, f"{n_arg} argument deltas for {len(body)} chars")
# markup inside a string value, and a '>' heavy value
tricky = "if a > b: print('</div>')\n<b>x</b> <｜DSML｜ not a tag\n" * 20
t_call = block(invoke("write_file", [f'{P} name="path" string="true">a.html{C}', f'{P} name="content" string="true">{tricky}{C}']))
for n in (1, 5, 64):
    c, calls, _ = stream(t_call, n)
    check(f"value with markup, {n}-char chunks", len(calls) == 1 and json.loads(calls[0][1] or "{}") == {"path": "a.html", "content": tricky})
# parameter without the string attribute
c, calls = nonstream(block(invoke("get_weather", [f'{P} name="city">Paris{C}'])))
check("parameter without a string attribute is kept", len(calls) == 1 and json.loads(calls[0][1]) == {"city": "Paris"}, str(calls)[:80])
# non-string argument is withheld until its tag closes, then exact
c, calls, _ = stream(block(invoke("write_file", [f'{P} name="mode" string="false">420{C}', f'{P} name="path" string="true">x{C}', f'{P} name="content" string="true">y{C}'])), 3)
check("non-string argument exact", len(calls) == 1 and json.loads(calls[0][1] or "{}") == {"mode": 420, "path": "x", "content": "y"})
# parallel calls
par = block(invoke("get_weather", [f'{P} name="city" string="true">Paris{C}']) + "\n" + invoke("get_weather", [f'{P} name="city" string="true">Tokyo{C}']))
c, calls, _ = stream(par, 4); c2, calls2 = nonstream(par)
check("two parallel calls, streaming and not", [json.loads(a) for _, a in calls] == [{"city": "Paris"}, {"city": "Tokyo"}] == [json.loads(a) for _, a in calls2])
# V4 wrapper name with V4.1 spacing
v4 = block(invoke("get_weather", [f'{P} name="city" string="true">Lima{C}']), "<｜DSML｜ tool_calls>", "</｜DSML｜ tool_calls>")
c, calls = nonstream(v4); cs, calls_s, _ = stream(v4, 3)
check("'<｜DSML｜ tool_calls>' opener: call parsed, nothing leaks into content", len(calls) == 1 == len(calls_s) and "DSML" not in (c or "") and "DSML" not in cs, f"content {c!r:.50}")
# invoke without the wrapper
bare = "\n\n" + invoke("get_weather", [f'{P} name="city" string="true">Oslo{C}'])
c, calls = nonstream(bare)
check("invoke without the wrapper opener is a tool call", len(calls) == 1 and "DSML" not in (c or ""), f"calls {calls!r:.60} content {c!r:.40}")
# ordinary answer untouched
c, calls = nonstream("The answer is 391. Note that 3 > 2 and <b>bold</b>.")
check("plain answer untouched", c == "The answer is 391. Note that 3 > 2 and <b>bold</b>." and not calls)
# text before the tool block is kept
c, calls, _ = stream("Let me check." + par, 6)
check("text before a tool block is kept", c.strip() == "Let me check." and len(calls) == 2, repr(c)[:40])
print(f"{sum(results)}/{len(results)} passed"); sys.exit(len(results) - sum(results))
