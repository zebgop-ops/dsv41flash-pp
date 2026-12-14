#!/usr/bin/env python3
"""DeepSeek V4 / V4.1 tool-call parser fixes back-ported to the 0909 image's parser engine.

  * vllm#58780 (+ the engine hook of #61253): a long string argument streamed as ONE fragment when its closing tag
    arrived (the engine only reconverts on deltas containing '>'), i.e. minutes of silence while the model writes a
    file through a tool. An `arg_value_extender` now streams every delta of an open string="true" value as escaped
    JSON text without reconverting; an unfinished next parameter tag is held back.
  * a parameter without the `string` attribute was dropped (tool call with missing arguments); it is now treated like
    string="false" (JSON, else the literal text), as upstream does.
  * vllm#62517: `<｜DSML｜ tool_calls>` (V4's wrapper name with V4.1's spacing) opens a tool block instead of leaking
    into `content`.
  * upstream transitions: an invoke without the wrapper opener is still a tool call; text after the tool block is
    dropped (a tool call ends the turn) and a second block in the same turn is parsed.
Not ported: #73288 / #73873 (open upstream; malformed singular openers, orphan markup).
usage: <parser/engine/parser_engine_config.py> <parser/engine/parser_engine.py> <parser/deepseek_v4.py> <parser/deepseek_v41.py>"""
import sys

def sub(s, old, new, n=1):
    assert s.count(old) == n, (s.count(old), old[:90])
    return s.replace(old, new)

cfg_p, eng_p, v4_p, v41_p = sys.argv[1:5]
MARK = "dsv41 parser tools"

# ------------------------------------------------------------------ engine config: the hook
s = open(cfg_p).read()
if MARK in s:
    print("already patched", cfg_p)
else:
    s = sub(s, '''from vllm.parser.engine.events import EventType
''', '''from vllm.parser.engine.events import EventType

# dsv41 parser tools: maps a raw argument delta to the JSON text it appends to the open trailing value, or
# returns None when the delta may change anything else.
ArgValueExtender = Callable[[str], "str | None"]
''')
    s = sub(s, '''    arg_structural_chars: frozenset[str] | None = None
''', '''    arg_structural_chars: frozenset[str] | None = None

    # Called with the raw argument text when its converted JSON ends in an open value; returns an extender for
    # that value, or None. Streaming skips ``arg_converter`` for every delta the extender accepts.
    arg_value_extender: Callable[[str], "ArgValueExtender | None"] | None = None
''')
    open(cfg_p, "w").write(s); print("patched", cfg_p)

# ------------------------------------------------------------------ engine: use the hook
s = open(eng_p).read()
if MARK in s:
    print("already patched", eng_p)
else:
    s = sub(s, '''        "string_keys",
        "streamed_json",
    )
''', '''        "string_keys",
        "streamed_json",
        "extend_open_value",   # dsv41 parser tools
        "open_value_streams",
    )
''')
    s = sub(s, '''        self.string_keys: set[str] | None = None
        self.streamed_json: str = ""
''', '''        self.string_keys: set[str] | None = None
        self.streamed_json: str = ""
        self.extend_open_value = None
        self.open_value_streams: bool = False
''')
    s = sub(s, '''        self._arg_structural_chars = parser_engine_config.arg_structural_chars
''', '''        self._arg_structural_chars = parser_engine_config.arg_structural_chars
        self._arg_value_extender = parser_engine_config.arg_value_extender
''')
    # _safe_arg_prefix also reports whether the prefix ends inside a streamed trailing string value
    s = sub(s, '''    def _safe_arg_prefix(json_str: str, string_keys: set[str] | None = None) -> str:
''', '''    def _safe_arg_prefix(
        json_str: str, string_keys: set[str] | None = None
    ) -> tuple[str, bool]:
''')
    s = sub(s, '''        their unterminated content instead of buffering long arguments until
        the closing tag arrives.
        """
''', '''        their unterminated content instead of buffering long arguments until
        the closing tag arrives.

        Also returns whether the prefix ends inside that streamed trailing
        string value.
        """
''')
    s = sub(s, '''        if last_colon < 0:
            return ""
        end = last_colon + 1
        while end < len(json_str) and json_str[end] in (" ", "\\t", "\\n", "\\r"):
            end += 1
        if end >= len(json_str) or json_str[end] != '"':
            return json_str[:end]
        if string_keys is not None and last_key not in string_keys:
            return json_str[:end]
''', '''        if last_colon < 0:
            return "", False
        end = last_colon + 1
        while end < len(json_str) and json_str[end] in (" ", "\\t", "\\n", "\\r"):
            end += 1
        if end >= len(json_str) or json_str[end] != '"':
            return json_str[:end], False
        if string_keys is not None and last_key not in string_keys:
            return json_str[:end], False
''')
    s = sub(s, '''            if c == '"':
                return json_str[:i]
        return json_str

    @staticmethod
    def _streamable_string_keys(''', '''            if c == '"':
                return json_str[:i], True
        return json_str, True

    @staticmethod
    def _streamable_string_keys(''')
    s = sub(s, '''        structural = self._arg_structural_chars
        if structural is not None and structural.isdisjoint(raw_delta):
            return None

        slot = self._tool_slots[idx]
        try:
            current_json = converter(slot.args, True)
''', '''        slot = self._tool_slots[idx]
        if slot.extend_open_value is not None:
            # dsv41 parser tools: this delta only extends the open trailing value -> no reconversion
            diff = slot.extend_open_value(raw_delta)
            if diff is not None:
                if not diff or not slot.open_value_streams:
                    return None
                slot.streamed_json += diff
                return diff
            slot.extend_open_value = None   # a parameter tag arrived: convert below whatever the delta holds
        else:
            structural = self._arg_structural_chars
            if structural is not None and structural.isdisjoint(raw_delta):
                return None

        try:
            current_json = converter(slot.args, True)
''')
    s = sub(s, '''        prev = slot.streamed_json
        safe_json = self._safe_arg_prefix(current_json, slot.string_keys)

        if not safe_json or safe_json == prev:
            return None

        if prev:
            if not safe_json.startswith(prev):
                return None
            diff = safe_json[len(prev) :]
        else:
            diff = safe_json

        if diff:
            slot.streamed_json = safe_json
            return diff
        return None
''', '''        prev = slot.streamed_json
        safe_json, value_streams = self._safe_arg_prefix(current_json, slot.string_keys)

        if not safe_json:
            return None
        if prev and not safe_json.startswith(prev):
            return None

        slot.streamed_json = safe_json
        if self._arg_value_extender is not None:
            # deltas that only extend the open value skip the conversion above
            slot.extend_open_value = self._arg_value_extender(slot.args)
            slot.open_value_streams = value_streams
        return safe_json[len(prev) :] or None
''')
    open(eng_p, "w").write(s); print("patched", eng_p)

# ------------------------------------------------------------------ V4 parser: patterns, converter, extender
s = open(v4_p).read()
if MARK in s:
    print("already patched", v4_p)
else:
    a = s.index("_ESCAPED_DSML = re.escape(_DSML)"); b = s.index("def _unwrap_wrapper_args(")
    s = s[:a] + '''# dsv41 parser tools (vllm#58780 and follow-ups)
def _param_patterns(param_start: str, param_close: str) -> tuple[re.Pattern, re.Pattern]:
    """Complete and trailing-partial parameter regexes for one DSML dialect.

    The `string` attribute is optional: the model sometimes omits it, and dropping such a parameter hands the
    client a tool call with no arguments. The trailing-partial regex captures the open value up to the end of
    the text; `_match_open_param` holds back an unfinished next parameter tag.
    """
    start, close = re.escape(param_start), re.escape(param_close)
    head = rf'{start}\\s+name="([^"]+)"(?:\\s+string="([^"]*)")?\\s*>'
    return (
        re.compile(rf"{head}(.*?)(?:{close}|(?={start}\\s+name=))", re.DOTALL),
        re.compile(rf"{head}(.*)\\Z", re.DOTALL),
    )


_PARAM_RE, _PARTIAL_PARAM_RE = _param_patterns(DSML_PARAM_START, DSML_PARAM_CLOSE)


def _match_open_param(raw_args: str, pos: int, partial_param_re: re.Pattern, param_start: str):
    """(name, is_str, value, held_back) for the trailing open parameter, or None.

    An unfinished next parameter tag (`param_start` with no `>` after it) is cut from the value;
    `held_back` reports whether that happened.
    """
    pm = partial_param_re.search(raw_args, pos)
    if pm is None:
        return None
    value = pm.group(3)
    cut = value.find(param_start, value.rfind(">") + 1)
    if cut >= 0:
        return pm.group(1), pm.group(2), value[:cut], True
    return pm.group(1), pm.group(2), value, False


def _dsml_arg_converter(
    raw_args: str,
    partial: bool,
    *,
    param_re: re.Pattern = _PARAM_RE,
    partial_param_re: re.Pattern = _PARTIAL_PARAM_RE,
    param_start: str = DSML_PARAM_START,
) -> str:
    params: dict[str, object] = {}

    last_end = 0
    # A missing ``string`` attribute is treated like ``string="false"``: try JSON, fall back to the text.
    for m in param_re.finditer(raw_args):
        name, is_str, value = m.group(1), m.group(2), m.group(3)
        if is_str == "true":
            params[name] = value
        else:
            try:
                params[name] = json.loads(value)
            except (json.JSONDecodeError, ValueError):
                params[name] = value
        last_end = m.end()

    if partial:
        open_param = _match_open_param(raw_args, last_end, partial_param_re, param_start)
        if open_param:
            name, is_str, value, _ = open_param
            if is_str == "true":
                params[name] = value
            else:
                with contextlib.suppress(json.JSONDecodeError, ValueError):
                    params[name] = json.loads(value)

    return json.dumps(params, ensure_ascii=False)


_JSON_VALUE_START = frozenset('{["-0123456789tfnNI')


def _cannot_start_json(value: str) -> bool:
    stripped = value.lstrip(" \\t\\r\\n")
    return bool(stripped) and stripped[0] not in _JSON_VALUE_START


def _dsml_arg_value_extender(
    raw_args: str,
    *,
    param_re: re.Pattern = _PARAM_RE,
    partial_param_re: re.Pattern = _PARTIAL_PARAM_RE,
    param_start: str = DSML_PARAM_START,
    param_close: str = DSML_PARAM_CLOSE,
):
    # ``arg_structural_chars`` skips every delta without ``>``, so a long string value would wait for its
    # closing tag. Extend the open trailing value instead. A non-string value that cannot start JSON never
    # parses, so the converter already drops it until its tag closes: extend it with no output. The lexer can
    # flush a held partial tag as text, so keep a tail to catch a tag split across deltas.
    names = set()
    last_end = 0
    for m in param_re.finditer(raw_args):
        names.add(m.group(1))
        last_end = m.end()
    open_param = _match_open_param(raw_args, last_end, partial_param_re, param_start)
    if open_param is None:
        return None
    name, is_str, value, held_back = open_param
    if name in names or held_back:
        return None
    streams = is_str == "true"
    if not streams and not _cannot_start_json(value):
        return None

    keep = max(len(param_start), len(param_close)) - 1
    tail = raw_args[-keep:]

    def extend(delta: str):
        nonlocal tail
        text = tail + delta
        if param_start in text or param_close in text:
            return None
        tail = text[-keep:]
        if not streams:
            return ""
        return json.dumps(delta, ensure_ascii=False)[1:-1]

    return extend


''' + s[b:]
    s = sub(s, '''            (ParserState.TOOL_PREAMBLE, "INVOKE_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
''', '''            (ParserState.TOOL_PREAMBLE, "INVOKE_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
            # an invoke without the wrapper opener is still a tool call
            (ParserState.CONTENT, "INVOKE_PREFIX"): Transition(
                ParserState.TOOL_NAME,
                (EventType.TOOL_CALL_START,),
            ),
''')
    s = sub(s, '''            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (EventType.TOOL_CALL_END,),
            ),
''', '''            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (EventType.TOOL_CALL_END,),
            ),
''')
    s = sub(s, '''            (ParserState.TOOL_BETWEEN, "TOOL_END"): Transition(
                ParserState.CONTENT,
                (),
            ),
''', '''            # A tool call ends the turn: stay in TOOL_BETWEEN so any text after the block is dropped.
            (ParserState.TOOL_BETWEEN, "TOOL_END"): Transition(
                ParserState.TOOL_BETWEEN,
                (),
            ),
            (ParserState.TOOL_BETWEEN, "TOOL_START"): Transition(
                ParserState.TOOL_PREAMBLE,
                (),
            ),
''')
    s = sub(s, '''        arg_converter=_dsml_arg_converter,
        arg_structural_chars=frozenset(">"),
''', '''        arg_converter=_dsml_arg_converter,
        arg_structural_chars=frozenset(">"),
        arg_value_extender=_dsml_arg_value_extender,
''')
    open(v4_p, "w").write(s); print("patched", v4_p)

# ------------------------------------------------------------------ V4.1 parser: spaced dialect
s = open(v41_p).read()
if MARK in s:
    print("already patched", v41_p)
else:
    s = sub(s, '''import regex as re

from vllm.parser.deepseek_v4 import (
    DeepSeekV4Parser,
    _dsml_arg_converter,
    deepseek_v4_config,
)
''', '''from vllm.parser.deepseek_v4 import (
    DeepSeekV4Parser,
    _dsml_arg_converter,
    _dsml_arg_value_extender,
    _param_patterns,
    deepseek_v4_config,
)
''')
    a = s.index("_PARAM_RE = re.compile("); b = s.index("@functools.cache")
    s = s[:a] + '''# dsv41 parser tools: V4's ``tool_calls`` wrapper name with V4.1's spacing (vllm#62517). This engine takes one
# literal per terminal, so the variant is a second terminal with the transitions of the first.
DSML_TOOL_START_V4NAME = "<｜DSML｜ tool_calls>"
DSML_TOOL_END_V4NAME = "</｜DSML｜ tool_calls>"

_PARAM_RE, _PARTIAL_PARAM_RE = _param_patterns(DSML_PARAM_START, DSML_PARAM_CLOSE)


''' + s[b:]
    s = sub(s, '''        "PARAM_START": DSML_PARAM_START,
        "PARAM_CLOSE": DSML_PARAM_CLOSE,
    }
    return replace(
        config,
        name="deepseek_v41",
        terminals=terminals,
        token_id_terminals={key: terminals[key] for key in config.token_id_terminals},
        arg_converter=functools.partial(
            _dsml_arg_converter,
            param_re=_PARAM_RE,
            partial_param_re=_PARTIAL_PARAM_RE,
        ),
    )
''', '''        "PARAM_START": DSML_PARAM_START,
        "PARAM_CLOSE": DSML_PARAM_CLOSE,
        "TOOL_START_V4NAME": DSML_TOOL_START_V4NAME,
        "TOOL_END_V4NAME": DSML_TOOL_END_V4NAME,
    }
    transitions = dict(config.transitions)
    for (state, terminal), transition in config.transitions.items():
        if terminal in ("TOOL_START", "TOOL_END"):
            transitions[(state, terminal + "_V4NAME")] = transition
    return replace(
        config,
        name="deepseek_v41",
        terminals=terminals,
        transitions=transitions,
        token_id_terminals={key: terminals[key] for key in config.token_id_terminals},
        arg_converter=functools.partial(
            _dsml_arg_converter,
            param_re=_PARAM_RE,
            partial_param_re=_PARTIAL_PARAM_RE,
            param_start=DSML_PARAM_START,
        ),
        arg_value_extender=functools.partial(
            _dsml_arg_value_extender,
            param_re=_PARAM_RE,
            partial_param_re=_PARTIAL_PARAM_RE,
            param_start=DSML_PARAM_START,
            param_close=DSML_PARAM_CLOSE,
        ),
    )
''')
    open(v41_p, "w").write(s); print("patched", v41_p)
