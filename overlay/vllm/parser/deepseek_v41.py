# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 reasoning and spaced DSML tool calls."""

import functools
from dataclasses import replace

from vllm.parser.deepseek_v4 import (
    DeepSeekV4Parser,
    _dsml_arg_converter,
    _dsml_arg_value_extender,
    _param_patterns,
    deepseek_v4_config,
)
from vllm.parser.engine.parser_engine_config import ParserEngineConfig

DSML_TOOL_START = "<｜DSML｜ calls>"
DSML_TOOL_END = "</｜DSML｜ calls>"
DSML_INVOKE_PREFIX = '<｜DSML｜ invoke name="'
DSML_INVOKE_END = "</｜DSML｜ invoke>"
DSML_PARAM_START = "<｜DSML｜ parameter"
DSML_PARAM_CLOSE = "</｜DSML｜ parameter>"

# dsv41 parser tools: V4's ``tool_calls`` wrapper name with V4.1's spacing (vllm#62517). This engine takes one
# literal per terminal, so the variant is a second terminal with the transitions of the first.
DSML_TOOL_START_V4NAME = "<｜DSML｜ tool_calls>"
DSML_TOOL_END_V4NAME = "</｜DSML｜ tool_calls>"

_PARAM_RE, _PARTIAL_PARAM_RE = _param_patterns(DSML_PARAM_START, DSML_PARAM_CLOSE)


@functools.cache
def deepseek_v41_config(thinking: bool = False) -> ParserEngineConfig:
    config = deepseek_v4_config(thinking=thinking)
    terminals = config.terminals | {
        "TOOL_START": DSML_TOOL_START,
        "TOOL_END": DSML_TOOL_END,
        "INVOKE_PREFIX": DSML_INVOKE_PREFIX,
        "INVOKE_END": DSML_INVOKE_END,
        "PARAM_START": DSML_PARAM_START,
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


class DeepSeekV41Parser(DeepSeekV4Parser):
    parser_config = staticmethod(deepseek_v41_config)
