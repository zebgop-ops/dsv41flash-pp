# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import functools
import json
import uuid
from collections.abc import Callable
from typing import Any

import regex as re
import tokenizers
from transformers import TokenizersBackend

from vllm.entrypoints.chat_utils import ChatCompletionMessageParam

from .deepseek_v41_encoding import (
    IMAGE_PLACEHOLDER,
    REASONING_EFFORT_MAPPINGS,
    encode_messages,
    parse_tool_call_arguments,
)
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike


# dsv41 special tokens (vllm-project/vllm#68468): as in deepseek-recipe, every added token spelled in client
# text is plain text; images come from image parts. Escaped text is wrapped in per-call sentinels.
_ESCAPE_OPEN = "\ue000"
_ESCAPE_CLOSE = "\ue001"
# Message keys the encoder reads that no client may set.
_ENCODER_KEYS = ("content_blocks", "updated_tools", "wo_eos", "_tool_references")
# The only special tokens assistant content and reasoning may carry are the grounding tokens.
_ASSISTANT_SPECIAL_TOKENS = frozenset(
    {"<｜ref｜>", "<｜/ref｜>", "<｜box｜>", "<｜/box｜>", "<｜point｜>", "<｜/point｜>", "<｜polygon｜>", "<｜/polygon｜>"}
)


def _make_escape(added_tokens_re: "re.Pattern[str] | None", nonce: str) -> Callable[[Any], Any]:
    prefix = f"{_ESCAPE_OPEN}{nonce}:"

    def escape(text: Any) -> Any:
        if text is not None and not isinstance(text, str):
            raise ValueError(f"DeepSeek V4.1 expects text, got {type(text).__name__}")
        if added_tokens_re is None or text is None:
            return text
        return added_tokens_re.sub(lambda m: f"{prefix}{m.group(0)}{_ESCAPE_CLOSE}", text)

    return escape


def _escape_deep(value: Any, escape: Callable[[Any], Any]) -> Any:
    """Escape every key and string of a JSON-like value."""
    if isinstance(value, dict):
        return {_escape_deep(k, escape): _escape_deep(v, escape) for k, v in value.items()}
    if isinstance(value, list):
        return [_escape_deep(v, escape) for v in value]
    return escape(value) if isinstance(value, str) else value


def _compile_added_tokens_pattern(tokens: list[str]) -> "re.Pattern[str] | None":
    """Match the longest added token at each position using shared prefixes."""
    if not tokens:
        return None
    trie: dict[str, Any] = {}
    for token in tokens:
        node = trie
        for char in token:
            node = node.setdefault(char, {})
        node[""] = {}  # end of a token, even if the node has children

    def build(node: dict[str, Any]) -> str:
        branches = [re.escape(char) + build(child) for char, child in node.items() if char]
        if not branches:
            return ""
        if "" in node:
            return f"(?:{'|'.join(branches)})?"   # prefer a longer token before this prefix
        return branches[0] if len(branches) == 1 else f"(?:{'|'.join(branches)})"

    return re.compile(build(trie))


def _normalize_messages(
    messages: list[ChatCompletionMessageParam],
    escape: Callable[[Any], Any],
    escape_assistant: Callable[[Any], Any],
) -> list[dict[str, Any]]:
    result = [dict(message) for message in copy.deepcopy(messages)]
    for message in result:
        for key in _ENCODER_KEYS:
            message.pop(key, None)
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool", "latest_reminder"):
            raise ValueError(f"Invalid role: {role}")
        if "reasoning" in message:
            message["reasoning_content"] = message["reasoning"]
        # assistant text keeps the grounding tokens, as in deepseek-recipe
        text_escape = escape_assistant if role == "assistant" else escape
        if message.get("reasoning_content") is not None:
            message["reasoning_content"] = text_escape(message["reasoning_content"])
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for block in content:
                part_type = block.get("type")
                if part_type == "text":
                    parts.append(text_escape(block.get("text", "")))
                elif part_type in ("image_url", "input_image", "image_pil"):
                    parts.append(IMAGE_PLACEHOLDER)
                else:
                    raise ValueError(
                        "DeepSeek V4.1 supports text and image content only; "
                        f"got {part_type!r}"
                    )
            message["content"] = "\n\n".join(parts)
        elif content is not None:
            message["content"] = text_escape(content)
        # tool call names and arguments are plain text for every token; the same parsing as the encoder
        for tool_call in message.get("tool_calls") or []:
            function = tool_call.get("function") if isinstance(tool_call, dict) else None
            if isinstance(function, dict):
                function["name"] = escape(function.get("name"))
                function["arguments"] = _escape_deep(parse_tool_call_arguments(function.get("arguments")), escape)
    return result


def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wrap an HF tokenizer with the V4.1 prompt encoder."""
    wrapped = copy.copy(tokenizer)
    added_vocab = tokenizer.get_added_vocab()
    added_tokens_re = _compile_added_tokens_pattern(list(added_vocab))
    assistant_tokens_re = _compile_added_tokens_pattern(
        [t for t in added_vocab if t not in _ASSISTANT_SPECIAL_TOKENS]
    )

    @functools.cache
    def plain_tokenizer() -> tokenizers.Tokenizer:
        # the backend without the added vocabulary: reserved tokens in a text encode as the text they spell
        backend = getattr(tokenizer, "_tokenizer", None)
        if backend is None:
            raise RuntimeError("DeepSeek V4.1 needs a tokenizers-backed tokenizer to encode reserved tokens as text")
        spec = json.loads(backend.to_str())
        spec["added_tokens"] = []
        spec["truncation"] = None
        spec["padding"] = None
        return tokenizers.Tokenizer.from_str(json.dumps(spec))

    class _DeepseekV41Tokenizer(tokenizer.__class__):  # type: ignore
        def apply_chat_template(
            self,
            messages: list[ChatCompletionMessageParam],
            tools: list[dict[str, Any]] | None = None,
            **kwargs,
        ) -> str | list[int]:
            # The generic renderer's conversation has already flattened text
            # parts with '\n'. V4.1 encodes the original messages with '\n\n'.
            nonce = uuid.uuid4().hex  # dsv41 special tokens
            escape = _make_escape(added_tokens_re, nonce)
            conversation = _normalize_messages(messages, escape, _make_escape(assistant_tokens_re, nonce))
            if tools:
                system = next((m for m in conversation if m["role"] == "system"), None)
                if system is None:
                    system = {"role": "system", "content": ""}
                    conversation.insert(0, system)
                system["tools"] = copy.deepcopy(tools)
            # tool definitions and the response format schema are plain text
            for message in conversation:
                for key in ("tools", "response_format"):
                    if key in message:
                        message[key] = _escape_deep(message[key], escape)

            thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
            if "thinking" not in kwargs and "enable_thinking" not in kwargs:
                thinking = True
            effort = kwargs.get("reasoning_effort")
            if effort == "none":
                thinking = False
                effort = None
            if effort is None:
                effort = "high"
            if not (
                (type(effort) is int and 1 <= effort <= 100)
                or (isinstance(effort, str) and effort in REASONING_EFFORT_MAPPINGS)
            ):
                raise ValueError(
                    "DeepSeek V4.1 reasoning_effort must be minimal, low, medium, high, xhigh, max, "
                    "or an integer within [1, 100] in chat_template_kwargs"
                )

            prompt = encode_messages(
                conversation,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=kwargs.get("drop_thinking", True),
                reasoning_effort=effort,
            )
            tokenizer_kwargs = {
                key: kwargs[key]
                for key in ("truncation", "max_length")
                if key in kwargs
            }
            if nonce not in prompt:   # nothing was escaped: the usual path
                if not kwargs.get("tokenize", True):
                    return prompt
                return self.encode(prompt, add_special_tokens=False, **tokenizer_kwargs)

            # Escaped text is present. Returning a string here (tokenize=False) would let the engine tokenize it
            # again and turn the escaped tokens special, so token ids are returned either way.
            sentinel_re = re.compile(f"{_ESCAPE_OPEN}{nonce}:(.*?){_ESCAPE_CLOSE}", re.DOTALL)
            assert added_tokens_re is not None
            regions: list[str] = []
            special_ids: list[int] = []
            run: list[str] = []
            for index, part in enumerate(sentinel_re.split(prompt)):
                if index % 2:              # an escaped token: text
                    run.append(part)
                    continue
                pos = 0                    # template text: its added tokens are the real control tokens
                for m in added_tokens_re.finditer(part):
                    if m.end() == m.start():
                        continue
                    run.append(part[pos : m.start()])
                    regions.append("".join(run))
                    run.clear()
                    special_ids.append(added_vocab[m.group(0)])
                    pos = m.end()
                run.append(part[pos:])
            regions.append("".join(run))
            plain = plain_tokenizer()
            batch = getattr(plain, "encode_batch_fast", plain.encode_batch)
            encodings = batch(regions, add_special_tokens=False)
            ids: list[int] = []
            for encoding, special_id in zip(encodings, special_ids):
                ids.extend(encoding.ids)
                ids.append(special_id)
            ids.extend(encodings[-1].ids)
            max_length = tokenizer_kwargs.get("max_length")
            if tokenizer_kwargs.get("truncation") and max_length is not None:
                if getattr(self, "truncation_side", "right") == "left":
                    ids = ids[max(len(ids) - max_length, 0) :]
                else:
                    ids = ids[:max_length]
            return ids

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(""))

        def get_added_vocab(self) -> dict[str, int]:
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v41_tokenizer, (tokenizer,)

    _DeepseekV41Tokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"
    wrapped.__class__ = _DeepseekV41Tokenizer
    return wrapped


class DeepseekV41Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:
        tokenizer = TokenizersBackend.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v41_tokenizer(tokenizer))
