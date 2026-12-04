#!/usr/bin/env python3
"""LFM3 ChatML + Tool-Use prompt renderer and output parser (stdlib only)."""

from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

# Exact special token IDs from LiquidAI/LFM3-1.7B tokenizer.json
TOK_BOS = 124894             # <|startoftext|>
TOK_EOS = 124895             # <|endoftext|>
TOK_IM_START = 124899        # <|im_start|>
TOK_IM_END = 124900          # <|im_end|>
TOK_THINK = 124901           # <think>
TOK_THINK_END = 124902       # </think>
TOK_TOOLS_START = 125017     # <tools>
TOK_TOOLS_END = 125018       # </tools>
TOK_TOOL_CALL_START = 125019 # <tool_call>
TOK_TOOL_CALL_END = 125020   # </tool_call>
TOK_TOOL_RESP_START = 125025 # <tool_response>
TOK_TOOL_RESP_END = 125026   # </tool_response>

SEG_TOKEN = 0
SEG_TEXT = 1
MAX_TEXT_CHUNK_BYTES = 1024

_RE_THINK_BLOCK = re.compile(r"<think>\n?(.*?)</think>\s*", re.DOTALL)
# Require explicit closing </function></tool_call> and disallow crossing another <tool_call>
_RE_TOOL_CALL_BLOCK = re.compile(
    r"<tool_call>\s*<function=([^>\n]+)>\s*((?:(?!</?tool_call>).)*?)</function>\s*</tool_call>",
    re.DOTALL,
)
_RE_PARAM = re.compile(
    r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>(?=\s*(?:<parameter=|\Z))",
    re.DOTALL,
)
_RE_LFM2_CALL = re.compile(
    r"<\|tool_call_start\|>\s*(.*?)\s*<\|tool_call_end\|>",
    re.DOTALL,
)
_ALLOWED_JSON_CALL_KEYS = frozenset({"name", "tool", "arguments", "args", "id", "type"})


@dataclass
class ParsedOutput:
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _extract_text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                itype = item.get("type")
                if itype in ("text", "input_text", "output_text") and "text" in item:
                    if item["text"] is not None:
                        parts.append(str(item["text"]))
                elif "content" in item and isinstance(item["content"], str):
                    parts.append(item["content"])
        return "\n".join(p for p in parts if p)
    return str(content)


def _normalize_tool_schema(tool: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(tool, dict):
        return None
    fn = tool.get("function") if tool.get("type") == "function" else tool
    if not isinstance(fn, dict):
        return None
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    out: dict[str, Any] = {"name": name.strip()}
    desc = fn.get("description")
    if isinstance(desc, str) and desc:
        out["description"] = desc
    params = fn.get("parameters")
    if isinstance(params, dict):
        out["parameters"] = params
    return out


def normalize_tools(tools: Any) -> list[dict[str, Any]]:
    if not isinstance(tools, list):
        return []
    result: list[dict[str, Any]] = []
    for t in tools:
        norm = _normalize_tool_schema(t)
        if norm is not None:
            result.append(norm)
    return result


def _chunk_utf8_text(text: str, max_bytes: int = MAX_TEXT_CHUNK_BYTES) -> list[bytes]:
    if not text:
        return []
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return [raw]

    chunks: list[bytes] = []
    start = 0
    n = len(raw)
    while start < n:
        end = min(start + max_bytes, n)
        if end < n:
            split_at = -1
            for sep in (b"\n", b" "):
                idx = raw.rfind(sep, start + max_bytes // 2, end)
                if idx != -1:
                    split_at = idx + 1
                    break
            if split_at != -1:
                end = split_at
            else:
                while end > start and (raw[end] & 0xC0) == 0x80:
                    end -= 1
                if end == start:
                    end = min(start + 4, n)
        chunks.append(raw[start:end])
        start = end
    return chunks


def _append_text(segments: list[tuple[int, Any]], text: str) -> None:
    for chunk in _chunk_utf8_text(text):
        segments.append((SEG_TEXT, chunk))


def _append_tok(segments: list[tuple[int, Any]], tok_id: int) -> None:
    segments.append((SEG_TOKEN, tok_id))


def _append_tool_call_segments(
    segments: list[tuple[int, Any]], tool_calls: list[dict[str, Any]]
) -> None:
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        raw_name = fn.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue
        name = raw_name.strip()

        args = fn.get("arguments", {})
        if isinstance(args, str):
            if not args.strip():
                args = {}
            else:
                try:
                    args = json.loads(args)
                except Exception:
                    args = {"raw": args}
        if not isinstance(args, dict):
            args = {}

        _append_tok(segments, TOK_TOOL_CALL_START)
        lines = [f"\n<function={name}>"]
        for k, v in args.items():
            if isinstance(v, (dict, list)):
                val_str = json.dumps(v, ensure_ascii=False)
            elif isinstance(v, bool):
                val_str = "true" if v else "false"
            elif v is None:
                val_str = "null"
            else:
                val_str = str(v)
            lines.append(f"<parameter={k}>\n{val_str}\n</parameter>")
        lines.append("</function>\n")
        _append_text(segments, "\n".join(lines))
        _append_tok(segments, TOK_TOOL_CALL_END)


def build_prompt_segments_with_hint(
    messages: list[dict[str, Any]],
    tools: Any = None,
    tool_choice: Any = None,
    enable_thinking: bool = True,
) -> tuple[list[tuple[int, Any]], int]:
    """Build LFM3 ChatML segments and return (segments, sys_prefix_hint_segs)."""
    norm_tools = normalize_tools(tools)
    extra_sys_note = ""

    if tool_choice == "none":
        norm_tools = []
    elif tool_choice == "required" and norm_tools:
        extra_sys_note = (
            "You must call one of the available tools using <tool_call> format."
        )
    elif isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        fn_obj = tool_choice.get("function")
        req_name = (
            fn_obj.get("name").strip()
            if isinstance(fn_obj, dict) and isinstance(fn_obj.get("name"), str)
            else ""
        )
        if req_name:
            filtered = [t for t in norm_tools if t["name"] == req_name]
            if filtered:
                norm_tools = filtered
            extra_sys_note = (
                f"You must call the `{req_name}` tool using <tool_call> format."
            )

    sys_parts: list[str] = []
    conv_msgs: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "user")).strip().lower()
        if role in ("system", "developer"):
            txt = _extract_text_content(m.get("content"))
            if txt.strip():
                sys_parts.append(txt.strip())
        else:
            conv_msgs.append(m)

    if extra_sys_note:
        sys_parts.append(extra_sys_note)

    last_user_idx = -1
    for idx, m in enumerate(conv_msgs):
        if str(m.get("role", "")).strip().lower() == "user":
            last_user_idx = idx

    segments: list[tuple[int, Any]] = []
    _append_tok(segments, TOK_BOS)
    sys_hint_segs = 0

    if sys_parts or norm_tools:
        _append_tok(segments, TOK_IM_START)
        _append_text(segments, "system\n")
        if sys_parts:
            _append_text(segments, "\n\n".join(sys_parts))
        if norm_tools:
            if sys_parts:
                _append_text(segments, "\n")
            _append_tok(segments, TOK_TOOLS_START)
            tool_lines = "\n".join(
                json.dumps(t, ensure_ascii=False, separators=(",", ":"))
                for t in norm_tools
            )
            _append_text(segments, f"\n{tool_lines}\n")
            _append_tok(segments, TOK_TOOLS_END)
        _append_tok(segments, TOK_IM_END)
        _append_text(segments, "\n")
        sys_hint_segs = len(segments)

    for idx, m in enumerate(conv_msgs):
        role = str(m.get("role", "user")).strip().lower()
        content = _extract_text_content(m.get("content"))

        if role == "tool":
            _append_tok(segments, TOK_IM_START)
            _append_text(segments, "tool\n")
            _append_tok(segments, TOK_TOOL_RESP_START)
            _append_text(segments, f"\n{content}\n")
            _append_tok(segments, TOK_TOOL_RESP_END)
            _append_tok(segments, TOK_IM_END)
            _append_text(segments, "\n")
        elif role == "assistant":
            _append_tok(segments, TOK_IM_START)
            _append_text(segments, "assistant\n")
            reasoning = m.get("reasoning_content") or m.get("reasoning")
            if idx > last_user_idx and isinstance(reasoning, str) and reasoning.strip():
                _append_tok(segments, TOK_THINK)
                _append_text(segments, reasoning.strip())
                _append_tok(segments, TOK_THINK_END)
                if content or m.get("tool_calls"):
                    _append_text(segments, "\n")
            clean_content = (
                _RE_THINK_BLOCK.sub("", content).strip()
                if idx <= last_user_idx
                else content
            )
            if clean_content:
                _append_text(segments, clean_content)
            tcs = m.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                if clean_content:
                    _append_text(segments, "\n")
                _append_tool_call_segments(segments, tcs)
            _append_tok(segments, TOK_IM_END)
            _append_text(segments, "\n")
        else:
            _append_tok(segments, TOK_IM_START)
            _append_text(segments, "user\n")
            if content:
                _append_text(segments, content)
            _append_tok(segments, TOK_IM_END)
            _append_text(segments, "\n")

    _append_tok(segments, TOK_IM_START)
    _append_text(segments, "assistant\n")
    if not enable_thinking:
        _append_tok(segments, TOK_THINK)
        _append_tok(segments, TOK_THINK_END)
        _append_text(segments, "\n")

    return segments, sys_hint_segs


def build_prompt_segments(
    messages: list[dict[str, Any]],
    tools: Any = None,
    tool_choice: Any = None,
    enable_thinking: bool = True,
) -> list[tuple[int, Any]]:
    segs, _ = build_prompt_segments_with_hint(
        messages, tools=tools, tool_choice=tool_choice, enable_thinking=enable_thinking
    )
    return segs



def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite JSON float not allowed: {token}")
    return val


def _strict_json_loads(raw: str) -> Any:
    return json.loads(
        raw, parse_constant=_reject_non_finite, parse_float=_parse_finite_float
    )


def _coerce_param_value(raw_val: str, prop_schema: dict[str, Any] | None) -> Any:
    val = raw_val
    if not prop_schema or not isinstance(prop_schema, dict):
        stripped = val.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (
            stripped.startswith("[") and stripped.endswith("]")
        ):
            try:
                return _strict_json_loads(stripped)
            except Exception:
                return val
        return val

    ptype = prop_schema.get("type")
    if isinstance(ptype, list):
        ptype = next((t for t in ptype if t != "null"), None)

    stripped = val.strip()
    if ptype == "integer":
        try:
            return int(stripped)
        except ValueError:
            try:
                num = float(stripped)
                if math.isfinite(num):
                    return int(num)
            except (ValueError, OverflowError):
                pass
            return val
    if ptype == "number":
        try:
            num = float(stripped)
            if math.isfinite(num):
                return num
            return val
        except (ValueError, OverflowError):
            return val
    if ptype == "boolean":
        low = stripped.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return val
    if ptype in ("object", "array"):
        try:
            return _strict_json_loads(stripped)
        except Exception:
            return val
    return val


def _make_openai_tool_call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"call_{uuid.uuid4().hex[:16]}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False, allow_nan=False),
        },
    }


def _build_schema_map(tools: Any) -> dict[str, dict[str, Any]]:
    smap: dict[str, dict[str, Any]] = {}
    for t in normalize_tools(tools):
        props = t.get("parameters", {}).get("properties", {})
        smap[t["name"]] = props if isinstance(props, dict) else {}
    return smap


def _try_parse_json_calls(
    text: str, schema_map: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    stripped = text.strip()
    if not stripped or not schema_map:
        return []
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped).strip()
    try:
        parsed = _strict_json_loads(stripped)
    except Exception:
        return []
    items = parsed if isinstance(parsed, list) else [parsed]
    if not items:
        return []
    calls: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            return []
        if not set(item.keys()).issubset(_ALLOWED_JSON_CALL_KEYS):
            return []
        name = item.get("name") or item.get("tool")
        args = item.get("arguments")
        if args is None:
            args = item.get("args")
        if not (isinstance(name, str) and name in schema_map and isinstance(args, dict)):
            return []
        calls.append(_make_openai_tool_call(name, args))
    return calls


def parse_lfm3_output(raw_text: str, tools: Any = None) -> ParsedOutput:
    """Split <think> reasoning and extract LFM3 XML (or JSON drift) tool calls."""
    text = raw_text
    reasoning_parts: list[str] = []

    def _collect_think(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            reasoning_parts.append(inner)
        return ""

    visible = _RE_THINK_BLOCK.sub(_collect_think, text)

    if "<think>" in visible and "</think>" not in visible:
        before, _, after = visible.partition("<think>")
        if after.strip():
            reasoning_parts.append(after.strip())
        visible = before

    reasoning = "\n\n".join(reasoning_parts) if reasoning_parts else None
    schema_map = _build_schema_map(tools)
    tool_calls: list[dict[str, Any]] = []

    # Only parse <tool_call> when tools were actually offered
    if schema_map and "<tool_call>" in visible:
        matches = list(_RE_TOOL_CALL_BLOCK.finditer(visible))
        if matches:
            kept_chunks: list[str] = []
            last_end = 0
            for m in matches:
                kept_chunks.append(visible[last_end : m.start()])
                last_end = m.end()
                fn_name = m.group(1).strip()
                body = m.group(2)
                props = schema_map.get(fn_name)
                args: dict[str, Any] = {}
                for pm in _RE_PARAM.finditer(body):
                    key = pm.group(1).strip()
                    val_raw = pm.group(2)
                    args[key] = _coerce_param_value(
                        val_raw, props.get(key) if props else None
                    )
                tool_calls.append(_make_openai_tool_call(fn_name, args))
            kept_chunks.append(visible[last_end:])
            visible = "".join(kept_chunks).strip()

    if not tool_calls and schema_map:
        m2 = _RE_LFM2_CALL.search(visible)
        if m2:
            calls = _try_parse_json_calls(m2.group(1), schema_map)
            if calls:
                tool_calls = calls
                visible = (visible[: m2.start()] + visible[m2.end() :]).strip()
        else:
            calls = _try_parse_json_calls(visible, schema_map)
            if calls:
                tool_calls = calls
                visible = ""

    visible = visible.strip()
    content: str | None = visible if visible else None
    if content is None and not tool_calls and reasoning is None:
        content = ""

    return ParsedOutput(
        content=content,
        reasoning_content=reasoning,
        tool_calls=tool_calls,
    )
