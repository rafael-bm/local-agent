"""Format agent result dicts into readable terminal output."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from typing import Any

from langchain_core.messages import AIMessage


def _normalise_content(content: Any) -> str:
    """Extract printable text from LangChain message content."""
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
                # Common structured content shape
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)

    return str(content)


def _normalise_tool_args(args: Any) -> dict[str, Any]:
    """Return tool args as a mapping even if the model emitted a JSON string."""
    if isinstance(args, dict):
        return args

    if isinstance(args, str):
        try:
            parsed = json.loads(args)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return parsed

    return {}


def stream_to_stdout(events: Iterator[dict[str, Any]]) -> None:
    """Print streamed agent updates to stdout.

    Expects stream output where each chunk may contain a `messages` list.
    Prints delegation notices for tool calls and prints assistant text once.
    """
    seen_message_ids: set[str] = set()
    seen_tool_calls: set[tuple[str, str]] = set()
    wrote_text = False

    for chunk in events:
        messages = chunk.get("messages")
        if not messages:
            continue

        latest = messages[-1]
        if not isinstance(latest, AIMessage):
            continue

        msg_id = latest.id or f"no-id:{id(latest)}"

        if latest.tool_calls:
            for tc in latest.tool_calls:
                tool_name = tc.get("name", "unknown_tool")
                args = _normalise_tool_args(tc.get("args"))
                tool_id = tc.get("id") or f"{msg_id}:{tool_name}"
                key = (msg_id, tool_id)

                if key in seen_tool_calls:
                    continue

                if tool_name == "task":
                    subagent_type = args.get("subagent_type", "unknown")
                    sys.stdout.write(f"🔀 Delegating to sub-agent: {subagent_type}\n")
                else:
                    label = tool_name.replace("_", " ")
                    sys.stdout.write(f"🔄 Delegating to {label}\n")
                sys.stdout.flush()
                seen_tool_calls.add(key)

            seen_message_ids.add(msg_id)
            continue

        text = _normalise_content(latest.content)
        if text and msg_id not in seen_message_ids:
            sys.stdout.write(text)
            sys.stdout.flush()
            seen_message_ids.add(msg_id)
            wrote_text = True

    if wrote_text:
        sys.stdout.write("\n")
        sys.stdout.flush()
