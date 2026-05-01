"""Agent session orchestration for request routing and streaming."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent_factory import build_agent_supervisor
from ui.output_formatter import stream_to_stdout

USER_ID = "user_123"
THREAD_ID = "1"


def stream_query(
    user_query: str,
    *,
    agent: Any | None = None,
    user_id: str = USER_ID,
    thread_id: str = THREAD_ID,
    working_directory: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Return the runtime event stream for one user turn."""
    runtime_agent = agent or build_agent_supervisor(working_directory)
    messages = []
    if working_directory:
        messages.append(
            SystemMessage(
                content=(
                    "Runtime context:\n"
                    f"- Current working directory: {working_directory}\n"
                    "- Use this path as the default workspace context unless the user "
                    "explicitly specifies a different location."
                )
            )
        )
    messages.append(HumanMessage(content=user_query))

    return runtime_agent.stream(
        {
            "messages": messages,
            "user_id": user_id,
        },
        config={"configurable": {"thread_id": thread_id}},
        stream_mode="values",
    )


def run_query(agent: Any | None, user_query: str) -> None:
    """Stream the agent response token-by-token to stdout."""
    events = stream_query(user_query, agent=agent)
    stream_to_stdout(events)


def start_session(
    *,
    agent: Any | None = None,
    user_id: str = USER_ID,
    thread_id: str = THREAD_ID,
    working_directory: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Trigger the session bootstrap greeting for a conversation."""
    return stream_query(
        "User initiated a new session.",
        agent=agent,
        user_id=user_id,
        thread_id=thread_id,
        working_directory=working_directory,
    )


def repl() -> None:
    # Kick off the session so the agent can greet using loaded preferences
    stream_to_stdout(start_session())

    while True:
        try:
            user_input = input("⚪️> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if user_input.lower() in {"exit", "quit"}:
            print("Bye.")
            break

        run_query(None, user_input)


def main() -> None:
    repl()


if __name__ == "__main__":
    main()
