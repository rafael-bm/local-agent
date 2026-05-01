"""Factory helpers for constructing the deep agent supervisor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import LocalShellBackend
from langgraph.checkpoint.memory import InMemorySaver

from agents.definitions import build_subagents, describe_subagents
from agents.prompt_loader import load_prompt
from agents.tools import (
    SUPERVISOR_TOOLS,
    describe_supervisor_tools,
)
from models import models_factory

DEFAULT_WORKSPACE = "."
CHECKPOINTER = InMemorySaver()


def _resolve_workspace_root(working_directory: str | None) -> str:
    if not working_directory:
        return DEFAULT_WORKSPACE
    return str(Path(working_directory).expanduser().resolve())


def _build_supervisor_system_prompt() -> str:
    """Compose the supervisor prompt with the registered capabilities."""
    return (
        f"{load_prompt('supervisor')}\n\n"
        "REGISTERED CAPABILITIES:\n"
        "Treat the following subagents and tools as your actual available skills. "
        "When the user asks what you can do, describe these capabilities instead of "
        "generic framework defaults.\n\n"
        "Subagents:\n"
        f"{describe_subagents()}\n\n"
        "Direct tools:\n"
        f"{describe_supervisor_tools()}"
    )


def build_agent_supervisor(working_directory: str | None = None) -> Any:
    """Build the supervisor graph with a backend rooted at the active workspace."""
    return create_deep_agent(
        model=models_factory.ModelsFactory.build_gemma_4_4b(),
        system_prompt=_build_supervisor_system_prompt(),
        backend=LocalShellBackend(
            root_dir=_resolve_workspace_root(working_directory),
            inherit_env=True,
            virtual_mode=False,
        ),
        tools=SUPERVISOR_TOOLS,
        checkpointer=CHECKPOINTER,
        subagents=build_subagents(),
    )
