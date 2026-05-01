"""Declarative subagent definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from deepagents import SubAgent

from agents.prompt_loader import load_prompt
from agents import tools as agent_tools
from models import models_factory


@dataclass(frozen=True)
class SubagentSpec:
    """Configuration for one subagent."""

    name: str
    description: str
    model_builder: Callable[[], Any]
    prompt_name: str
    tools: list[Any] = field(default_factory=list)


SUBAGENT_SPECS: tuple[SubagentSpec, ...] = (
    SubagentSpec(
        name="coder",
        description="Coding specialist for implementation, debugging, and technical changes",
        model_builder=models_factory.ModelsFactory.build_qwen_coder,
        prompt_name="coder",
    ),
    SubagentSpec(
        name="audio",
        description="Audio specialist for text-to-speech and audio generation tasks",
        model_builder=models_factory.ModelsFactory.build_gemma_4_4b,
        prompt_name="audio",
        tools=[agent_tools.generate_speech_audio, agent_tools.play_audio_file],
    ),
    SubagentSpec(
        name="browser_specialist",
        description="Browser specialist for browser automation with Chromium and Playwright",
        model_builder=models_factory.ModelsFactory.build_gemma_4_4b,
        prompt_name="browser",
        tools=[
            agent_tools.open_browser_page,
            agent_tools.click_browser_element,
            agent_tools.type_in_browser,
            agent_tools.press_browser_key,
            agent_tools.wait_for_browser,
            agent_tools.read_browser_text,
            agent_tools.inspect_browser_page,
            agent_tools.save_browser_screenshot,
            agent_tools.save_browser_element_screenshot,
            agent_tools.close_browser,
        ],
    ),
)


def build_subagents() -> list[SubAgent]:
    """Create the configured subagents with loaded prompts and models."""
    subagents: list[SubAgent] = []
    for spec in SUBAGENT_SPECS:
        subagents.append(
            {
                "name": spec.name,
                "description": spec.description,
                "model": spec.model_builder(),
                "system_prompt": load_prompt(spec.prompt_name),
                "tools": spec.tools,
            }
        )
    return subagents


def describe_subagents() -> str:
    """Return a compact capability summary for registered subagents."""
    lines = []
    for spec in SUBAGENT_SPECS:
        tool_names = ", ".join(f"`{tool.name}`" for tool in spec.tools) or "none"
        lines.append(
            f"- `{spec.name}`: {spec.description}. Direct tools available to this subagent: {tool_names}."
        )
    return "\n".join(lines)
