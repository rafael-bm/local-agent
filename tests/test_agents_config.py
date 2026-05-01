"""Tests for agent and tool registration."""

from __future__ import annotations

from agents.definitions import SUBAGENT_SPECS, describe_subagents
from agents.prompt_loader import load_prompt
from agents.tools import describe_supervisor_tools
from app.agent_factory import build_agent_supervisor
from models.models_factory import ModelsFactory


def test_browser_specialist_subagent_is_registered():
    names = {spec.name for spec in SUBAGENT_SPECS}
    assert "browser_specialist" in names

    browser_spec = next(spec for spec in SUBAGENT_SPECS if spec.name == "browser_specialist")
    tool_names = {tool.name for tool in browser_spec.tools}
    assert "open_browser_page" in tool_names
    assert "save_browser_screenshot" in tool_names
    assert "close_browser" in tool_names


def test_describe_subagents_mentions_browser_specialist():
    description = describe_subagents()
    assert "browser_specialist" in description
    assert "open_browser_page" in description


def test_supervisor_tool_description_still_lists_indexing_tools():
    description = describe_supervisor_tools()
    assert "index_path" in description
    assert "search_indexed_content" in description


def test_browser_prompt_prefers_inspection_and_fallback_selectors():
    prompt = load_prompt("browser")

    assert "Choose selectors only after inspection." in prompt
    assert "Use `wait_for_browser` sparingly." in prompt
    assert "Do not loop on the same failing `wait_for_browser` selector." in prompt
    assert "try a small fallback set of plausible selectors" in prompt


def test_browser_prompt_forbids_claiming_tools_are_unavailable():
    prompt = load_prompt("browser")

    assert "The browser tools are available to you in this context." in prompt
    assert "Never claim that the browser tools are unavailable" in prompt
    assert "your first substantive action should be a browser tool call" in prompt
    assert "Do the browser work yourself." in prompt
    assert "Do not tell the user to open the browser" in prompt
    assert 'Never respond to an executable browser request with phrasing like "Here are the steps you need to follow"' in prompt


def test_supervisor_prompt_forbids_manual_browser_tool_disclaimer():
    prompt = load_prompt("supervisor")

    assert "The browser_specialist has real browser tools available in its own context." in prompt
    assert "Do not replace execution with a manual guide" in prompt
    assert "Do not let the browser_specialist turn executable work into instructions for the user." in prompt
    assert "Do not answer an executable browser request with a checklist for the user to perform and report back on." in prompt


def test_subagents_use_expected_model_builders():
    specs_by_name = {spec.name: spec for spec in SUBAGENT_SPECS}

    assert specs_by_name["coder"].model_builder == ModelsFactory.build_qwen_coder
    assert specs_by_name["audio"].model_builder == ModelsFactory.build_gemma_2b
    assert specs_by_name["browser_specialist"].model_builder == ModelsFactory.build_gemma_2b


def test_supervisor_uses_gemma_2b_model_builder(monkeypatch):
    captured: dict[str, object] = {}

    def fake_create_deep_agent(**kwargs):  # noqa: ANN003
        captured.update(kwargs)
        return object()

    monkeypatch.setattr("app.agent_factory.create_deep_agent", fake_create_deep_agent)
    monkeypatch.setattr("app.agent_factory.models_factory.ModelsFactory.build_gemma_2b", lambda: "gemma-2b-model")
    monkeypatch.setattr("app.agent_factory.build_subagents", lambda: [])

    build_agent_supervisor()

    assert captured["model"] == "gemma-2b-model"
