"""LangChain tool wrappers used by the agent supervisor and subagents."""

from __future__ import annotations

from langchain_core.tools import tool

from services.rag import index_path as _index_path, search_indexed_content as _search_indexed_content

USER_ID = "user_123"


@tool
def generate_speech_audio(text: str, auto_play: bool = True) -> str:
    """Convert text into spoken audio and return JSON with keys including `path`, `auto_play_requested`, and `auto_played`."""
    from services.audio import generate_audio

    return generate_audio(text=text, auto_play=auto_play)


@tool
def play_audio_file(path: str) -> str:
    """Play an existing audio file from a local path and return JSON with the exact `path` used and whether playback succeeded."""
    from services.audio import play_saved_audio

    return play_saved_audio(path)


@tool
def save_user_preference(key: str, value: str) -> str:
    """Save a user preference as a key-value pair. Use only when the user explicitly asks to save or remember a preference."""
    from services.preferences import save_preference

    return save_preference(USER_ID, key, value)


@tool
def read_user_preferences(key: str = "") -> str:
    """Read user preferences. Pass a specific key to get one preference, or leave key empty to list all saved preferences."""
    from services.preferences import get_all_preferences, get_preference

    if key:
        return get_preference(USER_ID, key)
    return get_all_preferences(USER_ID)


@tool
def index_path(path: str) -> str:
    """Index one local file or folder for later semantic retrieval. Reads supported content, splits it into chunks, and stores it in a persistent vector database."""
    return _index_path(path)


@tool
def search_indexed_content(query: str, indexed_path: str = "") -> str:
    """Search indexed content for information relevant to the query. Optionally restrict to one indexed file or folder."""
    return _search_indexed_content(query, indexed_path or None)


@tool
def open_browser_page(
    url: str,
    headless: bool | None = None,
    wait_until: str = "load",
    slow_mo_ms: int | None = None,
) -> str:
    """Open a URL in Chromium with Playwright and keep the page active for later browser actions. If `headless` or `slow_mo_ms` are omitted, environment defaults are used."""
    from services.browser import open_browser_page as _open_browser_page

    return _open_browser_page(
        url=url,
        headless=headless,
        wait_until=wait_until,
        slow_mo_ms=slow_mo_ms,
    )


@tool
def click_browser_element(selector: str, timeout_ms: int = 10000, index: int = 0) -> str:
    """Click an element on the active browser page by CSS or Playwright-supported selector."""
    from services.browser import click_browser_element as _click_browser_element

    return _click_browser_element(selector=selector, timeout_ms=timeout_ms, index=index)


@tool
def type_in_browser(selector: str, text: str, clear_first: bool = True, timeout_ms: int = 10000) -> str:
    """Type text into an element on the active browser page, typically an input or textarea."""
    from services.browser import type_in_browser as _type_in_browser

    return _type_in_browser(
        selector=selector,
        text=text,
        clear_first=clear_first,
        timeout_ms=timeout_ms,
    )


@tool
def press_browser_key(key: str) -> str:
    """Press a keyboard key on the active browser page, for example `Enter`, `Tab`, or `Escape`."""
    from services.browser import press_browser_key as _press_browser_key

    return _press_browser_key(key=key)


@tool
def wait_for_browser(selector: str = "", load_state: str = "load", timeout_ms: int = 10000) -> str:
    """Wait for a page load state or for an element to appear on the active browser page."""
    from services.browser import wait_for_browser as _wait_for_browser

    return _wait_for_browser(selector=selector, load_state=load_state, timeout_ms=timeout_ms)


@tool
def read_browser_text(selector: str = "body", timeout_ms: int = 10000, max_chars: int = 4000) -> str:
    """Read text from the active browser page or from a specific selector."""
    from services.browser import read_browser_text as _read_browser_text

    return _read_browser_text(selector=selector, timeout_ms=timeout_ms, max_chars=max_chars)


@tool
def inspect_browser_page(max_chars: int = 2000) -> str:
    """Return the current page URL, title, and a compact text excerpt from the active browser page."""
    from services.browser import inspect_browser_page as _inspect_browser_page

    return _inspect_browser_page(max_chars=max_chars)


@tool
def save_browser_screenshot(path: str = "", full_page: bool = True) -> str:
    """Save a screenshot of the active browser page and return the file path used."""
    from services.browser import save_browser_screenshot as _save_browser_screenshot

    return _save_browser_screenshot(path=path, full_page=full_page)


@tool
def save_browser_element_screenshot(
    selector: str,
    path: str = "",
    index: int = 0,
    timeout_ms: int = 10000,
) -> str:
    """Save a screenshot of one matching element on the active browser page and return the file path used."""
    from services.browser import save_browser_element_screenshot as _save_browser_element_screenshot

    return _save_browser_element_screenshot(
        selector=selector,
        path=path,
        index=index,
        timeout_ms=timeout_ms,
    )


@tool
def close_browser() -> str:
    """Close the active Chromium browser session created by the browser tools."""
    from services.browser import close_browser as _close_browser

    return _close_browser()


SUPERVISOR_TOOLS = [
    save_user_preference,
    read_user_preferences,
    index_path,
    search_indexed_content,
]


def describe_supervisor_tools() -> str:
    """Return a compact capability summary for the supervisor's direct tools."""
    lines = []
    for tool_obj in SUPERVISOR_TOOLS:
        description = " ".join(tool_obj.description.split())
        lines.append(f"- `{tool_obj.name}`: {description}")
    return "\n".join(lines)
