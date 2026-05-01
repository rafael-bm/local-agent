"""Persistent browser automation helpers backed by Playwright Chromium."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import queue
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _json_result(**payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=True)


def _artifacts_dir() -> Path:
    path = Path.cwd() / "artifacts" / "browser"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _default_screenshot_path() -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return _artifacts_dir() / f"screenshot-{timestamp}.png"


def _resolve_target_path(path: str, default_name: str) -> Path:
    if path:
        target = Path(path).expanduser()
    else:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        target = _artifacts_dir() / f"{default_name}-{timestamp}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


@dataclass
class BrowserState:
    playwright: Any | None = None
    browser: Any | None = None
    context: Any | None = None
    page: Any | None = None
    headless: bool = True
    slow_mo_ms: int = 0
    last_url: str = ""
    owner_thread_id: int | None = None
    session_id: int = 0


_STATE = BrowserState()
_BROWSER_THREAD: threading.Thread | None = None
_BROWSER_REQUESTS: queue.Queue[tuple[Any, tuple[Any, ...], dict[str, Any], queue.Queue[Any]] | None] = queue.Queue()


def _current_thread_id() -> int:
    return threading.get_ident()


def _owns_current_session() -> bool:
    return _STATE.owner_thread_id == _current_thread_id()


def _drop_session_references() -> None:
    """Forget the current Playwright objects without touching foreign-thread resources."""
    _STATE.playwright = None
    _STATE.browser = None
    _STATE.context = None
    _STATE.page = None
    _STATE.owner_thread_id = None


def _session_payload() -> dict[str, Any]:
    """Return lightweight browser session metadata for tool responses."""
    return {
        "session_id": _STATE.session_id,
        "last_url": _STATE.last_url,
    }


def _browser_thread_loop() -> None:
    """Run all Playwright interactions on one dedicated worker thread."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    while True:
        request = _BROWSER_REQUESTS.get()
        if request is None:
            break

        func, args, kwargs, result_queue = request
        try:
            result = func(*args, **kwargs)
            if inspect.isawaitable(result):
                result = loop.run_until_complete(result)
            result_queue.put((True, result))
        except BaseException as exc:  # pragma: no cover - propagated to caller
            result_queue.put((False, exc))
    loop.close()


def _ensure_browser_thread() -> None:
    """Start the dedicated browser worker thread if needed."""
    global _BROWSER_THREAD
    if _BROWSER_THREAD is not None and _BROWSER_THREAD.is_alive():
        return

    _BROWSER_THREAD = threading.Thread(
        target=_browser_thread_loop,
        name="browser-playwright-worker",
        daemon=True,
    )
    _BROWSER_THREAD.start()


def _run_on_browser_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
    """Execute a browser operation on the dedicated worker thread."""
    if threading.current_thread() is _BROWSER_THREAD:
        return func(*args, **kwargs)

    _ensure_browser_thread()
    result_queue: queue.Queue[Any] = queue.Queue(maxsize=1)
    _BROWSER_REQUESTS.put((func, args, kwargs, result_queue))
    ok, payload = result_queue.get()
    if ok:
        return payload
    raise payload


def _playwright_import_error() -> RuntimeError:
    return RuntimeError(
        "Playwright is not installed in this environment. Run 'uv sync' and "
        "'uv run playwright install chromium' before using browser tools."
    )


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _resolve_browser_config(headless: bool | None = None, slow_mo_ms: int | None = None) -> tuple[bool, int]:
    resolved_headless = headless if headless is not None else _env_flag("BROWSER_HEADLESS", False)
    resolved_slow_mo_ms = slow_mo_ms if slow_mo_ms is not None else _env_int("BROWSER_SLOW_MO_MS", 0)
    return resolved_headless, max(resolved_slow_mo_ms, 0)


async def _ensure_session(headless: bool | None = None, slow_mo_ms: int | None = None):
    resolved_headless, resolved_slow_mo_ms = _resolve_browser_config(
        headless=headless,
        slow_mo_ms=slow_mo_ms,
    )

    if _STATE.page is not None:
        if not _owns_current_session():
            _drop_session_references()
        elif _STATE.headless != resolved_headless or _STATE.slow_mo_ms != resolved_slow_mo_ms:
            await _close_browser_impl()
        else:
            return _STATE.page

    try:
        from playwright.async_api import Error as PlaywrightError
        from playwright.async_api import async_playwright
    except ImportError as exc:
        raise _playwright_import_error() from exc

    _STATE.headless = resolved_headless
    _STATE.slow_mo_ms = resolved_slow_mo_ms
    _STATE.playwright = await async_playwright().start()
    try:
        _STATE.browser = await _STATE.playwright.chromium.launch(
            headless=resolved_headless,
            slow_mo=resolved_slow_mo_ms,
        )
        _STATE.context = await _STATE.browser.new_context()
        _STATE.page = await _STATE.context.new_page()
        _STATE.owner_thread_id = _current_thread_id()
        _STATE.session_id += 1
    except PlaywrightError as exc:
        await _close_browser_impl()
        raise RuntimeError(
            "Chromium could not be launched. Run 'uv run playwright install chromium' "
            "to install the required browser binary."
        ) from exc
    return _STATE.page


def _require_page():
    page = _STATE.page
    if page is None or not _owns_current_session():
        raise RuntimeError(
            "No active browser page. Call the browser navigation tool first to open a page."
        )

    return page


async def _recover_page() -> Any:
    """Best-effort browser page recovery using the last opened URL."""
    if not _STATE.last_url:
        raise RuntimeError(
            "No active browser page. Call the browser navigation tool first to open a page."
        )

    page = await _ensure_session(
        headless=_STATE.headless,
        slow_mo_ms=_STATE.slow_mo_ms,
    )
    await page.goto(_STATE.last_url, wait_until="load")
    _STATE.page = page
    return page


async def _require_page_or_recover() -> Any:
    """Return the active page, or attempt to restore it from the last known URL."""
    try:
        return _require_page()
    except RuntimeError:
        return await _recover_page()


def _page_required_error(action: str) -> str:
    """Return a structured tool error when browser state is missing."""
    return _json_result(
        status="error",
        action=action,
        error="No active browser page. Call open_browser_page first.",
        needs_open_browser_page=True,
        **_session_payload(),
    )


def _browser_tool_error(
    action: str,
    error: str,
    *,
    selector: str = "",
    timeout_ms: int | None = None,
    retryable: bool = False,
) -> str:
    """Return a structured browser tool error payload."""
    payload: dict[str, Any] = {
        "status": "error",
        "action": action,
        "error": error,
        "retryable": retryable,
        **_session_payload(),
    }
    if selector:
        payload["selector"] = selector
    if timeout_ms is not None:
        payload["timeout_ms"] = timeout_ms
    return _json_result(**payload)


async def _open_browser_page_impl(
    url: str,
    headless: bool | None = None,
    wait_until: str = "load",
    slow_mo_ms: int | None = None,
) -> str:
    """Open a URL in Chromium and keep the page alive for later tool calls."""
    page = await _ensure_session(headless=headless, slow_mo_ms=slow_mo_ms)
    await page.goto(url, wait_until=wait_until)
    _STATE.last_url = page.url
    return _json_result(
        status="ok",
        action="open_browser_page",
        url=page.url,
        title=await page.title(),
        headless=_STATE.headless,
        slow_mo_ms=_STATE.slow_mo_ms,
        **_session_payload(),
    )


def open_browser_page(
    url: str,
    headless: bool | None = None,
    wait_until: str = "load",
    slow_mo_ms: int | None = None,
) -> str:
    """Open a URL in Chromium and keep the page alive for later tool calls."""
    return _run_on_browser_thread(
        _open_browser_page_impl,
        url,
        headless=headless,
        wait_until=wait_until,
        slow_mo_ms=slow_mo_ms,
    )


async def _click_browser_element_impl(selector: str, timeout_ms: int = 10000, index: int = 0) -> str:
    """Click an element on the active page."""
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError

    try:
        page = await _require_page_or_recover()
    except RuntimeError:
        return _page_required_error("click_browser_element")
    locator = page.locator(selector).nth(index)
    try:
        await locator.wait_for(timeout=timeout_ms)
        await locator.click(timeout=timeout_ms)
    except PlaywrightTimeoutError:
        return _browser_tool_error(
            "click_browser_element",
            f"Timed out waiting to click selector: {selector}",
            selector=selector,
            timeout_ms=timeout_ms,
            retryable=True,
        )
    return _json_result(
        status="ok",
        action="click_browser_element",
        selector=selector,
        index=index,
        url=page.url,
        title=await page.title(),
        **_session_payload(),
    )


def click_browser_element(selector: str, timeout_ms: int = 10000, index: int = 0) -> str:
    """Click an element on the active browser page."""
    return _run_on_browser_thread(
        _click_browser_element_impl,
        selector,
        timeout_ms=timeout_ms,
        index=index,
    )


async def _type_in_browser_impl(
    selector: str,
    text: str,
    clear_first: bool = True,
    timeout_ms: int = 10000,
) -> str:
    """Type text into an input on the active page."""
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError

    try:
        page = await _require_page_or_recover()
    except RuntimeError:
        return _page_required_error("type_in_browser")
    locator = page.locator(selector)
    try:
        await locator.wait_for(timeout=timeout_ms)
        if clear_first:
            await locator.fill("", timeout=timeout_ms)
        await locator.type(text, timeout=timeout_ms)
    except PlaywrightTimeoutError:
        return _browser_tool_error(
            "type_in_browser",
            f"Timed out waiting to type into selector: {selector}",
            selector=selector,
            timeout_ms=timeout_ms,
            retryable=True,
        )
    return _json_result(
        status="ok",
        action="type_in_browser",
        selector=selector,
        typed_text=text,
        url=page.url,
        **_session_payload(),
    )


def type_in_browser(selector: str, text: str, clear_first: bool = True, timeout_ms: int = 10000) -> str:
    """Type text into an input on the active browser page."""
    return _run_on_browser_thread(
        _type_in_browser_impl,
        selector,
        text,
        clear_first=clear_first,
        timeout_ms=timeout_ms,
    )


async def _press_browser_key_impl(key: str) -> str:
    """Press a keyboard key on the active page."""
    try:
        page = await _require_page_or_recover()
    except RuntimeError:
        return _page_required_error("press_browser_key")
    await page.keyboard.press(key)
    return _json_result(
        status="ok",
        action="press_browser_key",
        key=key,
        url=page.url,
        **_session_payload(),
    )


def press_browser_key(key: str) -> str:
    """Press a keyboard key on the active browser page."""
    return _run_on_browser_thread(_press_browser_key_impl, key)


async def _wait_for_browser_impl(selector: str = "", load_state: str = "load", timeout_ms: int = 10000) -> str:
    """Wait for page load state or an element on the active page."""
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError

    try:
        page = await _require_page_or_recover()
    except RuntimeError:
        return _page_required_error("wait_for_browser")
    try:
        if selector:
            await page.locator(selector).first.wait_for(timeout=timeout_ms)
        else:
            await page.wait_for_load_state(load_state, timeout=timeout_ms)
    except PlaywrightTimeoutError:
        waited_for = selector or load_state
        return _browser_tool_error(
            "wait_for_browser",
            f"Timed out waiting for browser condition: {waited_for}",
            selector=selector,
            timeout_ms=timeout_ms,
            retryable=True,
        )
    return _json_result(
        status="ok",
        action="wait_for_browser",
        selector=selector,
        load_state=load_state,
        url=page.url,
        **_session_payload(),
    )


def wait_for_browser(selector: str = "", load_state: str = "load", timeout_ms: int = 10000) -> str:
    """Wait for a page load state or an element on the active browser page."""
    return _run_on_browser_thread(
        _wait_for_browser_impl,
        selector=selector,
        load_state=load_state,
        timeout_ms=timeout_ms,
    )


async def _read_browser_text_impl(
    selector: str = "body",
    timeout_ms: int = 10000,
    max_chars: int = 4000,
) -> str:
    """Extract text content from the active page."""
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError

    try:
        page = await _require_page_or_recover()
    except RuntimeError:
        return _page_required_error("read_browser_text")
    locator = page.locator(selector)
    try:
        await locator.wait_for(timeout=timeout_ms)
        text = await locator.inner_text(timeout=timeout_ms)
    except PlaywrightTimeoutError:
        return _browser_tool_error(
            "read_browser_text",
            f"Timed out waiting to read selector: {selector}",
            selector=selector,
            timeout_ms=timeout_ms,
            retryable=True,
        )
    normalized = " ".join(text.split())
    return _json_result(
        status="ok",
        action="read_browser_text",
        selector=selector,
        text=normalized[:max_chars],
        truncated=len(normalized) > max_chars,
        url=page.url,
        title=await page.title(),
        **_session_payload(),
    )


def read_browser_text(selector: str = "body", timeout_ms: int = 10000, max_chars: int = 4000) -> str:
    """Read text from the active browser page or from a specific selector."""
    return _run_on_browser_thread(
        _read_browser_text_impl,
        selector=selector,
        timeout_ms=timeout_ms,
        max_chars=max_chars,
    )


async def _inspect_browser_page_impl(max_chars: int = 2000) -> str:
    """Return a compact snapshot of the active page."""
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError

    try:
        page = await _require_page_or_recover()
    except RuntimeError:
        return _page_required_error("inspect_browser_page")
    try:
        body_text = await page.locator("body").inner_text(timeout=10000)
    except PlaywrightTimeoutError:
        return _browser_tool_error(
            "inspect_browser_page",
            "Timed out reading page body text.",
            timeout_ms=10000,
            retryable=True,
        )
    normalized = " ".join(body_text.split())
    return _json_result(
        status="ok",
        action="inspect_browser_page",
        url=page.url,
        title=await page.title(),
        text_excerpt=normalized[:max_chars],
        truncated=len(normalized) > max_chars,
        **_session_payload(),
    )


def inspect_browser_page(max_chars: int = 2000) -> str:
    """Return the current page URL, title, and a compact text excerpt."""
    return _run_on_browser_thread(_inspect_browser_page_impl, max_chars=max_chars)


async def _save_browser_screenshot_impl(path: str = "", full_page: bool = True) -> str:
    """Capture a screenshot of the active page."""
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError

    try:
        page = await _require_page_or_recover()
    except RuntimeError:
        return _page_required_error("save_browser_screenshot")
    target = _resolve_target_path(path, "screenshot")
    try:
        await page.screenshot(path=str(target), full_page=full_page)
    except PlaywrightTimeoutError:
        return _browser_tool_error(
            "save_browser_screenshot",
            "Timed out while saving browser screenshot.",
            timeout_ms=10000,
            retryable=True,
        )
    return _json_result(
        status="ok",
        action="save_browser_screenshot",
        path=str(target.resolve()),
        url=page.url,
        **_session_payload(),
    )


def save_browser_screenshot(path: str = "", full_page: bool = True) -> str:
    """Save a screenshot of the active browser page."""
    return _run_on_browser_thread(
        _save_browser_screenshot_impl,
        path=path,
        full_page=full_page,
    )


async def _save_browser_element_screenshot_impl(
    selector: str,
    path: str = "",
    index: int = 0,
    timeout_ms: int = 10000,
) -> str:
    """Capture a screenshot of one matching element on the active page."""
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError

    try:
        page = await _require_page_or_recover()
    except RuntimeError:
        return _page_required_error("save_browser_element_screenshot")
    locator = page.locator(selector).nth(index)
    try:
        await locator.wait_for(timeout=timeout_ms)
    except PlaywrightTimeoutError:
        return _browser_tool_error(
            "save_browser_element_screenshot",
            f"Timed out waiting for element screenshot selector: {selector}",
            selector=selector,
            timeout_ms=timeout_ms,
            retryable=True,
        )
    target = _resolve_target_path(path, "element")
    try:
        await locator.screenshot(path=str(target))
    except PlaywrightTimeoutError:
        return _browser_tool_error(
            "save_browser_element_screenshot",
            f"Timed out while saving element screenshot for selector: {selector}",
            selector=selector,
            timeout_ms=timeout_ms,
            retryable=True,
        )
    return _json_result(
        status="ok",
        action="save_browser_element_screenshot",
        selector=selector,
        index=index,
        path=str(target.resolve()),
        url=page.url,
        **_session_payload(),
    )


def save_browser_element_screenshot(
    selector: str,
    path: str = "",
    index: int = 0,
    timeout_ms: int = 10000,
) -> str:
    """Save a screenshot of one matching element on the active browser page."""
    return _run_on_browser_thread(
        _save_browser_element_screenshot_impl,
        selector,
        path=path,
        index=index,
        timeout_ms=timeout_ms,
    )


async def _close_browser_impl() -> str:
    """Close the current browser session and clean up resources."""
    if not _owns_current_session() and _STATE.owner_thread_id is not None:
        _drop_session_references()
        return _json_result(
            status="warning",
            action="close_browser",
            errors=["Dropped browser session references from a different worker thread."],
            **_session_payload(),
        )

    errors: list[str] = []
    for attr in ("page", "context", "browser"):
        resource = getattr(_STATE, attr)
        if resource is None:
            continue
        try:
            await resource.close()
        except Exception as exc:  # pragma: no cover - best effort cleanup
            errors.append(f"{attr}: {exc}")
        finally:
            setattr(_STATE, attr, None)

    if _STATE.playwright is not None:
        try:
            await _STATE.playwright.stop()
        except Exception as exc:  # pragma: no cover - best effort cleanup
            errors.append(f"playwright: {exc}")
        finally:
            _STATE.playwright = None
            _STATE.owner_thread_id = None

    return _json_result(
        status="ok" if not errors else "warning",
        action="close_browser",
        errors=errors,
        **_session_payload(),
    )


def close_browser() -> str:
    """Close the current browser session and clean up resources."""
    return _run_on_browser_thread(_close_browser_impl)
