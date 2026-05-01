"""Integration tests for the Playwright-backed browser service."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from services.browser import (
    _STATE,
    _resolve_browser_config,
    click_browser_element,
    close_browser,
    inspect_browser_page,
    open_browser_page,
    press_browser_key,
    save_browser_element_screenshot,
    save_browser_screenshot,
    type_in_browser,
    wait_for_browser,
)


def _result(payload: str) -> dict[str, object]:
    return json.loads(payload)


def _browser_integration_enabled() -> bool:
    return os.environ.get("RUN_PLAYWRIGHT_TESTS") == "1"


def _browser_headless() -> bool:
    return os.environ.get("BROWSER_HEADLESS", "0").strip().lower() not in {"0", "false", "no", "off"}


def _browser_slow_mo_ms() -> int:
    try:
        return max(int(os.environ.get("BROWSER_SLOW_MO_MS", "0")), 0)
    except ValueError:
        return 0


def test_press_browser_key_without_open_page_returns_structured_error() -> None:
    """Browser actions should fail softly when no page has ever been opened."""
    close_browser()
    _STATE.last_url = ""

    result = _result(press_browser_key("Enter"))

    assert result["status"] == "error"
    assert result["action"] == "press_browser_key"
    assert result["needs_open_browser_page"] is True


def test_browser_defaults_to_visible_when_headless_not_specified(monkeypatch) -> None:
    monkeypatch.delenv("BROWSER_HEADLESS", raising=False)

    headless, slow_mo_ms = _resolve_browser_config()

    assert headless is False
    assert slow_mo_ms == 0


def test_press_browser_key_recovers_page_after_prior_open(monkeypatch) -> None:
    """Browser actions should recover the page from the last opened URL when possible."""

    class FakeKeyboard:
        def __init__(self) -> None:
            self.pressed: list[str] = []

        async def press(self, key: str) -> None:
            self.pressed.append(key)

    class FakePage:
        def __init__(self) -> None:
            self.url = "https://duckduckgo.com/"
            self.keyboard = FakeKeyboard()

        async def goto(self, url: str, wait_until: str = "load") -> None:
            self.url = url

    fake_page = FakePage()

    async def fake_ensure_session(headless=None, slow_mo_ms=None):  # noqa: ANN001
        _STATE.page = fake_page
        return fake_page

    close_browser()
    _STATE.last_url = "https://duckduckgo.com/"
    _STATE.headless = False
    _STATE.slow_mo_ms = 250
    monkeypatch.setattr("services.browser._ensure_session", fake_ensure_session)

    result = _result(press_browser_key("Enter"))

    assert result["status"] == "ok"
    assert result["action"] == "press_browser_key"
    assert fake_page.keyboard.pressed == ["Enter"]


def test_ensure_session_recreates_session_after_thread_change(monkeypatch) -> None:
    """A browser session created on another thread should not be reused directly."""

    class FakePage:
        def __init__(self, label: str) -> None:
            self.label = label
            self.url = "https://duckduckgo.com/"

        async def goto(self, url: str, wait_until: str = "load") -> None:
            self.url = url

        async def title(self) -> str:
            return self.label

        async def close(self) -> None:
            return None

    class FakeContext:
        def __init__(self, page: FakePage) -> None:
            self._page = page

        async def new_page(self) -> FakePage:
            return self._page

        async def close(self) -> None:
            return None

    class FakeBrowser:
        def __init__(self, page: FakePage) -> None:
            self._page = page

        async def new_context(self) -> FakeContext:
            return FakeContext(self._page)

        async def close(self) -> None:
            return None

    class FakePlaywright:
        def __init__(self, page: FakePage) -> None:
            self.chromium = self
            self._page = page

        async def start(self) -> "FakePlaywright":
            return self

        async def launch(self, headless: bool, slow_mo: int) -> FakeBrowser:  # noqa: FBT001
            return FakeBrowser(self._page)

        async def stop(self) -> None:
            return None

    created_pages: list[FakePage] = []

    def fake_async_playwright() -> FakePlaywright:
        page = FakePage(f"page-{len(created_pages) + 1}")
        created_pages.append(page)
        return FakePlaywright(page)

    close_browser()
    _STATE.page = FakePage("stale-page")
    _STATE.context = object()
    _STATE.browser = object()
    _STATE.playwright = object()
    _STATE.owner_thread_id = 111
    _STATE.headless = True
    _STATE.slow_mo_ms = 0

    monkeypatch.setattr("services.browser._current_thread_id", lambda: 222)
    monkeypatch.setattr("playwright.async_api.async_playwright", fake_async_playwright)

    result = _result(open_browser_page("https://duckduckgo.com/"))

    assert result["status"] == "ok"
    assert len(created_pages) == 1
    assert _STATE.page is created_pages[0]
    assert _STATE.owner_thread_id == 222


def test_wait_for_browser_timeout_returns_structured_error(monkeypatch) -> None:
    """Selector timeouts should return structured errors instead of raising."""

    class FakeLocator:
        async def wait_for(self, timeout: int) -> None:
            raise PlaywrightTimeoutError("timed out")

    class FakePage:
        url = "https://example.com/"

        def locator(self, selector: str) -> FakeLocator:
            return type("LocatorWrapper", (), {"first": FakeLocator()})()

    async def fake_require_page_or_recover():  # noqa: ANN202
        return FakePage()

    monkeypatch.setattr("services.browser._require_page_or_recover", fake_require_page_or_recover)

    result = _result(wait_for_browser(selector="a[data-testid='search-result-link']", timeout_ms=10000))

    assert result["status"] == "error"
    assert result["action"] == "wait_for_browser"
    assert result["selector"] == "a[data-testid='search-result-link']"
    assert result["timeout_ms"] == 10000
    assert result["retryable"] is True


def test_click_browser_element_timeout_returns_structured_error(monkeypatch) -> None:
    """Click timeouts should return structured errors instead of raising."""

    class FakeLocator:
        async def wait_for(self, timeout: int) -> None:
            raise PlaywrightTimeoutError("timed out")

    class FakePage:
        url = "https://example.com/"

        def locator(self, selector: str):  # noqa: ANN001
            class LocatorChain:
                def nth(self, index: int) -> FakeLocator:
                    return FakeLocator()

            return LocatorChain()

    async def fake_require_page_or_recover():  # noqa: ANN202
        return FakePage()

    monkeypatch.setattr("services.browser._require_page_or_recover", fake_require_page_or_recover)

    result = _result(click_browser_element("button.submit", timeout_ms=5000))

    assert result["status"] == "error"
    assert result["action"] == "click_browser_element"
    assert result["selector"] == "button.submit"
    assert result["timeout_ms"] == 5000
    assert result["retryable"] is True


def _click_first_matching(selectors: tuple[str, ...], *, index: int = 0, timeout_ms: int = 15000) -> dict[str, object]:
    last_error: Exception | None = None
    for selector in selectors:
        try:
            return _result(click_browser_element(selector, timeout_ms=timeout_ms, index=index))
        except Exception as exc:
            last_error = exc
    raise AssertionError(f"Could not click any selector from {selectors}: {last_error}")


def _wait_for_first_matching(selectors: tuple[str, ...], *, timeout_ms: int = 15000) -> dict[str, object]:
    last_error: Exception | None = None
    for selector in selectors:
        try:
            return _result(wait_for_browser(selector=selector, timeout_ms=timeout_ms))
        except Exception as exc:
            last_error = exc
    raise AssertionError(f"Could not wait for any selector from {selectors}: {last_error}")


def _save_first_matching_element(
    selectors: tuple[str, ...],
    *,
    path: Path,
    index: int = 0,
    timeout_ms: int = 15000,
) -> dict[str, object]:
    last_error: Exception | None = None
    for selector in selectors:
        try:
            return _result(
                save_browser_element_screenshot(
                    selector=selector,
                    path=str(path),
                    index=index,
                    timeout_ms=timeout_ms,
                )
            )
        except Exception as exc:
            last_error = exc
    raise AssertionError(f"Could not save any selector from {selectors}: {last_error}")


@pytest.mark.skipif(
    not _browser_integration_enabled(),
    reason="Set RUN_PLAYWRIGHT_TESTS=1 to run Playwright integration tests.",
)
def test_playwright_duckduckgo_search_saves_evidence():
    pytest.importorskip("playwright")

    run_dir = (
        Path.cwd()
        / "artifacts"
        / "browser"
        / "runs"
        / f"duckduckgo-vintage-cars-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    try:
        opened = _result(
            open_browser_page(
                "https://duckduckgo.com/",
                headless=_browser_headless(),
                slow_mo_ms=_browser_slow_mo_ms(),
            )
        )
        assert opened["status"] == "ok"
        assert "duckduckgo" in str(opened["title"]).lower()

        _result(
            save_browser_screenshot(
                path=str(run_dir / "01-duckduckgo-home.png"),
                full_page=True,
            )
        )

        _result(
            type_in_browser(
                "input[name='q']",
                "vintage cars",
                timeout_ms=15000,
            )
        )
        _result(press_browser_key("Enter"))
        _result(wait_for_browser(load_state="networkidle", timeout_ms=20000))
        _result(wait_for_browser(selector="body", timeout_ms=10000))

        _result(
            save_browser_screenshot(
                path=str(run_dir / "02-duckduckgo-search-results.png"),
                full_page=True,
            )
        )

        _click_first_matching(
            (
                "a[href*='ia=images']",
                "a:has-text('Images')",
                "[data-zci-link='images']",
            ),
            timeout_ms=15000,
        )
        _result(wait_for_browser(load_state="networkidle", timeout_ms=20000))

        page_snapshot = _result(inspect_browser_page(max_chars=4000))
        assert page_snapshot["status"] == "ok"
        assert "duckduckgo" in str(page_snapshot["title"]).lower()
        snapshot_text = str(page_snapshot["text_excerpt"]).lower()
        assert "vintage cars" in snapshot_text or "images" in snapshot_text

        images_page = _result(
            save_browser_screenshot(
                path=str(run_dir / "03-duckduckgo-images-results.png"),
                full_page=True,
            )
        )
        assert images_page["status"] == "ok"

        thumbnail_selectors = (
            "img.tile--img__img:visible",
            "article img:visible",
            "section img:visible",
            "img[src*='external-content.duckduckgo.com']:visible",
        )
        expanded_image_selectors = (
            ".detail img:visible",
            "figure img:visible",
            "img[src*='external-content.duckduckgo.com']:visible",
            "img[src]:visible",
        )

        _wait_for_first_matching(thumbnail_selectors, timeout_ms=20000)

        for image_index in range(3):
            _click_first_matching(
                thumbnail_selectors,
                index=image_index,
                timeout_ms=20000,
            )
            _result(wait_for_browser(load_state="networkidle", timeout_ms=20000))

            image_artifact = _save_first_matching_element(
                expanded_image_selectors,
                path=run_dir / f"04-image-{image_index + 1}.png",
                timeout_ms=20000,
            )
            assert image_artifact["status"] == "ok"
            assert Path(str(image_artifact["path"])).exists()
    finally:
        close_browser()
