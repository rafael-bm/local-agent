"""Textual-based terminal chat UI for the agent session runtime."""

from __future__ import annotations

import json
import os
import sys
import threading
import traceback
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from threading import Thread
from time import monotonic
from typing import Any, Literal

from langchain_core.messages import AIMessage, ToolMessage
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.reactive import reactive
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Input, Static, TextArea

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

from app import agent_session
from utils.huggingface import configure_huggingface_runtime

MessageRole = Literal["user", "assistant", "system"]
EXIT_COMMANDS = {"/exit", "exit", "quit", "/quit"}
ROLE_LABELS: dict[MessageRole, str] = {
    "user": "You",
    "assistant": "Athena",
    "system": "Status",
}
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
ERROR_LOG_FILE = PROJECT_ROOT / ".athena-error.log"
DEFAULT_WORKDIR_ENV = "ATHENA_DEFAULT_WORKDIR"
SUBAGENT_STUCK_SECONDS = 10.0


def _format_exception(exc: BaseException) -> str:
    """Return a readable traceback for fatal errors."""
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).strip()


def _write_error_log(message: str) -> None:
    """Persist fatal errors so they survive terminal UI teardown."""
    with ERROR_LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(message)
        handle.write("\n\n")


def _report_fatal_error(exc: BaseException) -> str:
    """Write a fatal error to stderr and the persistent log file."""
    message = _format_exception(exc)
    _write_error_log(message)
    print(message, file=sys.stderr, flush=True)
    print(f"Crash log: {ERROR_LOG_FILE}", file=sys.stderr, flush=True)
    return message


def _install_global_exception_hooks() -> None:
    """Capture uncaught exceptions from the main thread and background threads."""
    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        _report_fatal_error(args.exc_value)

    def _sys_hook(
        exc_type: type[BaseException],
        exc_value: BaseException,
        exc_traceback: Any,
    ) -> None:
        _report_fatal_error(exc_value)

    threading.excepthook = _thread_hook
    sys.excepthook = _sys_hook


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


def _read_default_working_directory() -> str:
    """Read the initial working directory from the local .env file."""
    if not ENV_FILE.exists():
        return ""

    for raw_line in ENV_FILE.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        if key.strip() != DEFAULT_WORKDIR_ENV:
            continue

        candidate = value.strip().strip("\"'")
        if not candidate:
            return ""

        path = Path(candidate).expanduser()
        if path.exists() and path.is_dir():
            return str(path.resolve())
        return candidate

    return ""


@dataclass(slots=True)
class PendingAssistantMessage:
    """Tracks the currently streaming assistant message."""

    message_id: str
    widget_id: str


@dataclass(slots=True)
class ActivityState:
    """Tracks the transient activity indicator rendered in the transcript."""

    base_text: str = "Ready"
    detail_text: str = ""
    widget_id: str | None = None
    spinner_index: int = 0
    label_index: int = 0
    label_tick_count: int = 0


@dataclass(slots=True)
class ActivityUpdate:
    """UI update representing tool or worker progress."""

    text: str


@dataclass(slots=True)
class AssistantUpdate:
    """UI update representing assistant text."""

    message_id: str
    text: str
    is_new: bool


@dataclass(slots=True)
class SubagentUpdate:
    """Lifecycle update for a delegated subagent task."""

    task_id: str
    subagent_type: str
    event: Literal["started", "completed"]
    detail: str = ""


RuntimeUiUpdate = ActivityUpdate | AssistantUpdate | SubagentUpdate


def iter_runtime_updates(events: Iterable[dict[str, Any]]) -> Iterator[RuntimeUiUpdate]:
    """Map agent session stream chunks into simple UI updates."""
    seen_message_ids: set[str] = set()
    seen_tool_calls: set[tuple[str, str]] = set()
    active_subagents: dict[str, str] = {}

    for chunk in events:
        messages = chunk.get("messages")
        if not messages:
            continue

        latest = messages[-1]
        if isinstance(latest, ToolMessage):
            if latest.name == "task":
                task_id = latest.tool_call_id or f"task:{id(latest)}"
                subagent_type = active_subagents.pop(task_id, "unknown")
                yield SubagentUpdate(
                    task_id=task_id,
                    subagent_type=subagent_type,
                    event="completed",
                    detail=_normalise_content(latest.content),
                )
            continue

        if not isinstance(latest, AIMessage):
            continue

        message_id = latest.id or f"no-id:{id(latest)}"

        if latest.tool_calls:
            for tool_call in latest.tool_calls:
                tool_name = tool_call.get("name", "unknown_tool")
                args = _normalise_tool_args(tool_call.get("args"))
                tool_id = tool_call.get("id") or f"{message_id}:{tool_name}"
                key = (message_id, tool_id)

                if key in seen_tool_calls:
                    continue

                if tool_name == "task":
                    subagent_type = args.get("subagent_type", "unknown")
                    text = f"Delegating to {subagent_type}"
                    active_subagents[tool_id] = subagent_type
                    yield SubagentUpdate(
                        task_id=tool_id,
                        subagent_type=subagent_type,
                        event="started",
                    )
                else:
                    text = f"Running {tool_name.replace('_', ' ')}"

                seen_tool_calls.add(key)
                yield ActivityUpdate(text)

            seen_message_ids.add(message_id)
            continue

        text = _normalise_content(latest.content)
        if not text:
            continue

        is_new = message_id not in seen_message_ids
        seen_message_ids.add(message_id)
        yield AssistantUpdate(message_id=message_id, text=text, is_new=is_new)


class ChatMessage(Static):
    """Simple transcript block."""

    DEFAULT_CSS = """
    ChatMessage {
        width: 1fr;
        height: auto;
        padding: 0 1;
        margin: 0 0 1 0;
    }

    ChatMessage.-user {
        background: transparent;
        border-left: solid $primary 40%;
    }

    ChatMessage.-assistant {
        background: transparent;
        border-left: solid $accent 40%;
    }

    ChatMessage.-system {
        color: $text-muted;
        background: transparent;
        border-left: solid $warning 40%;
    }
    """

    def __init__(
        self,
        role: MessageRole,
        text: str,
        widget_id: str | None = None,
        label: str | None = None,
    ) -> None:
        classes = f"-{role}"
        super().__init__(
            self._render_text(role, text, label),
            id=widget_id,
            classes=classes,
        )
        self.role = role
        self.label = label

    @staticmethod
    def _render_text(role: MessageRole, text: str, label: str | None = None) -> str:
        label = label or ROLE_LABELS.get(role, role.title())
        return f"[b]{label}[/b]\n{text}"

    def set_text(self, text: str) -> None:
        self.update(self._render_text(self.role, text, self.label))

    def set_role(self, role: MessageRole) -> None:
        self.remove_class(f"-{self.role}")
        self.role = role
        self.add_class(f"-{role}")

    def set_label(self, label: str | None) -> None:
        self.label = label


class Transcript(Vertical):
    """Scrollable transcript container."""

    DEFAULT_CSS = """
    Transcript {
        height: 1fr;
        min-height: 0;
        overflow-y: auto;
        padding: 0 2;
    }
    """


class WorkingDirectoryModal(ModalScreen[str | None]):
    """Modal dialog for editing the working directory."""

    DEFAULT_CSS = """
    WorkingDirectoryModal {
        align: center middle;
    }

    #workdir-dialog {
        width: 80;
        max-width: 90%;
        height: auto;
        padding: 1 2;
        background: $panel;
    }

    #workdir-title {
        margin-bottom: 1;
    }

    #workdir-input {
        margin-bottom: 1;
        border: none;
        background: $surface;
    }

    #workdir-error {
        height: auto;
        margin-bottom: 1;
        color: $error;
    }

    #workdir-actions {
        height: auto;
    }

    #workdir-save, #workdir-clear, #workdir-cancel {
        min-width: 10;
        border: none;
        margin-right: 1;
    }
    """

    def __init__(self, initial_value: str) -> None:
        super().__init__()
        self._initial_value = initial_value

    def compose(self) -> ComposeResult:
        with Container(id="workdir-dialog"):
            yield Static("[b]Working Directory[/b]", id="workdir-title")
            yield Input(
                value=self._initial_value,
                placeholder="/path/to/project",
                id="workdir-input",
            )
            yield Static("", id="workdir-error")
            with Horizontal(id="workdir-actions"):
                yield Button("Save", id="workdir-save", variant="primary")
                yield Button("Clear", id="workdir-clear")
                yield Button("Cancel", id="workdir-cancel")

    def on_mount(self) -> None:
        self.query_one("#workdir-input", Input).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "workdir-save":
            self._submit()
        elif event.button.id == "workdir-clear":
            self.dismiss("")
        elif event.button.id == "workdir-cancel":
            self.dismiss(None)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "workdir-input":
            self._submit()

    def _submit(self) -> None:
        value = self.query_one("#workdir-input", Input).value.strip()
        if not value:
            self.dismiss("")
            return

        path = Path(value).expanduser()
        if not path.exists() or not path.is_dir():
            self.query_one("#workdir-error", Static).update(
                "Enter an existing folder path."
            )
            return

        self.dismiss(str(path.resolve()))


class RuntimeCliApp(App[None]):
    """Terminal chat application template built with Textual."""

    CSS = """
    Screen {
        layout: vertical;
        background: $background;
    }

    #topbar {
        height: 3;
        padding: 0 2;
        background: $panel-darken-1;
    }

    #topbar-row {
        height: 3;
        width: 1fr;
        align: left middle;
    }

    #topbar-title {
        width: 1fr;
        content-align: left middle;
    }

    #subagent-status {
        width: 24;
        min-width: 24;
        content-align: right middle;
        color: $text-muted;
        padding-right: 1;
    }

    #workdir-button {
        width: auto;
        min-width: 22;
        max-width: 60;
        height: 1;
        padding: 0 1;
        border: none;
        background: transparent;
        color: $text-muted;
    }

    #shell {
        height: 1fr;
        min-height: 0;
    }

    #composer {
        height: auto;
        padding: 1 1 0 1;
        background: $panel-darken-1;
        align: left top;
    }

    #prompt {
        width: 1fr;
        height: 5;
        min-height: 5;
        margin: 0 1 0 0;
        border: none;
        background: $surface;
    }

    #send {
        width: 10;
        min-width: 10;
        height: 3;
        margin-top: 1;
        content-align: center middle;
        border: none;
    }
    """

    BINDINGS = [
        ("ctrl+c", "quit", "Quit"),
        ("ctrl+l", "clear_chat", "Clear"),
        ("ctrl+enter", "submit", "Send"),
    ]

    busy = reactive(False)

    def __init__(self) -> None:
        super().__init__()
        self._pending_assistant: PendingAssistantMessage | None = None
        self._message_counter = 0
        self._spinner_frames = ("|", "/", "-", "\\")
        self._thinking_labels = ("Thinking", "Reasoning", "Planning", "Working")
        self._activity = ActivityState()
        self._working_directory = _read_default_working_directory()
        self._active_subagents: dict[str, tuple[str, float]] = {}
        self._stuck_subagent_warnings: set[str] = set()

    @property
    def transcript(self) -> Transcript:
        return self.query_one(Transcript)

    @property
    def prompt_input(self) -> TextArea:
        return self.query_one("#prompt", TextArea)

    @property
    def send_button(self) -> Button:
        return self.query_one("#send", Button)

    @property
    def working_directory_button(self) -> Button:
        return self.query_one("#workdir-button", Button)

    @property
    def subagent_status(self) -> Static:
        return self.query_one("#subagent-status", Static)

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static(
                "[b]ATHENA[/b] [#888888]- wisdon and strategy[/#888888]",
                id="topbar-title",
            )
            yield Static(self._subagent_status_label(), id="subagent-status")
            yield Button(self._working_directory_label(), id="workdir-button")
        yield Transcript(id="shell")
        with Horizontal(id="composer"):
            yield TextArea(
                "",
                placeholder="Type or paste a message. Use Ctrl+Enter to send.",
                id="prompt",
                soft_wrap=True,
                show_line_numbers=False,
            )
            yield Button("Send", id="send", variant="primary")
        yield Footer()

    def on_mount(self) -> None:
        self.set_interval(0.12, self._tick_loading_indicator)
        self._set_busy(True, "Booting session...")
        self._start_background_worker(self._stream_session_bootstrap)

    def action_submit(self) -> None:
        self._submit_current_prompt()

    def action_clear_chat(self) -> None:
        self.transcript.remove_children()
        self._pending_assistant = None
        self._activity.widget_id = None
        self._active_subagents.clear()
        self._stuck_subagent_warnings.clear()
        self._refresh_subagent_status()
        self._append_message("system", "Transcript cleared.")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "send":
            self._submit_current_prompt()
        elif event.button.id == "workdir-button":
            self.push_screen(
                WorkingDirectoryModal(self._working_directory),
                self._handle_working_directory_change,
            )

    def _submit_current_prompt(self) -> None:
        if self.busy:
            return

        user_text = self.prompt_input.text.strip()
        if not user_text:
            return

        self.prompt_input.clear()

        if user_text.lower() in EXIT_COMMANDS:
            self.exit()
            return

        self._append_message("user", user_text)
        self._set_busy(True, "Thinking...")
        self._start_background_worker(self._stream_agent_query, user_text)

    def _set_busy(self, is_busy: bool, status: str) -> None:
        self.busy = is_busy
        self._activity.base_text = status
        self._activity.spinner_index = 0
        self._activity.label_index = 0
        self._activity.label_tick_count = 0
        self.prompt_input.disabled = is_busy
        self.send_button.disabled = is_busy
        if is_busy:
            self._ensure_activity_message()
            self._render_activity_message()
        else:
            self._clear_activity_message()

    def _tick_loading_indicator(self) -> None:
        if not self.busy:
            return

        self._activity.spinner_index = (
            self._activity.spinner_index + 1
        ) % len(self._spinner_frames)
        if self._activity.spinner_index == 0:
            self._activity.label_tick_count += 1
            if self._activity.label_tick_count >= 5:
                self._activity.label_tick_count = 0
                self._activity.label_index = (
                    self._activity.label_index + 1
                ) % len(self._thinking_labels)
        self._check_stuck_subagents()
        self._render_activity_message()

    def _set_activity(self, text: str) -> None:
        self._activity.detail_text = text
        if self.busy:
            self._render_activity_message()

    def _append_message(self, role: MessageRole, text: str) -> ChatMessage:
        self._message_counter += 1
        widget = ChatMessage(role, text, widget_id=f"message-{self._message_counter}")
        self.transcript.mount(widget)
        self.transcript.scroll_end(animate=False)
        return widget

    def _ensure_activity_message(self) -> None:
        if self._activity.widget_id is not None:
            return

        widget = self._append_message("system", "")
        self._activity.widget_id = widget.id

    def _render_activity_message(self) -> None:
        if self._activity.widget_id is None:
            return

        frame = self._spinner_frames[self._activity.spinner_index]
        text = self._activity.detail_text or self._activity.base_text
        widget = self.query_one(f"#{self._activity.widget_id}", ChatMessage)
        widget.set_label(self._thinking_labels[self._activity.label_index])
        widget.set_text(f"{frame} {text}")
        self.transcript.scroll_end(animate=False)

    def _clear_activity_message(self) -> None:
        if self._activity.widget_id is None:
            return

        widgets = list(self.query(f"#{self._activity.widget_id}"))
        if widgets:
            widgets[0].remove()
        self._activity.widget_id = None

    def _start_background_worker(self, target: Any, *args: Any) -> None:
        def _run_target() -> None:
            try:
                target(*args)
            except BaseException as exc:  # pragma: no cover - defensive logging path
                _report_fatal_error(exc)
                raise

        Thread(target=_run_target, daemon=True).start()

    def _stream_session_bootstrap(self) -> None:
        try:
            self._consume_updates(
                iter_runtime_updates(
                    agent_session.start_session(
                        working_directory=self._working_directory or None,
                    )
                )
            )
        except Exception as exc:  # pragma: no cover - defensive UI fallback
            self.call_from_thread(self._handle_worker_error, exc)
        finally:
            self.call_from_thread(self._finalize_turn)

    def _stream_agent_query(self, user_text: str) -> None:
        try:
            self._consume_updates(
                iter_runtime_updates(
                    agent_session.stream_query(
                        user_text,
                        working_directory=self._working_directory or None,
                    )
                )
            )
        except Exception as exc:  # pragma: no cover - defensive UI fallback
            self.call_from_thread(self._handle_worker_error, exc)
        finally:
            self.call_from_thread(self._finalize_turn)

    def _consume_updates(self, updates: Iterable[RuntimeUiUpdate]) -> None:
        for update in updates:
            if isinstance(update, ActivityUpdate):
                self.call_from_thread(self._set_activity, update.text)
                continue

            if isinstance(update, SubagentUpdate):
                if update.event == "started":
                    self.call_from_thread(
                        self._mark_subagent_started,
                        update.task_id,
                        update.subagent_type,
                    )
                else:
                    self.call_from_thread(
                        self._mark_subagent_completed,
                        update.task_id,
                        update.subagent_type,
                        update.detail,
                    )
                continue

            if update.is_new:
                self.call_from_thread(
                    self._start_assistant_message,
                    update.message_id,
                    update.text,
                )
                continue

            self.call_from_thread(
                self._update_assistant_message,
                update.message_id,
                update.text,
            )

    def _start_assistant_message(self, message_id: str, text: str) -> None:
        widget: ChatMessage
        if self._activity.widget_id is not None:
            widget = self.query_one(f"#{self._activity.widget_id}", ChatMessage)
            widget.set_role("assistant")
            widget.set_label(None)
            widget.set_text(text)
            self._activity.widget_id = None
        else:
            widget = self._append_message("assistant", text)

        self._pending_assistant = PendingAssistantMessage(
            message_id=message_id,
            widget_id=widget.id or "",
        )

    def _update_assistant_message(self, message_id: str, text: str) -> None:
        pending = self._pending_assistant
        if pending is None or pending.message_id != message_id:
            self._start_assistant_message(message_id, text)
            return

        widget = self.query_one(f"#{pending.widget_id}", ChatMessage)
        widget.set_text(text)
        self.transcript.scroll_end(animate=False)

    def _handle_worker_error(self, exc: Exception) -> None:
        message = _report_fatal_error(exc)
        self._append_message("system", f"Request failed:\n{message}")
        self.exit(result=None)

    def _subagent_status_label(self) -> str:
        count = len(self._active_subagents)
        noun = "subagent" if count == 1 else "subagents"
        return f"{count} {noun} active"

    def _refresh_subagent_status(self) -> None:
        self.subagent_status.update(self._subagent_status_label())

    def _mark_subagent_started(self, task_id: str, subagent_type: str) -> None:
        self._active_subagents[task_id] = (subagent_type, monotonic())
        self._refresh_subagent_status()
        self._append_message(
            "system",
            f"Subagent started: {subagent_type} [{task_id}]",
        )

    def _mark_subagent_completed(
        self,
        task_id: str,
        subagent_type: str,
        detail: str,
    ) -> None:
        self._active_subagents.pop(task_id, None)
        self._stuck_subagent_warnings.discard(task_id)
        self._refresh_subagent_status()
        detail_suffix = ""
        if detail:
            compact = detail.replace("\n", " ").strip()
            if len(compact) > 120:
                compact = compact[:117] + "..."
            detail_suffix = f" | {compact}"
        self._append_message(
            "system",
            f"Subagent completed: {subagent_type} [{task_id}]{detail_suffix}",
        )

    def _check_stuck_subagents(self) -> None:
        if not self._active_subagents:
            return

        now = monotonic()
        for task_id, (subagent_type, started_at) in list(self._active_subagents.items()):
            if task_id in self._stuck_subagent_warnings:
                continue
            if now - started_at < SUBAGENT_STUCK_SECONDS:
                continue

            self._stuck_subagent_warnings.add(task_id)
            self._append_message(
                "system",
                (
                    f"Subagent still active after {int(SUBAGENT_STUCK_SECONDS)}s: "
                    f"{subagent_type} [{task_id}]"
                ),
            )

    def _working_directory_label(self) -> str:
        if not self._working_directory:
            return "Workdir: not set"

        path = self._working_directory
        if len(path) > 42:
            path = "..." + path[-39:]
        return f"Workdir: {path}"

    def _handle_working_directory_change(self, value: str | None) -> None:
        if value is None:
            return

        self._working_directory = value
        self.working_directory_button.label = self._working_directory_label()
        status = value or "not set"
        self._append_message("system", f"Working directory updated: {status}")

    def _finalize_turn(self) -> None:
        self._pending_assistant = None
        self._activity.detail_text = ""
        self._set_busy(False, "Ready")
        self._refresh_subagent_status()
        self.prompt_input.focus()


def main() -> None:
    ERROR_LOG_FILE.write_text("", encoding="utf-8")
    configure_huggingface_runtime(show_progress=False)
    _install_global_exception_hooks()
    try:
        RuntimeCliApp().run()
    except Exception as exc:
        _report_fatal_error(exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
