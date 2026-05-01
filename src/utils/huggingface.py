"""Helpers for configuring Hugging Face runtime behavior."""

from __future__ import annotations

import os

from huggingface_hub.utils import disable_progress_bars, enable_progress_bars


def configure_huggingface_runtime(*, show_progress: bool) -> None:
    """Configure Hugging Face progress bars for the current process."""
    if show_progress:
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"
        os.environ["TQDM_DISABLE"] = "0"
        enable_progress_bars()
        return

    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["TQDM_DISABLE"] = "1"
    disable_progress_bars()
