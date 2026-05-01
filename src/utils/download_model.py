"""Standalone helper to ensure all application models are cached locally."""

from __future__ import annotations

from dataclasses import dataclass

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from models.models_factory import get_application_model_ids
from utils.huggingface import configure_huggingface_runtime


@dataclass(frozen=True)
class DownloadResult:
    """Result for one application model."""

    name: str
    model_id: str
    status: str
    path: str


def _ensure_model_downloaded(name: str, model_id: str) -> DownloadResult:
    """Return cache status for one model, downloading it when missing."""
    try:
        path = snapshot_download(model_id, local_files_only=True)
        print(f"[{name}] cached")
    except LocalEntryNotFoundError:
        print(f"[{name}] downloading")
        path = snapshot_download(model_id)
        print(f"[{name}] downloaded")
        return DownloadResult(name=name, model_id=model_id, status="downloaded", path=path)

    return DownloadResult(name=name, model_id=model_id, status="cached", path=path)


def main() -> None:
    """Ensure all application models are available in the local Hugging Face cache."""
    configure_huggingface_runtime(show_progress=True)
    model_ids = get_application_model_ids()

    print("Application models")
    print("==================")
    for name, model_id in model_ids.items():
        print(f"- {name}: {model_id}")
    print()

    results = [_ensure_model_downloaded(name, model_id) for name, model_id in model_ids.items()]

    print("Model cache report")
    print("==================")
    for result in results:
        print(f"- {result.name}: {result.status}")
        print(f"  id:   {result.model_id}")
        print(f"  path: {result.path}")

    cached = sum(1 for result in results if result.status == "cached")
    downloaded = sum(1 for result in results if result.status == "downloaded")
    print()
    print(f"Summary: {len(results)} total, {cached} cached, {downloaded} downloaded")


if __name__ == "__main__":
    main()
