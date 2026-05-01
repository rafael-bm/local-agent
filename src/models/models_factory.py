"""Module to create instances of language models using a factory pattern."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from models.port_mlx_chat_models import ChatFixedMLX, FixedMLXPipeline
from utils.huggingface import configure_huggingface_runtime

MODEL_IDS = {
    "gemma_2b": "mlx-community/quantized-gemma-2b-it",
    "gemma_4_4b": "mlx-community/gemma-4-e4b-bf16",
    "gemma_4_26b": "mlx-community/gemma-4-26b-a4b-it-4bit",
    "qwen_coder": "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit",
    "qwen": "mlx-community/Qwen2.5-7B-Instruct-4bit",
}


def get_application_model_ids() -> dict[str, str]:
    """Return the set of model ids referenced by the application."""
    return dict(MODEL_IDS)


def _snapshot_has_model_weights(snapshot_path: str) -> bool:
    """Return whether a snapshot contains the safetensors files required by mlx-lm."""
    snapshot_dir = Path(snapshot_path)
    index_path = snapshot_dir / "model.safetensors.index.json"

    if not index_path.exists():
        return any(snapshot_dir.glob("model*.safetensors"))

    try:
        index_data = json.loads(index_path.read_text())
    except json.JSONDecodeError:
        return False

    shard_names = set(index_data.get("weight_map", {}).values())
    if not shard_names:
        return False

    return all((snapshot_dir / shard_name).exists() for shard_name in shard_names)


def _cleanup_incomplete_model_cache(snapshot_path: str) -> int:
    """Delete incomplete cache artifacts for a model snapshot before redownloading."""
    snapshot_dir = Path(snapshot_path)
    repo_dir = snapshot_dir.parents[1]
    removed = 0

    blobs_dir = repo_dir / "blobs"
    if blobs_dir.exists():
        for incomplete_blob in blobs_dir.glob("*.incomplete"):
            incomplete_blob.unlink(missing_ok=True)
            removed += 1

    for snapshot_file in snapshot_dir.glob("model*.safetensors"):
        if snapshot_file.is_symlink() and not snapshot_file.exists():
            snapshot_file.unlink(missing_ok=True)
            removed += 1

    return removed


def _resolve_local_model_path(model_id: str) -> str:
    """Resolve a model id to a complete local cache path."""
    configure_huggingface_runtime(show_progress=False)
    try:
        snapshot_path = snapshot_download(model_id, local_files_only=True)
    except LocalEntryNotFoundError as exc:
        raise RuntimeError(
            f"Model '{model_id}' is not cached locally. Run 'make download-models' first."
        ) from exc

    if _snapshot_has_model_weights(snapshot_path):
        return snapshot_path

    try:
        removed = _cleanup_incomplete_model_cache(snapshot_path)
        if removed:
            print(
                f"Model '{model_id}' cache is incomplete; removed {removed} partial file(s) and redownloading..."
            )
        else:
            print(f"Model '{model_id}' cache is incomplete; resuming download...")
        snapshot_path = snapshot_download(model_id)
    except Exception as exc:
        raise RuntimeError(
            f"Model '{model_id}' is cached locally but incomplete. "
            "Resume the download and try again."
        ) from exc

    if _snapshot_has_model_weights(snapshot_path):
        return snapshot_path

    raise RuntimeError(
        f"Model '{model_id}' is still incomplete after refresh. "
        "Check the local Hugging Face cache and model download status."
    )


class ModelsFactory:
    """
    Factory class to create instances of language models.
    """

    @staticmethod
    def build_gemma_2b():
        pipeline = FixedMLXPipeline.from_model_id(
            _resolve_local_model_path(MODEL_IDS["gemma_2b"]),
            pipeline_kwargs={"max_tokens": 1000, "temp": 0.1},
        )
        return ChatFixedMLX(llm=pipeline)

    @staticmethod
    def build_gemma_4_4b():
        pipeline = FixedMLXPipeline.from_model_id(
            _resolve_local_model_path(MODEL_IDS["gemma_4_4b"]),
            pipeline_kwargs={"max_tokens": 1000, "temp": 0.1},
        )
        return ChatFixedMLX(llm=pipeline)

    @staticmethod
    def build_gemma_4_26b():
        pipeline = FixedMLXPipeline.from_model_id(
            _resolve_local_model_path(MODEL_IDS["gemma_4_26b"]),
            pipeline_kwargs={"max_tokens": 1000, "temp": 0.1},
        )
        return ChatFixedMLX(llm=pipeline)

    @staticmethod
    def build_qwen_coder():
        pipeline = FixedMLXPipeline.from_model_id(
            _resolve_local_model_path(MODEL_IDS["qwen_coder"]),
            pipeline_kwargs={"max_tokens": 1000, "temp": 0.1},
        )
        return ChatFixedMLX(llm=pipeline)

    @staticmethod
    def build_qwen():
        pipeline = FixedMLXPipeline.from_model_id(
            _resolve_local_model_path(MODEL_IDS["qwen"]),
            pipeline_kwargs={"max_tokens": 1000, "temp": 0.1},
        )
        return ChatFixedMLX(llm=pipeline)
