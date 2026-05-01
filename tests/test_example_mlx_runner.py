"""Tests for standalone MLX example runner configuration."""

from __future__ import annotations

import json

from examples.example_mlx_runner import EXAMPLE_PROMPTS, build_parser
from models.models_factory import (
    _cleanup_incomplete_model_cache,
    _snapshot_has_model_weights,
    get_application_model_ids,
)


def test_example_prompts_cover_all_application_models() -> None:
    """Each configured application model should have a default example prompt."""
    assert set(EXAMPLE_PROMPTS) == set(get_application_model_ids())


def test_parser_accepts_known_model_name() -> None:
    """The CLI parser should accept configured model names."""
    parser = build_parser()
    args = parser.parse_args(["qwen"])
    assert args.model_name == "qwen"


def test_snapshot_has_model_weights_for_single_file_model(tmp_path) -> None:
    """A snapshot with a direct safetensors file should be considered complete."""
    (tmp_path / "model.safetensors").write_text("placeholder")
    assert _snapshot_has_model_weights(str(tmp_path)) is True


def test_snapshot_has_model_weights_for_incomplete_sharded_model(tmp_path) -> None:
    """A sharded snapshot is incomplete until all listed shards exist."""
    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps(
            {
                "weight_map": {
                    "layer.0": "model-00001-of-00002.safetensors",
                    "layer.1": "model-00002-of-00002.safetensors",
                }
            }
        )
    )

    (tmp_path / "model-00001-of-00002.safetensors").write_text("placeholder")
    assert _snapshot_has_model_weights(str(tmp_path)) is False

    (tmp_path / "model-00002-of-00002.safetensors").write_text("placeholder")
    assert _snapshot_has_model_weights(str(tmp_path)) is True


def test_cleanup_incomplete_model_cache_removes_partial_blobs(tmp_path) -> None:
    """Cleanup should remove incomplete blob files from the cache repo."""
    snapshot_dir = tmp_path / "snapshots" / "revision"
    blobs_dir = tmp_path / "blobs"
    snapshot_dir.mkdir(parents=True)
    blobs_dir.mkdir()
    (blobs_dir / "model.safetensors.incomplete").write_text("partial")

    removed = _cleanup_incomplete_model_cache(str(snapshot_dir))

    assert removed == 1
    assert not (blobs_dir / "model.safetensors.incomplete").exists()
