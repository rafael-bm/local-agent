"""Run the Gemma 2B MLX example."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from examples.example_mlx_runner import run_example


def main() -> None:
    """Execute the Gemma 2B example prompt."""
    run_example("gemma_2b")


if __name__ == "__main__":
    main()
