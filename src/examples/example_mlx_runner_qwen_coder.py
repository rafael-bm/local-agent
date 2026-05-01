"""Run the Qwen Coder MLX example."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from examples.example_mlx_runner import run_example


def main() -> None:
    """Execute the Qwen Coder example prompt."""
    run_example("qwen_coder")


if __name__ == "__main__":
    main()
