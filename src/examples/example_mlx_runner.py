"""Reusable MLX example runner for locally cached application models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.models.cache import make_prompt_cache

SRC_DIR = Path(__file__).resolve().parents[1]

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.models_factory import _resolve_local_model_path, get_application_model_ids

EXAMPLE_PROMPTS = {
    "gemma_2b": """
Give a concise summary of why unit tests matter in a Python project.

- 3 bullet points
- plain English
- no introduction
""".strip(),
    "gemma_4_26b": """
Draft a short technical note comparing unit tests and integration tests.

- 4 bullet points
- include when each is most useful
- keep it under 120 words
""".strip(),
    "qwen_coder": """
Write a quick sort algorithm in Python.

- code output only
- add comments
- no usage example
""".strip(),
    "qwen": """
Explain what a local LLM runner needs in order to load a model from disk.

- 4 bullet points
- focus on practical requirements
- no preamble
""".strip(),
}
def run_example(model_name: str, prompt: str | None = None, *, verbose: bool = True) -> str:
    """Run a single MLX generation example for the requested application model."""
    model_ids = get_application_model_ids()
    if model_name not in model_ids:
        available = ", ".join(sorted(model_ids))
        raise ValueError(f"Unknown model '{model_name}'. Available models: {available}")

    model_path = _resolve_local_model_path(model_ids[model_name])
    try:
        model, tokenizer = load(model_path)
    except ValueError as exc:
        if "not supported" in str(exc):
            raise RuntimeError(
                f"Installed mlx-lm does not support '{model_name}' yet. "
                "Upgrade the environment dependencies and run again."
            ) from exc
        raise

    messages = [{"role": "user", "content": prompt or EXAMPLE_PROMPTS[model_name]}]
    rendered_prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
    cache = make_prompt_cache(model)

    return generate(
        model,
        tokenizer,
        prompt=rendered_prompt,
        prompt_cache=cache,
        verbose=verbose,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser for the standalone example runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_name",
        choices=sorted(get_application_model_ids()),
        help="Application model name to run.",
    )
    parser.add_argument(
        "--prompt",
        help="Optional prompt override. Defaults to the model's example prompt.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable token streaming during generation.",
    )
    return parser


def main() -> None:
    """Run the requested local-model example from the command line."""
    args = build_parser().parse_args()
    text = run_example(args.model_name, args.prompt, verbose=not args.quiet)
    if args.quiet:
        print(text)


if __name__ == "__main__":
    main()
