from __future__ import annotations

import json
import re
import uuid
from typing import Any, Dict, Iterator, Optional, List

from langchain_community.chat_models.mlx import ChatMLX
from langchain_community.llms.mlx_pipeline import MLXPipeline
from langchain_core.callbacks.manager import CallbackManagerForLLMRun
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


class FixedMLXPipeline(MLXPipeline):
    """MLXPipeline that filters unsupported pipeline_kwargs (e.g. 'formatter')."""

    # Keep only args that mlx_lm.generate() / mlx-lm sampling expects
    _ALLOWED_PIPELINE_KWARGS = {
        "temp",
        "max_tokens",
        "verbose",
        "top_p",
        "min_p",
        "min_tokens_to_keep",
        "repetition_penalty",
        "repetition_context_size",
    }

    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager=None,
        **kwargs: Any,
    ) -> str:
        try:
            from mlx_lm import generate
            from mlx_lm.sample_utils import make_logits_processors, make_sampler
        except ImportError:
            raise ImportError(
                "Could not import mlx_lm python package. "
                "Please install it with `pip install mlx_lm`."
            )

        pipeline_kwargs: Dict[str, Any] = (
            kwargs.get("pipeline_kwargs") or self.pipeline_kwargs or {}
        ).copy()
        pipeline_kwargs.pop("formatter", None)
        pipeline_kwargs = {
            k: v for k, v in pipeline_kwargs.items() if k in self._ALLOWED_PIPELINE_KWARGS
        }

        temp: float = pipeline_kwargs.get("temp", 0.0)
        max_tokens: int = pipeline_kwargs.get("max_tokens", 100)
        verbose: bool = pipeline_kwargs.get("verbose", False)
        repetition_penalty: Optional[float] = pipeline_kwargs.get("repetition_penalty")
        repetition_context_size: Optional[int] = pipeline_kwargs.get(
            "repetition_context_size"
        )
        top_p: float = pipeline_kwargs.get("top_p", 1.0)
        min_p: float = pipeline_kwargs.get("min_p", 0.0)
        min_tokens_to_keep: int = pipeline_kwargs.get("min_tokens_to_keep", 1)

        sampler = make_sampler(temp, top_p, min_p, min_tokens_to_keep)
        logits_processors = make_logits_processors(
            None, repetition_penalty, repetition_context_size
        )

        # Intentionally do not pass `formatter` to avoid mlx_lm/version mismatch.
        return generate(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            verbose=verbose,
            sampler=sampler,
            logits_processors=logits_processors,
        )

    def _stream(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager=None,
        **kwargs: Any,
    ):
        pipeline_kwargs: Dict[str, Any] = (kwargs.get("pipeline_kwargs") or self.pipeline_kwargs or {}).copy()
        pipeline_kwargs.pop("formatter", None)
        pipeline_kwargs = {k: v for k, v in pipeline_kwargs.items() if k in self._ALLOWED_PIPELINE_KWARGS}
        kwargs["pipeline_kwargs"] = pipeline_kwargs
        yield from super()._stream(prompt, stop=stop, run_manager=run_manager, **kwargs)


class ChatFixedMLX(ChatMLX):
    """ChatMLX subclass that wires tools into the prompt and parses tool calls."""

    def _to_chatml_format(self, message: BaseMessage) -> dict:
        """Convert LangChain message to ChatML format, including tool messages."""
        if isinstance(message, SystemMessage):
            return {"role": "system", "content": message.content}
        elif isinstance(message, AIMessage):
            d: Dict[str, Any] = {"role": "assistant", "content": message.content}
            if message.tool_calls:
                d["tool_calls"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": tc["args"]
                            if isinstance(tc["args"], str)
                            else json.dumps(tc["args"]),
                        },
                    }
                    for tc in message.tool_calls
                ]
            return d
        elif isinstance(message, HumanMessage):
            return {"role": "user", "content": message.content}
        elif isinstance(message, ToolMessage):
            return {
                "role": "tool",
                "name": message.name or "",
                "content": message.content
                if isinstance(message.content, str)
                else json.dumps(message.content),
            }
        else:
            raise ValueError(f"Unknown message type: {type(message)}")

    def _to_chat_prompt(
        self,
        messages: List[BaseMessage],
        tokenize: bool = False,
        return_tensors: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        if not messages:
            raise ValueError("At least one message must be provided!")

        messages_dicts = [self._to_chatml_format(m) for m in messages]
        kwargs: Dict[str, Any] = dict(
            tokenize=tokenize, add_generation_prompt=True,
        )
        if return_tensors:
            kwargs["return_tensors"] = return_tensors
        if tools:
            kwargs["tools"] = tools
        return self.tokenizer.apply_chat_template(messages_dicts, **kwargs)

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        tools = kwargs.pop("tools", None)
        llm_input = self._to_chat_prompt(messages, tools=tools)
        llm_result = self.llm._generate(
            prompts=[llm_input], stop=stop, run_manager=run_manager, **kwargs
        )
        result = self._to_chat_result(llm_result)
        if tools:
            for gen in result.generations:
                if isinstance(gen.message, AIMessage):
                    parsed = _parse_tool_calls(gen.message.content)
                    if parsed:
                        gen.message.tool_calls = parsed
                        gen.message.additional_kwargs["tool_calls"] = [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc["args"]),
                                },
                            }
                            for tc in parsed
                        ]
        return result

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        import mlx.core as mx
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        tools = kwargs.pop("tools", None)
        model_kwargs = kwargs.get("model_kwargs", self.llm.pipeline_kwargs) or {}
        temp: float = model_kwargs.get("temp", 0.0)
        max_new_tokens: int = model_kwargs.get("max_tokens", 100)
        repetition_penalty: Optional[float] = model_kwargs.get("repetition_penalty")
        repetition_context_size: Optional[int] = model_kwargs.get("repetition_context_size")
        top_p: float = model_kwargs.get("top_p", 1.0)
        min_p: float = model_kwargs.get("min_p", 0.0)
        min_tokens_to_keep: int = model_kwargs.get("min_tokens_to_keep", 1)

        llm_input = self._to_chat_prompt(
            messages, tokenize=True, return_tensors="np", tools=tools,
        )
        prompt_tokens = mx.array(llm_input[0])
        eos_token_id = self.tokenizer.eos_token_id
        sampler = make_sampler(temp or 0.0, top_p, min_p, min_tokens_to_keep)
        logits_processors = make_logits_processors(
            None, repetition_penalty, repetition_context_size,
        )

        collected_text = ""
        for (token, prob), n in zip(
            generate_step(
                prompt_tokens,
                self.llm.model,
                sampler=sampler,
                logits_processors=logits_processors,
            ),
            range(max_new_tokens),
        ):
            text = self.tokenizer.decode(
                token.item() if not isinstance(token, int) else token
            )
            if text:
                collected_text += text
                chunk = ChatGenerationChunk(message=AIMessageChunk(content=text))
                if run_manager:
                    run_manager.on_llm_new_token(text, chunk=chunk)
                yield chunk
            if token == eos_token_id or (stop is not None and text in stop):
                break

        # Emit a final chunk with parsed tool calls if any
        if tools and collected_text:
            parsed = _parse_tool_calls(collected_text)
            if parsed:
                tc_chunk = AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": tc["name"],
                            "args": json.dumps(tc["args"]),
                            "id": tc["id"],
                            "index": i,
                        }
                        for i, tc in enumerate(parsed)
                    ],
                )
                yield ChatGenerationChunk(message=tc_chunk)


_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL,
)


def _parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Parse Qwen-style ``<tool_call>`` blocks from model output."""
    results: List[Dict[str, Any]] = []
    for match in _TOOL_CALL_RE.finditer(text):
        try:
            call = json.loads(match.group(1))
            args = call.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            results.append(
                {
                    "name": call.get("name", ""),
                    "args": args,
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                    "type": "tool_call",
                }
            )
        except (json.JSONDecodeError, TypeError):
            continue
    return results
