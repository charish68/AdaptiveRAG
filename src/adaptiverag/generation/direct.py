"""Direct LLM baseline: question-only generation without retrieval."""

from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING

from adaptiverag.common.seed import set_global_seed
from adaptiverag.generation.llm import LocalLLM
from adaptiverag.generation.prompts import build_direct_prompt
from adaptiverag.generation.results import GenerationResult

if TYPE_CHECKING:
    from adaptiverag.common.config import AppConfig

logger = logging.getLogger(__name__)


class DirectLLM:
    """Question-only baseline arm using ``LocalLLM`` without retrieval."""

    def __init__(self, llm: LocalLLM, seed: int | None = 42) -> None:
        self.llm = llm
        self.seed = seed

    @classmethod
    def from_config(cls, config: AppConfig, llm: LocalLLM | None = None) -> DirectLLM:
        """Construct ``DirectLLM`` from ``AppConfig``."""
        active_llm = llm or LocalLLM.from_config(config)
        return cls(llm=active_llm, seed=config.seed)

    def answer(self, question: str) -> GenerationResult:
        """Generate an answer from the question alone."""
        if self.seed is not None:
            set_global_seed(self.seed)

        t0 = time.perf_counter()
        system_prompt, user_prompt = build_direct_prompt(question)
        gen_out = self.llm.generate(user_prompt=user_prompt, system_prompt=system_prompt)
        total_latency_s = time.perf_counter() - t0

        logger.info(
            "direct_llm model=%s input_tokens=%d output_tokens=%d "
            "retrieval_latency_s=0.000 generation_latency_s=%.3f total_latency_s=%.3f "
            "model_config=%s generation_params=%s",
            gen_out.model_name,
            gen_out.input_tokens,
            gen_out.output_tokens,
            gen_out.latency_s,
            total_latency_s,
            json.dumps(gen_out.model_config, sort_keys=True),
            json.dumps(gen_out.generation_params, sort_keys=True),
        )
        return GenerationResult(
            question=question.strip(),
            answer=gen_out.text,
            mode="direct_llm",
            model_name=gen_out.model_name,
            model_config=dict(gen_out.model_config),
            generation_params=dict(gen_out.generation_params),
            retrieved_chunks=(),
            sources=(),
            source_metadata=(),
            input_tokens=gen_out.input_tokens,
            output_tokens=gen_out.output_tokens,
            retrieval_latency_s=0.0,
            generation_latency_s=gen_out.latency_s,
            total_latency_s=total_latency_s,
        )
