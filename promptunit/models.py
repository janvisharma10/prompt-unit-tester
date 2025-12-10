"""
Data models for prompt-unit-tester.

All models are plain dataclasses so the library has zero runtime
dependencies — no Pydantic, no attrs required.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class PromptConfig:
    """A single prompt variant to test.

    Attributes
    ----------
    id:
        Short identifier used in reports (e.g. ``"v1_concise"``).
    template:
        Prompt string. Use ``{input}`` as the placeholder for the
        test input, e.g. ``"Summarise this in one sentence: {input}"``.
    description:
        Human-readable description shown in reports.
    tags:
        Optional list of tags for grouping (e.g. ``["concise", "v1"]``).
    """

    id: str
    template: str
    description: str = ""
    tags: List[str] = field(default_factory=list)

    def render(self, input_text: str) -> str:
        """Substitute ``{input}`` in the template with *input_text*.

        Parameters
        ----------
        input_text:
            The test input to inject into the prompt.

        Returns
        -------
        str
            The fully rendered prompt string.
        """
        return self.template.replace("{input}", input_text)


@dataclass
class RunResult:
    """Result of running one prompt against one input.

    Attributes
    ----------
    prompt_id:
        ID of the :class:`PromptConfig` that produced this result.
    input_text:
        The input that was passed to the prompt.
    rendered_prompt:
        The fully rendered prompt string sent to the LLM.
    output:
        Raw text output from the LLM.
    latency_s:
        Wall-clock time in seconds for the LLM call.
    error:
        Error message if the call failed, otherwise ``None``.
    metadata:
        Any extra data returned by the adapter (e.g. token counts).
    """

    prompt_id: str
    input_text: str
    rendered_prompt: str
    output: str
    latency_s: float
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Return ``True`` if the run completed without error."""
        return self.error is None


@dataclass
class PromptStats:
    """Aggregated statistics for one prompt across all inputs.

    Attributes
    ----------
    prompt_id:
        ID of the prompt these stats belong to.
    runs:
        Total number of runs (inputs tested).
    errors:
        Number of runs that raised an error.
    avg_latency_s:
        Mean wall-clock latency across successful runs.
    flicker_score:
        Variance score 0.0–1.0 measuring output instability.
        Higher means outputs differ more across inputs.
    outputs:
        All raw outputs collected (for manual inspection).
    """

    prompt_id: str
    runs: int
    errors: int
    avg_latency_s: float
    flicker_score: float
    outputs: List[str] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        """Fraction of runs that completed without error (0.0–1.0)."""
        if self.runs == 0:
            return 0.0
        return (self.runs - self.errors) / self.runs
