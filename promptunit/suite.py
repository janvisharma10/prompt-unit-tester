"""
Core suite runner for prompt-unit-tester.

A :class:`PromptSuite` holds a collection of prompt variants and a
list of test inputs.  Calling :func:`run_suite` executes every
(prompt, input) combination, collects outputs, and computes flicker
scores and latency statistics.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from promptunit.adapters import BaseAdapter
from promptunit.models import PromptConfig, PromptStats, RunResult
from promptunit.variance import flicker_score


@dataclass
class PromptSuite:
    """A collection of prompt variants and test inputs.

    Parameters
    ----------
    name:
        Human-readable name for this suite (used in reports).
    prompts:
        List of :class:`~promptunit.models.PromptConfig` variants to test.
    inputs:
        List of input strings to run each prompt against.
    description:
        Optional longer description of what this suite tests.
    """

    name: str
    prompts: List[PromptConfig]
    inputs: List[str]
    description: str = ""

    def __post_init__(self) -> None:
        if not self.prompts:
            raise ValueError("PromptSuite requires at least one prompt.")
        if not self.inputs:
            raise ValueError("PromptSuite requires at least one input.")


@dataclass
class SuiteResult:
    """Full result of running a :class:`PromptSuite`.

    Attributes
    ----------
    suite_name:
        Name of the suite that produced these results.
    runs:
        Flat list of every individual :class:`~promptunit.models.RunResult`.
    stats:
        Per-prompt aggregated statistics.
    """

    suite_name: str
    runs: List[RunResult] = field(default_factory=list)
    stats: List[PromptStats] = field(default_factory=list)

    @property
    def total_runs(self) -> int:
        return len(self.runs)

    @property
    def total_errors(self) -> int:
        return sum(1 for r in self.runs if not r.ok)

    @property
    def most_stable(self) -> Optional[PromptStats]:
        """Return the prompt with the lowest flicker score."""
        if not self.stats:
            return None
        return min(self.stats, key=lambda s: s.flicker_score)

    @property
    def most_unstable(self) -> Optional[PromptStats]:
        """Return the prompt with the highest flicker score."""
        if not self.stats:
            return None
        return max(self.stats, key=lambda s: s.flicker_score)


def run_suite(
    suite: PromptSuite,
    adapter: BaseAdapter,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> SuiteResult:
    """Execute all (prompt, input) combinations in *suite*.

    Parameters
    ----------
    suite:
        The :class:`PromptSuite` to run.
    adapter:
        An LLM adapter instance (e.g. :class:`~promptunit.adapters.OllamaAdapter`).
    on_progress:
        Optional callback called after each run with
        ``(completed: int, total: int, prompt_id: str)``.

    Returns
    -------
    SuiteResult
        Structured result containing all runs and per-prompt statistics.
    """
    result = SuiteResult(suite_name=suite.name)
    total  = len(suite.prompts) * len(suite.inputs)
    done   = 0

    # Group runs by prompt_id for stats computation
    runs_by_prompt: dict = {p.id: [] for p in suite.prompts}

    for prompt_cfg in suite.prompts:
        for input_text in suite.inputs:
            rendered = prompt_cfg.render(input_text)
            t0 = time.perf_counter()
            try:
                output = adapter.complete(rendered)
                error  = None
            except Exception as exc:
                output = ""
                error  = str(exc)
            latency = round(time.perf_counter() - t0, 4)

            run = RunResult(
                prompt_id=prompt_cfg.id,
                input_text=input_text,
                rendered_prompt=rendered,
                output=output,
                latency_s=latency,
                error=error,
            )
            result.runs.append(run)
            runs_by_prompt[prompt_cfg.id].append(run)

            done += 1
            if on_progress:
                on_progress(done, total, prompt_cfg.id)

    # Compute per-prompt stats
    for prompt_cfg in suite.prompts:
        prompt_runs = runs_by_prompt[prompt_cfg.id]
        ok_runs     = [r for r in prompt_runs if r.ok]
        outputs     = [r.output for r in ok_runs]
        latencies   = [r.latency_s for r in ok_runs]

        avg_lat = round(sum(latencies) / len(latencies), 4) if latencies else 0.0

        result.stats.append(PromptStats(
            prompt_id=prompt_cfg.id,
            runs=len(prompt_runs),
            errors=len(prompt_runs) - len(ok_runs),
            avg_latency_s=avg_lat,
            flicker_score=flicker_score(outputs),
            outputs=outputs,
        ))

    return result
