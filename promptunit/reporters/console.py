"""
Console reporter — renders a :class:`~promptunit.suite.SuiteResult`
as a human-readable terminal table with optional colour.
"""

from __future__ import annotations

import sys
from typing import TextIO

from promptunit.suite import SuiteResult

# ANSI colour codes — only emitted when stdout is a real TTY
_RESET  = "\033[0m"
_BOLD   = "\033[1m"
_DIM    = "\033[2m"
_GREEN  = "\033[92m"
_YELLOW = "\033[93m"
_RED    = "\033[91m"
_CYAN   = "\033[96m"


def _colour(text: str, code: str, use_colour: bool) -> str:
    return f"{code}{text}{_RESET}" if use_colour else text


def _flicker_label(score: float, use_colour: bool) -> str:
    """Return a coloured stability label based on the flicker score."""
    if score < 0.15:
        return _colour(f"STABLE   ({score:.3f})", _GREEN, use_colour)
    if score < 0.40:
        return _colour(f"MODERATE ({score:.3f})", _YELLOW, use_colour)
    return _colour(f"UNSTABLE ({score:.3f})", _RED, use_colour)


def print_report(
    result: SuiteResult,
    stream: TextIO = sys.stdout,
    show_outputs: bool = False,
    max_output_len: int = 120,
) -> None:
    """Print a formatted report of *result* to *stream*.

    Parameters
    ----------
    result:
        The :class:`~promptunit.suite.SuiteResult` to render.
    stream:
        Output stream (default: ``sys.stdout``).
    show_outputs:
        If ``True``, print a sample output for each prompt.
    max_output_len:
        Truncate sample outputs to this many characters.
    """
    use_colour = stream.isatty()
    w = print  # shorthand

    def p(*args, **kwargs):
        print(*args, file=stream, **kwargs)

    p()
    p(_colour(f"  Suite: {result.suite_name}", _BOLD, use_colour))
    p(f"  Runs: {result.total_runs}  |  Errors: {result.total_errors}")
    p()

    # Header row
    col_w = 24
    p(f"  {'Prompt ID':<{col_w}} {'Runs':>5} {'Errors':>7} {'Avg Lat':>9} {'Stability'}")
    p(f"  {'-' * (col_w + 40)}")

    for stat in sorted(result.stats, key=lambda s: s.flicker_score):
        label = _flicker_label(stat.flicker_score, use_colour)
        pid   = _colour(stat.prompt_id, _CYAN, use_colour)
        p(
            f"  {stat.prompt_id:<{col_w}} "
            f"{stat.runs:>5} "
            f"{stat.errors:>7} "
            f"{stat.avg_latency_s:>8.3f}s "
            f"  {label}"
        )

        if show_outputs and stat.outputs:
            sample = stat.outputs[0][:max_output_len]
            if len(stat.outputs[0]) > max_output_len:
                sample += "..."
            p(f"  {_colour('  Sample:', _DIM, use_colour)} {sample}")
            p()

    p()

    # Recommendation
    if result.most_stable:
        p(
            f"  {_colour('Most stable:', _GREEN, use_colour)} "
            f"{result.most_stable.prompt_id} "
            f"(flicker={result.most_stable.flicker_score:.3f})"
        )
    if result.most_unstable and result.most_unstable != result.most_stable:
        p(
            f"  {_colour('Most unstable:', _RED, use_colour)} "
            f"{result.most_unstable.prompt_id} "
            f"(flicker={result.most_unstable.flicker_score:.3f})"
        )
    p()
