"""
JSON reporter — serialises a :class:`~promptunit.suite.SuiteResult`
to a structured JSON document suitable for CI artefacts or dashboards.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Union

from promptunit.suite import SuiteResult


def to_dict(result: SuiteResult) -> dict:
    """Convert *result* to a plain Python dict.

    Parameters
    ----------
    result:
        The suite result to serialise.

    Returns
    -------
    dict
        JSON-serialisable representation of the result.
    """
    return {
        "suite": result.suite_name,
        "total_runs": result.total_runs,
        "total_errors": result.total_errors,
        "stats": [
            {
                "prompt_id":     s.prompt_id,
                "runs":          s.runs,
                "errors":        s.errors,
                "success_rate":  s.success_rate,
                "avg_latency_s": s.avg_latency_s,
                "flicker_score": s.flicker_score,
            }
            for s in result.stats
        ],
        "runs": [
            {
                "prompt_id":       r.prompt_id,
                "input_text":      r.input_text,
                "output":          r.output,
                "latency_s":       r.latency_s,
                "error":           r.error,
            }
            for r in result.runs
        ],
    }


def save(result: SuiteResult, path: Union[str, Path]) -> None:
    """Write *result* as JSON to *path*.

    Parameters
    ----------
    result:
        The suite result to save.
    path:
        Destination file path.  Parent directories are created if needed.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(to_dict(result), indent=2), encoding="utf-8")
