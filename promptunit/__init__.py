"""
prompt-unit-tester
==================
Run multiple prompt variants against the same input, measure output
variance (flicker), and surface unstable LLM behaviour before it
reaches production.

Public API
----------
- :class:`PromptSuite`   — define a test suite with prompts and inputs
- :func:`run_suite`      — execute a suite and return results
- :class:`SuiteResult`   — structured result with per-prompt stats
"""

__version__ = "1.0.0"
__author__  = "Jishanahmed AR Shaikh"
__license__ = "MIT"

from promptunit.suite import PromptSuite, SuiteResult, run_suite  # noqa: F401
