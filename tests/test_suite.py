"""Tests for the suite runner and data models."""

import pytest
from promptunit.adapters import EchoAdapter, StaticAdapter
from promptunit.models import PromptConfig
from promptunit.suite import PromptSuite, SuiteResult, run_suite


class TestPromptConfig:
    def test_render_substitutes_input(self):
        cfg = PromptConfig("v1", "Summarise: {input}")
        assert cfg.render("hello") == "Summarise: hello"

    def test_render_no_placeholder(self):
        cfg = PromptConfig("v1", "What is 2+2?")
        assert cfg.render("ignored") == "What is 2+2?"

    def test_render_multiple_placeholders(self):
        cfg = PromptConfig("v1", "{input} and {input}")
        assert cfg.render("test") == "test and test"


class TestPromptSuite:
    def test_requires_at_least_one_prompt(self):
        with pytest.raises(ValueError, match="prompt"):
            PromptSuite("s", [], ["input"])

    def test_requires_at_least_one_input(self):
        cfg = PromptConfig("v1", "test {input}")
        with pytest.raises(ValueError, match="input"):
            PromptSuite("s", [cfg], [])


class TestRunSuite:
    def _make_suite(self, n_prompts=2, n_inputs=3):
        prompts = [
            PromptConfig(f"p{i}", f"Prompt {i}: {{input}}", f"Prompt variant {i}")
            for i in range(n_prompts)
        ]
        inputs = [f"input_{j}" for j in range(n_inputs)]
        return PromptSuite("test_suite", prompts, inputs)

    def test_run_count(self):
        suite  = self._make_suite(2, 3)
        result = run_suite(suite, EchoAdapter())
        assert result.total_runs == 6  # 2 prompts x 3 inputs

    def test_stats_count_matches_prompts(self):
        suite  = self._make_suite(3, 2)
        result = run_suite(suite, EchoAdapter())
        assert len(result.stats) == 3

    def test_no_errors_with_echo_adapter(self):
        suite  = self._make_suite(2, 2)
        result = run_suite(suite, EchoAdapter())
        assert result.total_errors == 0

    def test_static_adapter_zero_flicker(self):
        """All outputs identical => flicker score should be 0."""
        suite  = self._make_suite(1, 5)
        result = run_suite(suite, StaticAdapter("always the same"))
        assert result.stats[0].flicker_score == 0.0

    def test_most_stable_returns_lowest_flicker(self):
        suite  = self._make_suite(2, 3)
        result = run_suite(suite, EchoAdapter())
        assert result.most_stable is not None
        scores = [s.flicker_score for s in result.stats]
        assert result.most_stable.flicker_score == min(scores)

    def test_progress_callback_called(self):
        calls = []
        suite = self._make_suite(2, 2)
        run_suite(suite, EchoAdapter(), on_progress=lambda d, t, pid: calls.append(d))
        assert len(calls) == 4  # 2 prompts x 2 inputs

    def test_run_results_have_correct_prompt_ids(self):
        suite  = self._make_suite(2, 1)
        result = run_suite(suite, EchoAdapter())
        ids = {r.prompt_id for r in result.runs}
        assert ids == {"p0", "p1"}

    def test_suite_name_in_result(self):
        suite  = self._make_suite()
        result = run_suite(suite, EchoAdapter())
        assert result.suite_name == "test_suite"


class TestSuiteResultProperties:
    def test_most_stable_none_when_empty(self):
        result = SuiteResult("empty")
        assert result.most_stable is None

    def test_most_unstable_none_when_empty(self):
        result = SuiteResult("empty")
        assert result.most_unstable is None
