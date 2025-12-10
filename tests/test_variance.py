"""Tests for the variance / flicker scoring module."""

import pytest
from promptunit.variance import _levenshtein, flicker_score, semantic_similarity


class TestLevenshtein:
    def test_identical_strings(self):
        assert _levenshtein("hello", "hello") == 0

    def test_empty_strings(self):
        assert _levenshtein("", "") == 0

    def test_one_empty(self):
        assert _levenshtein("abc", "") == 3
        assert _levenshtein("", "abc") == 3

    def test_single_insertion(self):
        assert _levenshtein("cat", "cats") == 1

    def test_single_deletion(self):
        assert _levenshtein("cats", "cat") == 1

    def test_single_substitution(self):
        assert _levenshtein("cat", "bat") == 1

    def test_completely_different(self):
        assert _levenshtein("abc", "xyz") == 3

    def test_longer_strings(self):
        # "kitten" -> "sitting" = 3 edits
        assert _levenshtein("kitten", "sitting") == 3


class TestFlickerScore:
    def test_identical_outputs_score_zero(self):
        outputs = ["hello world", "hello world", "hello world"]
        assert flicker_score(outputs) == 0.0

    def test_single_output_score_zero(self):
        assert flicker_score(["only one"]) == 0.0

    def test_empty_list_score_zero(self):
        assert flicker_score([]) == 0.0

    def test_completely_different_outputs_high_score(self):
        outputs = ["aaa", "bbb", "ccc"]
        score = flicker_score(outputs)
        assert score > 0.5

    def test_score_between_zero_and_one(self):
        outputs = ["The cat sat on the mat.", "A dog ran in the park.", "Birds fly in the sky."]
        score = flicker_score(outputs)
        assert 0.0 <= score <= 1.0

    def test_two_outputs(self):
        score = flicker_score(["hello", "world"])
        assert 0.0 < score <= 1.0


class TestSemanticSimilarity:
    def test_identical_strings(self):
        assert semantic_similarity("hello world", "hello world") == 1.0

    def test_completely_different(self):
        assert semantic_similarity("cat dog", "sun moon") == 0.0

    def test_partial_overlap(self):
        score = semantic_similarity("the cat sat", "the dog sat")
        assert 0.0 < score < 1.0

    def test_empty_strings(self):
        assert semantic_similarity("", "") == 1.0
