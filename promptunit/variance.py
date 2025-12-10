"""
Variance / flicker scoring for prompt outputs.

The flicker score measures how much outputs differ from each other
across a set of runs.  A score of 0.0 means all outputs are identical;
1.0 means every output is completely different.

Algorithm
---------
We use normalised pairwise Levenshtein distance averaged over all
unique pairs.  This is O(n^2 * L) where n is the number of outputs
and L is the average output length — acceptable for typical test
suite sizes (< 50 inputs).
"""

from __future__ import annotations

from typing import List


def _levenshtein(a: str, b: str) -> int:
    """Compute the Levenshtein edit distance between two strings.

    Uses the standard dynamic-programming approach with O(min(|a|,|b|))
    space optimisation.

    Parameters
    ----------
    a, b:
        Input strings to compare.

    Returns
    -------
    int
        Minimum number of single-character edits to transform *a* into *b*.
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    # Keep only two rows to save memory
    prev = list(range(len(b) + 1))
    curr = [0] * (len(b) + 1)

    for i, ca in enumerate(a, 1):
        curr[0] = i
        for j, cb in enumerate(b, 1):
            if ca == cb:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev, curr = curr, prev

    return prev[len(b)]


def flicker_score(outputs: List[str]) -> float:
    """Compute a normalised flicker score for a list of outputs.

    Parameters
    ----------
    outputs:
        List of raw LLM output strings to compare.

    Returns
    -------
    float
        Score in [0.0, 1.0].  0.0 = all identical, 1.0 = maximally different.
        Returns 0.0 for fewer than two outputs.
    """
    if len(outputs) < 2:
        return 0.0

    total_dist = 0.0
    total_max  = 0.0
    pairs      = 0

    for i in range(len(outputs)):
        for j in range(i + 1, len(outputs)):
            a, b = outputs[i], outputs[j]
            dist = _levenshtein(a, b)
            max_len = max(len(a), len(b), 1)
            total_dist += dist / max_len
            total_max  += 1.0
            pairs      += 1

    return round(total_dist / total_max, 4) if total_max > 0 else 0.0


def semantic_similarity(a: str, b: str) -> float:
    """Compute a simple word-overlap similarity score between two strings.

    This is a lightweight alternative to embedding-based similarity that
    requires no external dependencies.  Uses Jaccard similarity on word sets.

    Parameters
    ----------
    a, b:
        Strings to compare.

    Returns
    -------
    float
        Score in [0.0, 1.0].  1.0 = identical word sets.
    """
    words_a = set(a.lower().split())
    words_b = set(b.lower().split())
    if not words_a and not words_b:
        return 1.0
    intersection = words_a & words_b
    union = words_a | words_b
    return round(len(intersection) / len(union), 4) if union else 0.0
