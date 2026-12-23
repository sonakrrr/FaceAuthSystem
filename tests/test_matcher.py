import numpy as np
import pytest

from core.matcher import BiometricMatcher


@pytest.fixture
def matcher():
    return BiometricMatcher()


def test_same_vector_is_accepted(matcher):
    vector = np.linspace(0.5, 2.0, 20, dtype=np.float32)
    result = matcher.verify(vector, vector)
    assert result["authenticated"]
    assert result["euclidean"] == 0.0
    assert result["cosine"] == pytest.approx(1.0)


def test_metrics_match_manual_calculation(matcher):
    a = np.array([3.0, 0.0])
    b = np.array([0.0, 4.0])
    assert matcher.euclidean_distance(a, b) == pytest.approx(5.0)
    assert matcher.cosine_similarity(a, b) == pytest.approx(0.0)


@pytest.mark.parametrize("shift, accepted", [(0.34, True), (0.36, False)])
def test_euclidean_threshold(matcher, shift, accepted):
    reference = np.ones(20)
    current = reference.copy()
    current[0] += shift
    assert matcher.verify(current, reference)["authenticated"] is accepted


def test_both_metrics_must_pass(matcher):
    result = matcher.verify(np.array([0.1, 0.0]), np.array([0.0, 0.1]))
    assert result["eu_passed"]
    assert not result["cos_passed"]
    assert not result["authenticated"]


def test_missing_vector_is_rejected(matcher):
    vector = np.ones(20)
    assert not matcher.verify(None, vector)["authenticated"]
    assert not matcher.verify(vector, None)["authenticated"]


def test_zero_vector_is_rejected(matcher):
    zero = np.zeros(20)
    assert matcher.cosine_similarity(zero, zero) == 0.0
    assert not matcher.verify(zero, zero)["authenticated"]


def test_thresholds_can_change_at_runtime(matcher):
    reference = np.ones(20)
    current = reference.copy()
    current[0] += 0.3
    assert matcher.verify(current, reference)["authenticated"]
    matcher.update_thresholds(euclidean_threshold=0.2)
    assert not matcher.verify(current, reference)["authenticated"]
    assert matcher.cosine_threshold == 0.92
