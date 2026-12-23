import numpy as np
import pytest

from core.anthropometry import AnthropometryAnalyzer


@pytest.fixture
def analyzer():
    return AnthropometryAnalyzer()


def test_embedding_has_twenty_float32_features(analyzer, landmarks):
    embedding = analyzer.extract_embedding(landmarks)
    assert embedding.shape == (20,)
    assert embedding.dtype == np.float32
    assert len(analyzer.get_feature_names()) == 20


def test_feature_is_ratio_to_inner_eye_distance(analyzer, landmarks):
    embedding = analyzer.extract_embedding(landmarks)
    names = analyzer.get_feature_names()
    assert embedding[names.index("left_eye_width")] == pytest.approx(0.10 / 0.08, rel=1e-5)
    assert embedding[names.index("face_height")] == pytest.approx(0.60 / 0.08, rel=1e-5)


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_embedding_does_not_depend_on_scale(analyzer, landmarks, scale):
    scaled = [(x * scale, y * scale, z * scale) for x, y, z in landmarks]
    np.testing.assert_allclose(
        analyzer.extract_embedding(scaled),
        analyzer.extract_embedding(landmarks),
        rtol=1e-5,
    )


def test_embedding_does_not_depend_on_position(analyzer, landmarks):
    moved = [(x + 0.1, y - 0.05, z + 0.02) for x, y, z in landmarks]
    np.testing.assert_allclose(
        analyzer.extract_embedding(moved),
        analyzer.extract_embedding(landmarks),
        rtol=1e-5,
    )


def test_missing_or_incomplete_landmarks_give_none(analyzer, landmarks):
    assert analyzer.extract_embedding(None) is None
    assert analyzer.extract_embedding(landmarks[:467]) is None


def test_zero_base_distance_gives_none(analyzer, landmarks):
    landmarks[362] = landmarks[133]
    assert analyzer.extract_embedding(landmarks) is None
