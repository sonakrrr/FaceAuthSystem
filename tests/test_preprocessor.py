import numpy as np

from core.preprocessor import ImagePreprocessor


def test_shape_is_kept_and_source_is_not_changed(skin_frame, landmarks):
    original = skin_frame.copy()
    result = ImagePreprocessor().process(skin_frame, landmarks)
    assert result.shape == skin_frame.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(skin_frame, original)


def test_works_without_face(skin_frame):
    assert ImagePreprocessor().process(skin_frame).shape == skin_frame.shape


def test_clahe_increases_contrast_of_dim_image():
    ramp = np.linspace(100, 120, 640).astype(np.uint8)
    frame = np.repeat(np.tile(ramp, (480, 1))[:, :, None], 3, axis=2)
    assert ImagePreprocessor().process(frame).std() > frame.std()
