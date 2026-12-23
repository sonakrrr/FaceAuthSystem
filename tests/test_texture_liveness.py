import numpy as np

from core.texture_liveness import TextureLivenessDetector


def test_textured_skin_is_accepted(skin_frame, landmarks):
    assert not TextureLivenessDetector().check_texture(skin_frame, landmarks)["is_spoof"]


def test_flat_image_is_rejected_as_blur(landmarks):
    frame = np.full((480, 640, 3), (120, 150, 200), dtype=np.uint8)
    result = TextureLivenessDetector().check_texture(frame, landmarks)
    assert result["is_spoof"]
    assert result["is_blur_anomaly"]
    assert not result["is_color_anomaly"]


def test_unnatural_color_is_rejected(skin_frame, landmarks):
    blue = skin_frame[:, :, ::-1].copy()
    result = TextureLivenessDetector().check_texture(blue, landmarks)
    assert result["is_spoof"]
    assert result["is_color_anomaly"]


def test_dark_image_uses_lower_threshold():
    detector = TextureLivenessDetector()
    assert detector.self_calibrated_threshold(np.full((10, 10), 30)) == 20.0
    assert detector.self_calibrated_threshold(np.full((10, 10), 120)) == 35.0
