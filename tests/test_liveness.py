from conftest import build_landmarks

from core.liveness_detector import LivenessDetector


def test_full_sequence_confirms_live_person(liveness_frames):
    detector = LivenessDetector()
    results = [detector.check(frame) for frame in liveness_frames]
    assert [result["progress"] for result in results] == ["0/4", "1/4", "2/4", "3/4", "3/4", "4/4"]
    assert [result["is_live"] for result in results] == [False] * 5 + [True]


def test_static_face_never_passes(landmarks):
    detector = LivenessDetector()
    for _ in range(200):
        assert not detector.check(landmarks)["is_live"]


def test_closed_eyes_without_opening_are_not_a_blink():
    detector = LivenessDetector()
    closed = build_landmarks(eye_opening=0.005)
    for _ in range(10):
        assert detector.check(closed)["progress"] == "0/4"


def test_wrong_order_does_not_advance(liveness_frames):
    closed, neutral, left, right, _, _ = liveness_frames
    detector = LivenessDetector()
    detector.check(left)
    assert detector.check(right)["progress"] == "0/4"
    detector.check(closed)
    detector.check(neutral)
    assert detector.check(right)["progress"] == "1/4"


def test_missing_face_keeps_progress(liveness_frames):
    detector = LivenessDetector()
    detector.check(liveness_frames[0])
    detector.check(liveness_frames[1])
    result = detector.check(None)
    assert not result["is_live"]
    assert result["progress"] == "1/4"


def test_reset_requires_new_check(liveness_frames):
    detector = LivenessDetector()
    for frame in liveness_frames:
        detector.check(frame)
    assert detector.is_live
    detector.reset()
    assert not detector.check(liveness_frames[1])["is_live"]
