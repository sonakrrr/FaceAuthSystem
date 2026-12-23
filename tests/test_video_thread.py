import numpy as np
import pytest
from conftest import build_landmarks

import gui.video_thread as video_module
from core.anthropometry import AnthropometryAnalyzer


class FakeExtractor:
    def __init__(self):
        self.script = []
        self.released = False

    def process_frame(self, frame):
        return self.script.pop(0)

    def draw_landmarks(self, frame, landmarks):
        return frame

    def release(self):
        self.released = True


class FakeCapture:
    def __init__(self, frames, opened=True):
        self.frames = list(frames)
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        if self.frames:
            return True, self.frames.pop(0)
        return False, None

    def release(self):
        self.released = True


@pytest.fixture
def thread(db, monkeypatch):
    monkeypatch.setattr(video_module, "FaceMeshExtractor", FakeExtractor)
    return video_module.VideoThread(db)


@pytest.fixture
def play(thread, skin_frame, monkeypatch):
    def run(script):
        capture = FakeCapture([skin_frame.copy() for _ in script])
        thread.extractor.script = list(script)
        monkeypatch.setattr(video_module.cv2, "VideoCapture", lambda index: capture)
        thread.run()
        return capture
    return run


@pytest.fixture
def results(thread):
    received = []
    thread.auth_result.connect(lambda ok, eu, cos: received.append((ok, eu, cos)))
    return received


def embedding_of(landmarks):
    return AnthropometryAnalyzer().extract_embedding(landmarks)


def test_registration_saves_profile_after_liveness_and_thirty_frames(thread, play, db, liveness_frames):
    thread.start_registration("Sofia")
    play(liveness_frames + [build_landmarks()] * 28)
    assert not db.user_exists("Sofia")
    play([build_landmarks()])
    assert db.user_exists("Sofia")
    assert thread.mode == thread.MODE_IDLE
    np.testing.assert_allclose(db.get_user("Sofia"), embedding_of(build_landmarks()), rtol=1e-5)


def test_registered_user_is_accepted_and_logged_once(thread, play, db, results, liveness_frames):
    db.save_user("Sofia", embedding_of(build_landmarks()))
    thread.start_auth("Sofia")
    play(liveness_frames + [build_landmarks()] * 5)
    assert len(results) == 6
    assert all(ok for ok, _, _ in results)
    assert [entry["success"] for entry in db.get_auth_log("Sofia")] == [True]


def test_other_face_is_denied(thread, play, db, results, liveness_frames):
    db.save_user("Sofia", embedding_of(build_landmarks(seed=99)))
    thread.start_auth("Sofia")
    play(liveness_frames + [build_landmarks()] * 5)
    assert results
    assert not any(ok for ok, _, _ in results)
    assert db.get_auth_log("Sofia") == []
    thread.set_idle()
    assert [entry["success"] for entry in db.get_auth_log("Sofia")] == [False]


def test_no_decision_without_liveness(thread, play, db, results):
    db.save_user("Sofia", embedding_of(build_landmarks()))
    thread.start_auth("Sofia")
    play([build_landmarks()] * 40)
    assert results == []


def test_no_decision_without_face(thread, play, db, results):
    db.save_user("Sofia", embedding_of(build_landmarks()))
    thread.start_auth("Sofia")
    play([None] * 10)
    assert results == []


def test_every_frame_is_sent_to_window(thread, play):
    images = []
    thread.frame_ready.connect(images.append)
    capture = play([None, build_landmarks(), None])
    assert len(images) == 3
    assert (images[0].width(), images[0].height()) == (640, 480)
    assert capture.released
    assert thread.extractor.released


def test_unavailable_camera_reports_error(thread, monkeypatch):
    errors = []
    thread.error_occurred.connect(errors.append)
    monkeypatch.setattr(video_module.cv2, "VideoCapture", lambda index: FakeCapture([], opened=False))
    thread.run()
    assert len(errors) == 1
    assert "camera" in errors[0]


def test_thresholds_reach_matcher(thread):
    thread.update_thresholds(0.2, 0.95)
    assert thread.matcher.euclidean_threshold == 0.2
    assert thread.matcher.cosine_threshold == 0.95
