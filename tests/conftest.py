import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from database.db_manager import DatabaseManager


def build_landmarks(eye_opening=0.03, nose_shift=0.0, seed=7):
    rng = np.random.default_rng(seed)
    points = np.column_stack([
        rng.uniform(0.32, 0.68, 478),
        rng.uniform(0.22, 0.78, 478),
        rng.uniform(-0.03, 0.03, 478),
    ])
    fixed = {
        33: (0.36, 0.42, 0.0),
        133: (0.46, 0.42, 0.0),
        362: (0.54, 0.42, 0.0),
        263: (0.64, 0.42, 0.0),
        159: (0.41, 0.42 - eye_opening / 2, 0.0),
        145: (0.41, 0.42 + eye_opening / 2, 0.0),
        386: (0.59, 0.42 - eye_opening / 2, 0.0),
        374: (0.59, 0.42 + eye_opening / 2, 0.0),
        1: (0.50 + nose_shift, 0.54, 0.0),
        234: (0.30, 0.50, 0.0),
        454: (0.70, 0.50, 0.0),
        10: (0.50, 0.20, 0.0),
        152: (0.50, 0.80, 0.0),
    }
    for index, point in fixed.items():
        points[index] = point
    return [tuple(point) for point in points]


@pytest.fixture
def landmarks():
    return build_landmarks()


@pytest.fixture
def liveness_frames():
    neutral = build_landmarks()
    closed = build_landmarks(eye_opening=0.005)
    left = build_landmarks(nose_shift=-0.05)
    right = build_landmarks(nose_shift=0.05)
    return [closed, neutral, left, right, closed, neutral]


@pytest.fixture
def skin_frame():
    rng = np.random.default_rng(3)
    frame = np.empty((480, 640, 3), dtype=np.int16)
    frame[:] = (120, 150, 200)
    frame += rng.integers(-15, 16, size=(480, 640, 1), dtype=np.int16)
    return frame.astype(np.uint8)


@pytest.fixture
def db(tmp_path):
    manager = DatabaseManager(str(tmp_path / "test.db"))
    yield manager
    manager.close()
