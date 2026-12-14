import os
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from pipeline.video import frame_dedup


def _write(directory, name, value, patch_value=None):
    image = np.full((144, 256, 3), value, dtype=np.uint8)
    if patch_value is not None:
        image[40:100, 80:180] = patch_value  # 장면 일부가 바뀐 프레임
    path = os.path.join(directory, name)
    cv2.imwrite(path, image)
    return path


def _frame(path, t, motion=False):
    return {"frame_path": path, "timestamp": t, "motion_detected": motion}


class DropUnchangedIdleFramesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def test_identical_idle_frames_are_dropped_and_deleted(self):
        frames = [_frame(_write(self.dir, f"{i}.jpg", 100), i * 2.0) for i in range(5)]
        kept, dropped = frame_dedup.drop_unchanged_idle_frames(frames, threshold=1.0)
        self.assertEqual([f["timestamp"] for f in kept], [0.0])
        self.assertEqual(dropped, 4)
        self.assertTrue(os.path.exists(frames[0]["frame_path"]))
        self.assertFalse(os.path.exists(frames[1]["frame_path"]))

    def test_changed_frame_is_kept(self):
        frames = [
            _frame(_write(self.dir, "a.jpg", 100), 0.0),
            _frame(_write(self.dir, "b.jpg", 100), 2.0),
            _frame(_write(self.dir, "c.jpg", 100, patch_value=220), 4.0),
        ]
        kept, dropped = frame_dedup.drop_unchanged_idle_frames(frames, threshold=1.0)
        self.assertEqual([f["timestamp"] for f in kept], [0.0, 4.0])
        self.assertEqual(dropped, 1)

    def test_motion_frames_are_never_dropped(self):
        frames = [_frame(_write(self.dir, f"{i}.jpg", 100), float(i), motion=True) for i in range(4)]
        kept, dropped = frame_dedup.drop_unchanged_idle_frames(frames, threshold=1.0)
        self.assertEqual(len(kept), 4)
        self.assertEqual(dropped, 0)

    def test_compares_with_last_kept_frame_so_slow_drift_accumulates(self):
        # 프레임마다 밝기가 0.6씩 변한다. 직전 프레임과의 차이는 작지만 누적되면 남아야 한다.
        frames = [
            _frame(_write(self.dir, f"{i}.jpg", 100 + round(i * 0.6)), float(i)) for i in range(0, 12)
        ]
        kept, _ = frame_dedup.drop_unchanged_idle_frames(frames, threshold=2.0)
        self.assertGreater(len(kept), 1)

    def test_unreadable_frame_is_kept(self):
        good = _frame(_write(self.dir, "a.jpg", 100), 0.0)
        missing = _frame(os.path.join(self.dir, "missing.jpg"), 2.0)
        kept, dropped = frame_dedup.drop_unchanged_idle_frames([good, missing], threshold=1.0)
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped, 0)

    def test_threshold_zero_disables(self):
        frames = [_frame(_write(self.dir, f"{i}.jpg", 100), float(i)) for i in range(3)]
        kept, dropped = frame_dedup.drop_unchanged_idle_frames(frames, threshold=0)
        self.assertEqual(len(kept), 3)
        self.assertEqual(dropped, 0)

    def test_env_threshold_is_used_and_bad_value_disables(self):
        frames = [_frame(_write(self.dir, f"{i}.jpg", 100), float(i)) for i in range(3)]
        with patch.dict(os.environ, {"IDLE_FRAME_MIN_DIFF": "abc"}):
            kept, dropped = frame_dedup.drop_unchanged_idle_frames(frames)
        self.assertEqual((len(kept), dropped), (3, 0))
        with patch.dict(os.environ, {"IDLE_FRAME_MIN_DIFF": "1.0"}):
            kept, dropped = frame_dedup.drop_unchanged_idle_frames(frames)
        self.assertEqual((len(kept), dropped), (1, 2))


if __name__ == "__main__":
    unittest.main()
