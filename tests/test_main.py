"""Regression checks for landmark migration, startup, and camera cleanup."""

# Use temporary files and fake camera frames to keep tests self-contained.
from io import BytesIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark
import numpy as np

import main


# Build a synthetic face with adjustable eye gaps, lip gap and corner heights.
def face(eyes=0.021, mouth=0.01, smile=0.0, smirk=0.0):
    points = [NormalizedLandmark(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    for top, bottom in ((159, 145), (386, 374)):
        points[top].y = 0.4
        points[bottom].y = 0.4 + eyes
    # The mouth is 0.16 units wide. Express each lift relative to that width.
    points[13].y = 0.6
    points[14].y = 0.6 + mouth
    points[61].x = 0.42
    points[291].x = 0.58
    corner_y = (points[13].y + points[14].y) / 2.0 - smile * 0.16
    points[61].y = points[291].y = corner_y
    points[33].x, points[33].y = 0.35, 0.4
    points[263].x, points[263].y = 0.65, 0.4
    if smirk > 0:
        points[61].y -= smirk * 0.16
    else:
        points[291].y += smirk * 0.16
    return points


# Check which gesture wins when several rules match.
class ReactionTests(unittest.TestCase):
    # Check all five possible outputs, including neutral.
    def test_tasks_api_lists_support_every_reaction(self):
        cases = ((face(), "neutral"),
                 (face(mouth=0.006, smirk=0.12), "smirk"),
                 (face(eyes=0.004, mouth=0.006, smile=0.10), "content"),
                 (face(eyes=0.01), "glare"), (face(mouth=0.09), "tongue"))
        for points, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(main.select_reaction(points), expected)

    # An open mouth overrides closed eyes and raised corners.
    def test_mouth_takes_priority_when_eyes_are_wide(self):
        self.assertEqual(main.select_reaction(face(eyes=0.04, mouth=0.06)), "tongue")
        self.assertEqual(main.select_reaction(face(eyes=0.004, mouth=0.06, smile=0.10)), "tongue")
        self.assertEqual(main.select_reaction(face(mouth=0.06, smirk=0.12)), "tongue")

    # Either side of the mouth can produce a smirk.
    def test_smirk_supports_either_corner_and_precedes_other_closed_mouth_rules(self):
        for eyes in (0.021, 0.010, 0.004):
            for corner in (-0.12, 0.12):
                with self.subTest(eyes=eyes, corner=corner):
                    self.assertEqual(main.select_reaction(face(eyes=eyes, mouth=0.006,
                                                              smirk=corner)), "smirk")

    # Reject slight, symmetric or open-mouth smiles.
    def test_smirk_requires_closed_mouth_lift_and_asymmetry(self):
        cases = ((face(mouth=0.020, smirk=0.12), "neutral"),
                 (face(mouth=0.006, smile=0.10), "neutral"),
                 (face(mouth=0.006, smirk=0.02), "neutral"),
                 (face(mouth=0.006, smile=-0.10, smirk=0.06), "neutral"))
        for points, expected in cases:
            with self.subTest(smile_lifts=main.mouth_corner_lifts(points)):
                self.assertEqual(main.select_reaction(points), expected)

    # Rotate every point to simulate leaning the head.
    def test_head_tilt_alone_is_not_smirk_and_true_smirk_survives_tilt(self):
        import math
        for smirk, expected in ((0.0, "neutral"), (0.12, "smirk")):
            points = face(mouth=0.006, smirk=smirk)
            angle, scale = 0.30, 1.0
            for point in points:
                x, y = point.x - 0.5, point.y - 0.5
                point.x = 0.5 + scale * (x * math.cos(angle) - y * math.sin(angle))
                point.y = 0.5 + scale * (x * math.sin(angle) + y * math.cos(angle))
            with self.subTest(smirk=smirk):
                self.assertEqual(main.select_reaction(points), expected)

    # Without a valid eye line, skip the smirk calculation.
    def test_missing_eye_axis_does_not_trigger_smirk(self):
        points = face(mouth=0.006, smirk=0.12)
        points[263].x, points[263].y = points[33].x, points[33].y
        self.assertEqual(main.select_reaction(points), "neutral")

    # Both eyes must close while the lips form a smile.
    def test_content_requires_smile_and_closed_mouth_and_both_eyes(self):
        cases = (
            (face(eyes=0.004, mouth=0.006), "glare"),
            (face(eyes=0.021, mouth=0.006, smile=0.10), "neutral"),
            (face(eyes=0.004, mouth=0.020, smile=0.10), "glare"),
        )
        for points, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(main.select_reaction(points), expected)
        wink = face(eyes=0.004, mouth=0.006, smile=0.10)
        wink[374].y = wink[386].y + 0.020
        self.assertNotEqual(main.select_reaction(wink), "content")

    # Keep the original four pictures and leave neutral empty.
    def test_wide_eyes_do_not_trigger_removed_reaction(self):
        self.assertEqual(main.select_reaction(face(eyes=0.04)), "neutral")
        self.assertNotIn("shock", main.CAT_FILES)
        self.assertEqual(main.CAT_FILES["content"], "cat-content.png")
        self.assertEqual(main.CAT_FILES["smirk"], "cat-smirk.png")
        self.assertNotIn("neutral", main.CAT_FILES)

    # Move the face farther away and tilt it.
    def test_content_smile_handles_tilt_and_scale(self):
        import math
        points = face(eyes=0.004, mouth=0.006, smile=0.10)
        angle, scale = 0.20, 0.70
        for point in points:
            x, y = point.x - 0.5, point.y - 0.5
            point.x = 0.5 + scale * (x * math.cos(angle) - y * math.sin(angle))
            point.y = 0.5 + scale * (x * math.sin(angle) + y * math.cos(angle))
        self.assertEqual(main.select_reaction(points), "content")

    # Coincident mouth corners cannot establish a smile.
    def test_missing_mouth_width_cannot_trigger_content(self):
        points = face(eyes=0.004, mouth=0.006, smile=0.10)
        points[291].x, points[291].y = points[61].x, points[61].y
        self.assertEqual(main.select_reaction(points), "glare")

    # Handle both empty detector results.
    def test_missing_face_is_neutral(self):
        self.assertEqual(main.select_reaction(None), "neutral")
        self.assertEqual(main.select_reaction([]), "neutral")

    # A short blink should disappear before the hold time expires.
    def test_brief_blink_does_not_change_cat(self):
        stabilizer = main.ReactionFilter()
        self.assertEqual(stabilizer.update("glare", 1.0), "neutral")
        self.assertEqual(stabilizer.update("neutral", 1.1), "neutral")
        self.assertEqual(stabilizer.update("content", 1.2), "neutral")
        self.assertEqual(stabilizer.update("content", 1.5), "content")
        self.assertEqual(stabilizer.reset(), "neutral")


# Test startup without relying on a network connection.
class StartupTests(unittest.TestCase):
    # Disable installed packages to test standalone help.
    def test_help_does_not_require_runtime_packages(self):
        import subprocess
        import sys
        result = subprocess.run([sys.executable, "-I", "-S", main.__file__, "--help"],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--landmarks", result.stdout)

    # Show a repair command when the packages are absent.
    def test_missing_dependency_reports_repair_command_without_traceback(self):
        import subprocess
        import sys
        result = subprocess.run([sys.executable, "-I", "-S", main.__file__, "--check"],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 1)
        self.assertIn("pip install -r", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    # Launch from another folder to check image paths and dimensions.
    def test_assets_load_from_another_working_directory(self):
        import os
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                cats = main.load_cat_images()
                self.assertEqual(set(cats), set(main.CAT_FILES))
                self.assertTrue(all(image.shape == (480, 640, 3) for image in cats.values()))
            finally:
                os.chdir(original)

    # Simulate a connection failure and check for leftover files.
    def test_failed_download_preserves_target_and_removes_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "model.task"
            with patch.object(main, "MODEL_PATH", target), \
                 patch.object(main.urllib.request, "urlopen", side_effect=OSError("offline")):
                with self.assertRaisesRegex(OSError, "offline"):
                    main.ensure_face_landmarker_model()
            self.assertEqual(list(Path(directory).iterdir()), [])

    # Only a complete download should reach the model path.
    def test_completed_download_is_published(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "model.task"
            with patch.object(main, "MODEL_PATH", target), \
                 patch.object(main.urllib.request, "urlopen", return_value=BytesIO(b"model")):
                main.ensure_face_landmarker_model()
            self.assertEqual(target.read_bytes(), b"model")
            self.assertEqual(list(Path(directory).iterdir()), [target])


# Exercise camera failures and display behavior with simulated devices.
class CameraTests(unittest.TestCase):
    # Distinguish a covered lens from a normal image.
    def test_dark_frame_warning_distinguishes_normal_images(self):
        self.assertTrue(main.frame_is_dark(np.zeros((48, 64, 3), dtype=np.uint8)))
        self.assertFalse(main.frame_is_dark(np.full((48, 64, 3), 100, dtype=np.uint8)))

    # Count the dots drawn in each preview mode.
    def test_landmark_modes_preserve_full_overlay_as_an_option(self):
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        for mode, count in (("key", 6), ("full", 478), ("none", 0)):
            with self.subTest(mode=mode), patch.object(main.cv2, "circle") as circle:
                main.draw_landmarks(frame, face(), mode)
                self.assertEqual(circle.call_count, count)

    # Try a second driver if the first delivers no frames.
    def test_camera_that_opens_without_frames_is_released_before_fallback(self):
        failed = MagicMock()
        failed.read.return_value = (False, None)
        working = MagicMock()
        working.read.return_value = (True, np.zeros((48, 64, 3), dtype=np.uint8))
        with patch.object(main.os, "name", "nt"), \
             patch.object(main.cv2, "VideoCapture", side_effect=[failed, working]), \
             patch.object(main.time, "sleep"):
            camera, frame = main.open_camera()
        self.assertIs(camera, working)
        failed.release.assert_called_once()
        working.release.assert_not_called()
        self.assertEqual(frame.shape, (48, 64, 3))

    # Fail the check when every frame is black.
    def test_black_camera_check_reports_failure_and_releases_device(self):
        camera = MagicMock()
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        landmarker = MagicMock()
        landmarker.detect_for_video.return_value = SimpleNamespace(face_landmarks=[])
        with patch.object(main, "open_camera", return_value=(camera, frame)):
            self.assertEqual(main.run_camera(landmarker, {}, duration=0.000001,
                                             show_windows=False), 1)
        camera.release.assert_called_once()

    # Release the camera even when the model fails.
    def test_camera_is_released_after_inference_error(self):
        camera = MagicMock()
        landmarker = MagicMock()
        landmarker.detect_for_video.side_effect = RuntimeError("inference failed")
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        with patch.object(main, "open_camera", return_value=(camera, frame)):
            with self.assertRaisesRegex(RuntimeError, "inference failed"):
                main.run_camera(landmarker, {}, show_windows=False)
        camera.release.assert_called_once()

    def preview(self, detections, cats=None):
        # Simulate one frame per detection, then press Escape on the last frame.
        frame = np.full((48, 64, 3), 100, dtype=np.uint8)
        camera = MagicMock()
        camera.read.return_value = (True, frame)
        model = MagicMock()
        model.detect_for_video.side_effect = [
            SimpleNamespace(face_landmarks=[points] if points else [])
            for points in detections
        ]
        keys = [-1] * (len(detections) - 1) + [27]

        # Record both windows without opening them or using a physical webcam.
        with (
            patch.object(main, "open_camera", return_value=(camera, frame)),
            patch.object(main.cv2, "namedWindow"),
            patch.object(main.cv2, "moveWindow"),
            patch.object(main.cv2, "imshow") as display,
            patch.object(main.cv2, "waitKey", side_effect=keys),
            patch.object(main, "windows_are_open", return_value=True),
            patch.object(main.cv2, "destroyAllWindows") as close,
        ):
            self.assertEqual(main.run_camera(model, cats or {}), 0)

        # Check cleanup and count webcam updates before returning the cat images.
        camera.release.assert_called_once()
        close.assert_called_once()
        calls = [call.args for call in display.call_args_list]
        self.assertEqual(sum(name == main.FACE_WINDOW for name, _ in calls), len(keys))
        return [image for name, image in calls if name == main.CAT_WINDOW]

    # A visible face should get its landmark overlay.
    def test_face_detected_frame_draws_tasks_landmarks(self):
        with patch.object(main, "draw_landmarks") as draw:
            self.preview([face()])
            draw.assert_called_once()

    # Three identical frames need only one cat update.
    def test_unchanged_reaction_does_not_redraw_cat(self):
        self.assertEqual(len(self.preview([face()] * 3)), 1)

    # A neutral expression starts with a black panel.
    def test_neutral_displays_a_blank_canvas_without_a_default_cat(self):
        blank, = self.preview([face()])
        self.assertEqual(blank.shape, (480, 640, 3))
        self.assertFalse(blank.any())

    # Advance the clock to test the transition from a visible cat to a blank panel.
    def test_neutral_or_missing_face_clears_previous_cat_immediately(self):
        cat = np.ones((480, 640, 3), dtype=np.uint8)
        for next_face in (face(), None):
            with patch.object(main.time, "monotonic", side_effect=[0, 1, 1.25, 1.5]):
                initial, shown, blank = self.preview([face(smirk=0.12), face(smirk=0.12), next_face], {"smirk": cat})
                self.assertFalse(initial.any())
                self.assertIs(shown, cat)
                self.assertFalse(blank.any())

    # A camera-only check should skip loading the pictures.
    def test_headless_check_does_not_load_display_assets(self):
        with patch.object(main, "load_cat_images") as load, \
             patch.object(main, "create_face_landmarker"), \
             patch.object(main, "run_camera", return_value=0) as run:
            self.assertEqual(main.main(main.parse_args(["--check-camera"])), 0)
        load.assert_not_called()
        self.assertFalse(run.call_args.kwargs["show_windows"])


# Run the suite when invoked as a module.
if __name__ == "__main__":
    unittest.main()
