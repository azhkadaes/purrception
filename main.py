"""Purrception matches your webcam expressions to cat pictures."""

# Parse the command line before loading the computer vision libraries.
import argparse
import math
import os
from pathlib import Path
import sys
import time
import urllib.request


def parse_args(argv=None):
    # Normal use needs no options. The checks help diagnose setup and camera problems.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Camera number, starting at 0")
    parser.add_argument("--backend", choices=["auto", "msmf", "dshow"], default="auto")
    parser.add_argument("--landmarks", choices=["key", "full", "none"], default="key")
    parser.add_argument("--duration", type=float, default=0, help="Stop after this many seconds")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check", action="store_true", help="Test images and model offline if cached")
    checks.add_argument("--check-camera", action="store_true", help="Test camera without windows")
    args = parser.parse_args(argv)
    if args.camera < 0 or args.duration < 0 or not math.isfinite(args.duration):
        parser.error("Use a nonnegative camera number and a finite, nonnegative duration.")
    return args


# Allow --help to work even before installation.
if __name__ == "__main__":
    options = parse_args()

# OpenCV handles the webcam, MediaPipe finds the face, and NumPy holds the pixels.
try:
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import vision
except ImportError as error:
    sys.exit(f"Purrception: {error}\nRun python -m pip install -r requirements.txt")

# Find files relative to this script so the app works from any directory.
ASSETS = Path(__file__).resolve().parent / "assets"
MODEL_PATH = ASSETS / "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
CAT_FILES = {
    "tongue": "cat-tongue.jpeg",
    "smirk": "cat-smirk.png",
    "content": "cat-content.png",
    "glare": "cat-glare.jpeg",
}
FACE_WINDOW = "Purrception - Webcam"
CAT_WINDOW = "Purrception - Cat"


def ensure_face_landmarker_model():
    # Reuse the model after the first successful download.
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size:
        return

    # Read the small model completely before putting it in the cache.
    print("Downloading the face model...")
    with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
        data = response.read()
    if not data:
        raise RuntimeError("Empty model download. Please try again.")
    temp = MODEL_PATH.with_suffix(".part")
    try:
        temp.write_bytes(data)
        temp.replace(MODEL_PATH)
    finally:
        temp.unlink(missing_ok=True)


def create_face_landmarker():
    # Video mode tracks one face across consecutive frames.
    ensure_face_landmarker_model()
    settings = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
    )
    return vision.FaceLandmarker.create_from_options(settings)


def load_cat_images():
    # Resize each picture once, leaving dark margins to preserve its proportions.
    cats = {}
    for name, filename in CAT_FILES.items():
        image = cv2.imread(str(ASSETS / filename))
        if image is None:
            raise RuntimeError(f"Cannot read assets/{filename}")
        height, width = image.shape[:2]
        scale = min(640 / width, 480 / height)
        w, h = round(width * scale), round(height * scale)
        x, y = (640 - w) // 2, (480 - h) // 2
        canvas = np.full((480, 640, 3), 24, dtype=np.uint8)
        canvas[y:y+h, x:x+w] = cv2.resize(image, (w, h))
        cats[name] = canvas
    return cats


def mouth_corner_lifts(points):
    # The outer eyes define the head's tilt. Use mouth width as the unit of distance.
    eye1, eye2 = points[33], points[263]
    left, right = points[61], points[291]
    width = math.hypot(right.x - left.x, right.y - left.y)
    dx, dy = eye2.x - eye1.x, eye2.y - eye1.y
    if width < 0.0001 or math.hypot(dx, dy) < 0.0001:
        return 0, 0

    # Rotate the height measurement with the head so leaning sideways isn't a smirk.
    angle = math.atan2(dy, dx)
    center_x = (points[13].x + points[14].x) / 2
    center_y = (points[13].y + points[14].y) / 2

    def lift(corner):
        # Image coordinates increase downward, so a raised corner has a smaller y.
        up = (center_y - corner.y) * math.cos(angle)
        tilt = (center_x - corner.x) * math.sin(angle)
        return (up - tilt) / width

    return lift(left), lift(right)


def select_reaction(points):
    # A missing face clears the cat. An open mouth wins over all eye gestures.
    if not points:
        return "neutral"
    mouth = abs(points[13].y - points[14].y)
    if mouth > 0.03:
        return "tongue"

    # MediaPipe expresses eyelid gaps as fractions of the frame height.
    left_eye = abs(points[159].y - points[145].y)
    right_eye = abs(points[386].y - points[374].y)

    # With lips together, look for a one-sided smile first, then a sleepy smile.
    if mouth <= 0.012:
        left, right = mouth_corner_lifts(points)
        if max(left, right) >= 0.06 and abs(left - right) >= 0.05:
            return "smirk"
        if max(left_eye, right_eye) <= 0.008 and (left + right) / 2 >= 0.04:
            return "content"

    # A squint on its own triggers the glare.
    if (left_eye + right_eye) / 2 < 0.018:
        return "glare"
    return "neutral"


class ReactionFilter:
    # Keep the current cat while a new expression settles.
    def __init__(self):
        self.reset()

    def reset(self):
        # Clear immediately when the face disappears or relaxes.
        self.current = self.candidate = "neutral"
        self.since = 0
        return self.current

    def update(self, reaction, now):
        # Neutral needs no delay, even when a cat is already visible.
        if reaction == "neutral":
            return self.reset()

        # Ignore brief blinks by waiting 180 milliseconds before switching cats.
        if reaction != self.candidate:
            self.candidate = reaction
            self.since = now
        if now - self.since >= 0.18:
            self.current = reaction
        return self.current


def read_camera_frame(camera):
    # Give the camera a few chances to warm up.
    for _ in range(5):
        ok, frame = camera.read()
        if ok and frame is not None and frame.size:
            return frame
        time.sleep(0.05)
    raise RuntimeError("Camera stopped sending frames.")


def open_camera(index=0, backend="auto"):
    # Windows cameras sometimes work with only one of these drivers.
    drivers = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW}
    choices = [cv2.CAP_ANY]
    if backend != "auto":
        choices = [drivers[backend]]
    elif os.name == "nt":
        choices = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]

    # A driver is usable only when it delivers an actual frame.
    for driver in choices:
        camera = cv2.VideoCapture(index, driver)
        try:
            if camera.isOpened():
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                return camera, read_camera_frame(camera)
        except (RuntimeError, cv2.error):
            pass
        camera.release()
    raise RuntimeError(f"Cannot read camera {index}. Close other camera apps or try --camera 1.")


def frame_is_dark(frame):
    # Sample a grid of pixels to spot a covered lens.
    return frame[::16, ::16].mean() < 1


def draw_landmarks(frame, points, mode):
    # Show only the lips and eyelids by default. Convert fractions to pixels.
    if mode == "none":
        return
    if mode == "key":
        points = [points[i] for i in (13, 14, 145, 159, 374, 386)]
    height, width = frame.shape[:2]
    for point in points:
        position = int(point.x * width), int(point.y * height)
        cv2.circle(frame, position, 1, (150, 190, 150), -1, cv2.LINE_AA)


def windows_are_open():
    # OpenCV can raise an error when a window has already been closed.
    try:
        return all(cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
                   for name in (FACE_WINDOW, CAT_WINDOW))
    except cv2.error:
        return False


def detect_face(landmarker, frame, timestamp):
    # Convert OpenCV's blue-first pixels to the red-first format MediaPipe expects.
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, timestamp)
    return result.face_landmarks[0] if result.face_landmarks else []


def show_preview(frame, points, landmarks, dark, reaction):
    # Explain blank previews and label the current expression.
    label = "Check the lens" if dark else "No face detected"
    if points:
        draw_landmarks(frame, points, landmarks)
        label = reaction
    cv2.putText(frame, f"{label}   |   Q or Esc to quit", (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.imshow(FACE_WINDOW, frame)


def run_camera(landmarker, cats, camera_index=0, backend="auto", duration=0,
               show_windows=True, landmarks="key"):
    # Start with no cat and keep track of whether the camera ever returns light.
    stabilizer = ReactionFilter()
    previous = None
    all_dark = True
    timestamp = -1
    frames = faces = 0
    camera, frame = open_camera(camera_index, backend)
    try:
        # Place the mirrored preview and cat side by side.
        if show_windows:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            for name, x in [(FACE_WINDOW, 30), (CAT_WINDOW, 700)]:
                cv2.namedWindow(name)
                cv2.moveWindow(name, x, 60)

        # MediaPipe needs strictly increasing timestamps in milliseconds.
        start = time.monotonic()
        while True:
            now = time.monotonic()
            timestamp = max(timestamp + 1, int(now * 1000))
            frame = cv2.flip(frame, 1)
            points = detect_face(landmarker, frame, timestamp)
            dark = frame_is_dark(frame)
            all_dark = all_dark and dark
            frames += 1
            faces += bool(points)

            # Camera checks skip all drawing and keyboard handling.
            if show_windows:
                reaction = stabilizer.update(select_reaction(points), now)
                show_preview(frame, points, landmarks, dark, reaction)
                if reaction != previous:
                    cv2.imshow(CAT_WINDOW, blank if reaction == "neutral" else cats[reaction])
                    previous = reaction

                # Stop when the user presses Q or Escape or closes either window.
                if cv2.waitKey(1) in (27, ord("q"), ord("Q")) or not windows_are_open():
                    break

            # Timed runs end without requiring a key press.
            if duration and time.monotonic() - start >= duration:
                break
            frame = read_camera_frame(camera)
    finally:
        # Always release the webcam, even if detection fails.
        camera.release()
        if show_windows:
            cv2.destroyAllWindows()

    # Report what the camera actually saw during the run.
    print(f"Face detected in {faces} of {frames} frames.")
    if all_dark and not faces:
        print("Camera image is black. Check the privacy shutter.")
        return 1
    return 0


def main(args):
    # The camera check needs no pictures. The setup check needs no webcam.
    cats = {} if args.check_camera else load_cat_images()
    with create_face_landmarker() as model:
        if args.check:
            detect_face(model, np.zeros((256, 256, 3), dtype=np.uint8), 0)
            print(f"Purrception ready. Tested {len(cats)} cats and the face model.")
            return 0

        # Give the camera test a five-second default. Normal runs continue until quit.
        duration = args.duration or (5 if args.check_camera else 0)
        return run_camera(model, cats, args.camera, args.backend, duration,
                          show_windows=not args.check_camera, landmarks=args.landmarks)


# Keep terminal errors short and let Ctrl+C stop the app cleanly.
if __name__ == "__main__":
    try:
        sys.exit(main(options))
    except KeyboardInterrupt:
        print("Purrception stopped.")
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        sys.exit(f"Purrception: {error}")
