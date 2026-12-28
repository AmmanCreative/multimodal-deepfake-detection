"""Find, follow and crop the main face in a video."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

DETECTOR_FILE = Path(__file__).parents[1] / "assets" / "face_detection_yunet_2023mar.onnx"
FACE_SIZE = 256  # larger than the 224 model input, so training can use random crops
MARGIN = 1.3  # keeps the face edge, where blending marks appear
_DETECT_SIDE = 640

Frame = NDArray[np.uint8]
Box = tuple[float, float, float, float]  # x, y, width, height
Detect = Callable[[Frame], list[Box]]


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int


def yunet() -> Detect:
    """OpenCV's small YuNet detector, run on a reduced copy of large frames."""
    detector = cv2.FaceDetectorYN.create(str(DETECTOR_FILE), "", (320, 320), 0.6)

    def detect(frame: Frame) -> list[Box]:
        height, width = frame.shape[:2]
        scale = min(1.0, _DETECT_SIDE / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        detector.setInputSize(size)
        found = detector.detect(small)[1]
        if found is None:
            return []
        return [tuple(float(v) / scale for v in face[:4]) for face in found]  # type: ignore[misc]

    return detect


def read_frames(path: Path, count: int) -> tuple[list[Frame], VideoInfo]:
    """``count`` frames (BGR), evenly spaced through the video."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("cannot open video")
        info = VideoInfo(
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            float(capture.get(cv2.CAP_PROP_FPS)),
            int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
        if info.frames < 1:
            raise ValueError("video reports no frames")
        wanted = {int((i + 0.5) * info.frames / count) for i in range(count)}
        frames: list[Frame] = []
        for index in range(max(wanted) + 1):
            if not capture.grab():
                break
            if index in wanted:
                ok, frame = capture.retrieve()
                if ok:
                    frames.append(np.asarray(frame, dtype=np.uint8))
    finally:
        capture.release()
    if not frames:
        raise ValueError("no frame could be decoded")
    return frames, info


def _overlap(a: Box, b: Box) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    shared = max(0.0, right - left) * max(0.0, bottom - top)
    return shared / (a[2] * a[3] + b[2] * b[3] - shared)


def choose_face(boxes: list[Box], previous: Box | None) -> Box | None:
    """The face overlapping the previous one, otherwise the largest."""
    if not boxes:
        return None
    if previous is not None:
        best = max(boxes, key=lambda b: _overlap(b, previous))
        if _overlap(best, previous) > 0.1:
            return best
    return max(boxes, key=lambda b: b[2] * b[3])


def crop_face(frame: Frame, box: Box) -> Frame:
    """A square crop around the face, padded by repeating edge pixels if needed."""
    x, y, width, height = box
    side = max(2, round(max(width, height) * MARGIN))
    left, top = round(x + width / 2 - side / 2), round(y + height / 2 - side / 2)
    pad = max(0, -left, -top, left + side - frame.shape[1], top + side - frame.shape[0])
    if pad:
        frame = np.asarray(
            cv2.copyMakeBorder(frame, pad, pad, pad, pad, cv2.BORDER_REPLICATE), dtype=np.uint8
        )
        left, top = left + pad, top + pad
    square = frame[top : top + side, left : left + side]
    method = cv2.INTER_AREA if side > FACE_SIZE else cv2.INTER_CUBIC
    resized = cv2.resize(square, (FACE_SIZE, FACE_SIZE), interpolation=method)
    return np.asarray(resized, dtype=np.uint8)


def extract_faces(
    path: Path, count: int, output_dir: Path, detect: Detect
) -> tuple[list[Path], dict[str, Any]]:
    """Save up to ``count`` face crops as PNG and describe the video."""
    frames, info = read_frames(path, count)
    output_dir.mkdir(parents=True, exist_ok=True)
    files, sizes = [], []
    previous: Box | None = None
    for i, frame in enumerate(frames):
        box = choose_face(detect(frame), previous)
        if box is None:
            continue
        previous = box
        target = output_dir / f"{i:02d}.png"
        if not cv2.imwrite(str(target), crop_face(frame, box)):
            raise OSError(f"cannot write {target}")
        files.append(target)
        sizes.append(max(box[2], box[3]))
    return files, {
        "width": info.width,
        "height": info.height,
        "fps": info.fps,
        "frames": info.frames,
        "bytes_per_frame": path.stat().st_size / info.frames,
        "face_pixels": float(np.median(sizes)) if sizes else 0.0,
    }
