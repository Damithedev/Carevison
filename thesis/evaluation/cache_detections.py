"""Run the pose detector and tracker once per recording and cache the raw detections.

Every configuration (C1-C4) is then computed offline from the same cached detections, so the
configurations differ only in the fall rules, not in the detector or the tracker.

Usage: python cache_detections.py <out_dir> <input> [<input> ...]
  input: a video file (.avi/.mp4) or a sequence folder of PNG frames
  The detector is the application's own (vision-worker/app/detection/detector.py), loaded from
  the repository, so this file has no machine-specific paths.
"""
import contextlib
import glob
import os
import pickle
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
APP = os.path.join(REPO, "vision-worker", "app")
sys.path.insert(0, APP)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from detection.detector import Detector  # noqa: E402


def extract(detector, result):
    """Return [(track_id, keypoints (17x2), box (x1, y1, x2, y2))] for one frame."""
    keypoints = detector.get_keypoints(result)
    track_ids = detector.get_track_ids(result)
    dets = []
    if keypoints is None or len(keypoints) == 0:
        return dets
    boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
    for i, kp in enumerate(keypoints):
        tid = track_ids[i] if i < len(track_ids) else None
        if tid is None:
            continue
        box = boxes[i] if i < len(boxes) else None
        dets.append((int(tid), np.array(kp, dtype=float),
                     None if box is None else np.array(box, dtype=float)))
    return dets


def frames_of(path):
    """Yield (frame_no, image) pairs for a video file or a PNG sequence folder (frame numbers from 1)."""
    if os.path.isdir(path):
        numbered = []
        for p in glob.glob(os.path.join(path, "*.png")):
            m = re.search(r"-(\d+)\.png$", os.path.basename(p))
            if m:
                numbered.append((int(m.group(1)), p))
        for n, p in sorted(numbered):
            yield n, cv2.imread(p)
    else:
        cap = cv2.VideoCapture(path)
        n = 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            n += 1
            yield n, img
        cap.release()


def main():
    out_dir = sys.argv[1]
    inputs = sys.argv[2:]
    os.makedirs(out_dir, exist_ok=True)
    for path in inputs:
        name = os.path.basename(os.path.normpath(path))
        name = re.sub(r"\.(avi|mp4)$", "", name)
        t0 = time.time()
        frames = []
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            detector = Detector()  # fresh tracker for each recording
            for frame_no, img in frames_of(path):
                if img is None:
                    frames.append((frame_no, []))
                    continue
                result = detector.detect(img)
                frames.append((frame_no, extract(detector, result)))
        elapsed = time.time() - t0
        with open(os.path.join(out_dir, f"{name}.pkl"), "wb") as f:
            pickle.dump({"name": name, "frames": frames, "seconds": elapsed}, f)
        print(f"{name}: frames={len(frames)} seconds={elapsed:.1f}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
