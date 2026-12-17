"""Measure processing speed of the application's detector and tracker (Section 3.10, Chapter 4).

The model is loaded once and then runs over whole sequences, so the speed excludes model loading.
Frames are read and decoded before timing starts, so only detection and tracking are timed.

Usage: python timing.py <sequence_folder> [<sequence_folder> ...]
"""
import glob
import os
import re
import sys
import time
import contextlib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "vision-worker", "app"))

import cv2  # noqa: E402
import torch  # noqa: E402
from detection.detector import Detector  # noqa: E402


def frames_in(folder):
    numbered = []
    for p in glob.glob(os.path.join(folder, "*.png")):
        m = re.search(r"-(\d+)\.png$", os.path.basename(p))
        if m:
            numbered.append((int(m.group(1)), p))
    return [cv2.imread(p) for _, p in sorted(numbered)]


def main():
    folders = sys.argv[1:]
    if not folders:
        sys.exit(__doc__)
    print(f"torch {torch.__version__}; mps available: {torch.backends.mps.is_available()}; "
          f"cuda available: {torch.cuda.is_available()}")
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        detector = Detector()
        detector.detect(frames_in(folders[0])[0])   # warm-up, not timed
    total_frames = 0
    total_time = 0.0
    for folder in folders:
        frames = frames_in(folder)
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            t0 = time.perf_counter()
            for img in frames:
                detector.detect(img)
            elapsed = time.perf_counter() - t0
        total_frames += len(frames)
        total_time += elapsed
        print(f"{os.path.basename(os.path.normpath(folder))}: frames={len(frames)} "
              f"seconds={elapsed:.2f} fps={len(frames) / elapsed:.1f}")
    print(f"total: frames={total_frames} seconds={total_time:.2f} fps={total_frames / total_time:.1f}")


if __name__ == "__main__":
    main()
