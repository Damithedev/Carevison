"""Check that the offline C1 reproduces the application's alarms exactly.

For every cached recording, this runs the application's own FallDetector.check_fall, with the
alert bookkeeping copied from vision-worker/app/main.py (per-track history of 30, alerted_tracks
set, alert on first True, clear on False), and compares the alarm frames with fall_eval.simulate
for configuration C1. Cached boxes and keypoints are the same values the app computes.

Usage: python test_app_equivalence.py --ur-cache DIR --le2i-cache DIR
"""
import argparse
import contextlib
import glob
import io
import os
import sys
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fall_eval as fe  # noqa: E402
from analysis.fall_detector import FallDetector  # noqa: E402  (path set by fall_eval)


def app_alarms(frames):
    """Alarm frames as (track, frame), following main.py's loop for one recording."""
    detector = FallDetector()
    history = {}
    alerted = set()
    alarms = []
    analyzer = fe.A
    for fno, dets in frames:
        for tid, kp, box in dets:
            if tid not in history:
                history[tid] = deque(maxlen=30)
            angle = analyzer.get_body_angle(kp)
            hip = analyzer.get_hip_center(kp)
            if len(history[tid]) > 0:
                prev = history[tid][-1]
                hip_movement = analyzer.get_movement(prev["hip"], hip)
                angle_change = analyzer.get_angle_change(prev["angle"], angle)
                box_change = analyzer.get_bounding_box_change(prev["box"], box)
            else:
                hip_movement = angle_change = box_change = None
            history[tid].append({"angle": angle, "hip": hip, "box": box,
                                 "angle_change": angle_change, "hip_movement": hip_movement,
                                 "box_change": box_change})
            with contextlib.redirect_stdout(io.StringIO()):   # FallDetector prints debug text
                fall = detector.check_fall(history[tid])
            if fall:
                if tid not in alerted:
                    alarms.append((tid, fno))
                    alerted.add(tid)
            else:
                alerted.discard(tid)
    return alarms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ur-cache", required=True)
    ap.add_argument("--le2i-cache", required=True)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.ur_cache, "*.pkl")))
    paths += sorted(glob.glob(os.path.join(args.le2i_cache, "*.pkl")))
    checked = mismatched = alarm_total = 0
    for path in paths:
        frames = fe.load(path)["frames"]
        app = app_alarms(frames)
        offline = sorted((e["track"], e["start"]) for e in fe.simulate(frames, "C1", 1.0))
        checked += 1
        alarm_total += len(app)
        if sorted(app) != offline:
            mismatched += 1
            print("MISMATCH", os.path.basename(path), "app:", sorted(app)[:5], "offline:", offline[:5])
    print(f"recordings checked: {checked}; alarms (app): {alarm_total}; mismatched recordings: {mismatched}")
    if mismatched:
        sys.exit(1)


if __name__ == "__main__":
    main()
