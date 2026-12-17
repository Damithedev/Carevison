"""Live analysis: run the application's detector on a video and apply the fall rules.

The detector and tracker are the application's own (vision-worker/app/detection/detector.py). The
rules are the offline ones in thesis/evaluation/fall_eval.py, which reproduce the application's
alarms exactly for C1 (see thesis/evaluation/test_app_equivalence.py).

Detections are cached per video, so running another scenario on the same clip (other thresholds,
another configuration) only re-applies the rules and does not run the model again.

Jobs run one at a time in a background thread. The HTTP server polls them through JobManager.
"""
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import pickle
import queue
import sys
import threading
import time
import traceback
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
APP = os.path.join(REPO, "vision-worker", "app")
EVAL = os.path.join(REPO, "thesis", "evaluation")
RESULTS = os.path.join(REPO, "thesis", "results", "final")
CACHE = os.path.join(HERE, "cache")      # detections per video (not committed)
JOBS_DIR = os.path.join(HERE, "jobs")    # thumbnails per job (not committed)
SHOW_THUMBS = 12                          # alarm thumbnails kept per job
ANNOTATED_VIDEO = "annotated.mp4"         # the clip with alarms drawn, one per job

CONFIGS = {
    "C1": "Raw pixels, no stillness check (the application's rules)",
    "C2": "Normalised by torso length, no stillness check",
    "C3": "Raw pixels with the stillness check (not in the application)",
    "C4": "Normalised with the stillness check (not in the application)",
}
PARAM_LIMITS = {                  # name: (default, low, high, unit)
    "angle_increase": (10.0, 0.0, 90.0, "degrees"),
    "tilt": (30.0, 0.0, 90.0, "degrees"),
    "angle_change": (5.0, 0.0, 90.0, "degrees"),
    "movement": (15.0, 0.0, 200.0, "pixels"),
}
SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]


def dependency_problem():
    """Return a message if the live analysis cannot run here, otherwise None."""
    import importlib.util
    missing = [m for m in ("cv2", "numpy", "scipy", "ultralytics") if importlib.util.find_spec(m) is None]
    if missing:
        return "Missing Python packages: " + ", ".join(missing) + ". See the README to install them."
    if not os.path.exists(os.path.join(REPO, "yolov8n-pose.pt")):
        return "The model weights yolov8n-pose.pt are missing from the repository root."
    return None


def ldev_value():
    with open(os.path.join(RESULTS, "ldev.json"), encoding="utf-8") as f:
        return float(json.load(f)["ldev_px"])


def _sys_path_setup():
    for p in (EVAL, APP):
        if p not in sys.path:
            sys.path.insert(0, p)


def _cache_path(video_path):
    st = os.stat(video_path)
    key = f"{os.path.basename(video_path)}|{st.st_size}|{int(st.st_mtime)}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
    return os.path.join(CACHE, digest + ".pkl")


def detect_video(video_path, progress):
    """Return cached detections for a video, running the detector if they are not cached yet.

    The result is {"fps", "width", "height", "count", "frames": [(frame_no, [(track, keypoints, box)])]}.
    Frame numbers start at 1, as in the evaluation.
    """
    cache_file = _cache_path(video_path)
    if os.path.exists(cache_file):
        progress(0.8, "Loaded cached detections")
        with open(cache_file, "rb") as f:
            return pickle.load(f), True

    import cv2
    _sys_path_setup()
    from detection.detector import Detector           # the application's detector
    from cache_detections import extract               # the same extraction used for the evaluation

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("OpenCV could not open this video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    progress(0.0, "Loading the detector")
    frames = []
    with contextlib.redirect_stdout(io.StringIO()):
        detector = Detector()                           # fresh tracker for this video
        while True:
            ok, img = cap.read()
            if not ok or img is None:
                break
            n = len(frames) + 1
            result = detector.detect(img)
            frames.append((n, extract(detector, result)))
            if total:
                progress(0.8 * n / total, f"Detecting people: frame {n} of {total}")
            elif n % 30 == 0:
                progress(0.0, f"Detecting people: frame {n}")
    cap.release()
    data = {"fps": float(fps), "width": width, "height": height, "count": len(frames), "frames": frames}
    os.makedirs(CACHE, exist_ok=True)
    tmp = cache_file + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(data, f)
    os.replace(tmp, cache_file)
    return data, False


def apply_rules(data, config, params, merge):
    """Run the fall rules for one scenario on cached detections. Returns a list of alarm episodes."""
    _sys_path_setup()
    import fall_eval as fe                              # the offline rules (C1 to C4)
    p = dataclasses.replace(fe.DEFAULT, **params)
    episodes = fe.simulate(data["frames"], config, ldev_value(), p)
    if merge:
        episodes = fe.merge_episodes(episodes, int(round(1.0 * data["fps"])))
    return sorted(episodes, key=lambda e: (e["start"], e["track"]))


def _draw(img, dets, alarm_tracks, caption, alarm_on=False):
    """Draw the detections on a frame. Tracks in alarm_tracks are red; the banner is red when alarm_on."""
    import cv2
    for tid, kp, box in dets:
        colour = (60, 60, 230) if tid in alarm_tracks else (90, 200, 90)     # BGR
        if box is not None:
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(img, f"track {tid}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        for a, b in SKELETON:
            if a < len(kp) and b < len(kp):
                (xa, ya), (xb, yb) = kp[a], kp[b]
                if xa > 0 and ya > 0 and xb > 0 and yb > 0:
                    cv2.line(img, (int(xa), int(ya)), (int(xb), int(yb)), colour, 2)
        for x, y in kp:
            if x > 0 and y > 0:
                cv2.circle(img, (int(x), int(y)), 3, colour, -1)
    banner = (40, 30, 170) if alarm_on else (0, 0, 0)                  # BGR: dark red or black
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), banner, -1)
    cv2.putText(img, caption, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img


def write_annotated_video(video_path, data, episodes, job_dir):
    """Write the whole clip with the skeletons drawn and a red banner on each frame where an alarm is active.

    Returns the file name inside job_dir, or None if this OpenCV build cannot write H.264, which the
    browser needs in order to play the file.
    """
    import cv2
    os.makedirs(job_dir, exist_ok=True)
    out_path = os.path.join(job_dir, ANNOTATED_VIDEO)
    by_number = {n: dets for n, dets in data["frames"]}
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    writer = None
    try:
        n = 0
        while True:
            ok, img = cap.read()
            if not ok or img is None:
                break
            n += 1
            active = [ep for ep in episodes if ep["start"] <= n <= ep["end"]]
            seconds = (n - 1) / data["fps"]
            if active:
                caption = f"FALL ALARM on track {active[0]['track']}    {seconds:.2f} s"
            else:
                caption = f"No alarm    {seconds:.2f} s"
            img = _draw(img, by_number.get(n, []), {ep["track"] for ep in active}, caption, alarm_on=bool(active))
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"avc1"), data["fps"], (w, h))
                if not writer.isOpened():
                    return None
            writer.write(img)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    return ANNOTATED_VIDEO if writer is not None and os.path.exists(out_path) else None


def write_thumbnails(video_path, data, episodes, job_dir):
    """Save an annotated JPEG for the first frame of each alarm, using the cached detections."""
    import cv2
    os.makedirs(job_dir, exist_ok=True)
    by_number = {n: dets for n, dets in data["frames"]}
    cap = cv2.VideoCapture(video_path)
    written = []
    try:
        for i, ep in enumerate(episodes[:SHOW_THUMBS]):
            cap.set(cv2.CAP_PROP_POS_FRAMES, ep["start"] - 1)
            ok, img = cap.read()
            if not ok or img is None:
                continue
            caption = f"Alarm on track {ep['track']} at {(ep['start'] - 1) / data['fps']:.2f} s"
            img = _draw(img, by_number.get(ep["start"], []), {ep["track"]}, caption, alarm_on=True)
            path = os.path.join(job_dir, f"{i}.jpg")
            cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            written.append(i)
    finally:
        cap.release()
    return written


class JobManager:
    """Runs analysis jobs one at a time in a background thread."""

    def __init__(self):
        self._jobs = {}
        self._lock = threading.Lock()
        self._queue = queue.Queue()
        threading.Thread(target=self._worker, name="analysis-worker", daemon=True).start()

    def submit(self, video_id, video_path, config, params, merge):
        job_id = uuid.uuid4().hex[:12]
        job = {"id": job_id, "status": "queued", "progress": 0.0, "message": "Waiting to start",
               "video": video_id, "config": config, "params": params, "merge": merge,
               "result": None, "error": None, "submitted": time.time()}
        with self._lock:
            self._jobs[job_id] = job
        self._queue.put((job_id, video_path))
        return job_id

    def get(self, job_id):
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def _set(self, job_id, **fields):
        with self._lock:
            self._jobs[job_id].update(fields)

    def _worker(self):
        while True:
            job_id, video_path = self._queue.get()
            try:
                self._run(job_id, video_path)
            except Exception as exc:                     # report the failure to the page
                traceback.print_exc()
                self._set(job_id, status="error", error=str(exc), message="Failed")

    def _run(self, job_id, video_path):
        job = self.get(job_id)
        self._set(job_id, status="running", message="Starting")

        def progress(fraction, message):
            self._set(job_id, progress=round(min(max(fraction, 0.0), 1.0), 4), message=message)

        data, cached = detect_video(video_path, progress)
        progress(0.85, "Applying the fall rules")
        episodes = apply_rules(data, job["config"], job["params"], job["merge"])
        progress(0.92, "Drawing alarm frames")
        job_dir = os.path.join(JOBS_DIR, job_id)
        thumbs = set(write_thumbnails(video_path, data, episodes, job_dir))
        progress(0.95, "Writing the annotated video")
        try:
            video_file = write_annotated_video(video_path, data, episodes, job_dir)
        except Exception:                                # the alarm list is still useful without the video
            traceback.print_exc()
            video_file = None
        alarms = []
        for i, ep in enumerate(episodes):
            alarms.append({
                "index": i,
                "track": int(ep["track"]),
                "start_frame": int(ep["start"]),
                "end_frame": int(ep["end"]),
                "start_s": round((ep["start"] - 1) / data["fps"], 2),
                "end_s": round((ep["end"] - 1) / data["fps"], 2),
                "thumb": f"/api/jobs/{job_id}/thumb/{i}.jpg" if i in thumbs else None,
            })
        tracks = {tid for _, dets in data["frames"] for tid, _, _ in dets}
        result = {
            "video": job["video"],
            "config": job["config"],
            "config_meaning": CONFIGS[job["config"]],
            "params": job["params"],
            "merge": job["merge"],
            "fps": round(data["fps"], 3),
            "width": data["width"],
            "height": data["height"],
            "frames": data["count"],
            "duration_s": round(data["count"] / data["fps"], 2) if data["fps"] else None,
            "people_tracked": len(tracks),
            "ldev_px": ldev_value(),
            "detections_cached": cached,
            "video_url": f"/api/jobs/{job_id}/video.mp4" if video_file else None,
            "alarms": alarms,
        }
        self._set(job_id, status="done", progress=1.0,
                  message=f"Done: {len(alarms)} alarm{'s' if len(alarms) != 1 else ''}", result=result)


def validate_params(raw):
    """Return the four scenario thresholds, using defaults for any that are missing."""
    out = {}
    raw = raw or {}
    for name, (default, low, high, _unit) in PARAM_LIMITS.items():
        value = raw.get(name, default)
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number")
        if not (low <= value <= high):
            raise ValueError(f"{name} must be between {low:g} and {high:g}")
        out[name] = value
    return out


def describe_parameters():
    return {name: {"default": d, "min": lo, "max": hi, "unit": unit}
            for name, (d, lo, hi, unit) in PARAM_LIMITS.items()}


def job_thumb_path(job_id, index):
    return os.path.join(JOBS_DIR, job_id, f"{int(index)}.jpg")


def job_video_path(job_id):
    return os.path.join(JOBS_DIR, job_id, ANNOTATED_VIDEO)
