"""Local dashboard for the fall-detection prototype and its evaluation.

Start it from anywhere:

    python dashboard/server.py              # then open http://127.0.0.1:8000

Pages
  Results        the scored configurations on UR Fall and Le2i, with confidence intervals
  Compare        pick scenarios side by side (dataset, configuration, merge setting)
  Threshold      one-at-a-time sensitivity sweeps for each configuration
  Le2i scenes    the Le2i breakdown by annotated scene
  Paired tests   exact McNemar tests on the falls each pair of configurations detects
  Live           run the application's detector on a video, with the thresholds you choose

The Results pages read thesis/results/final and need no model. The Live page needs the packages in
dashboard/requirements.txt and the weights file yolov8n-pose.pt in the repository root.
"""
import argparse
import hashlib
import json
import mimetypes
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
STATIC = os.path.join(HERE, "static")
UPLOADS = os.path.join(HERE, "uploads")          # videos uploaded from the page (not committed)
VIDEOS = os.path.join(REPO, "vision-worker", "videos")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")
MAX_UPLOAD = 300 * 1024 * 1024
JOB_ID = re.compile(r"^[0-9a-f]{12}$")

sys.path.insert(0, HERE)
import live  # noqa: E402
import results  # noqa: E402

JOBS = None
UPLOAD_LOCK = threading.Lock()


def video_list():
    items = []
    for folder, prefix in ((VIDEOS, "repo"), (UPLOADS, "upload")):
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if name.lower().endswith(VIDEO_EXT):
                path = os.path.join(folder, name)
                items.append({"id": f"{prefix}:{name}", "name": name,
                              "source": "repository" if prefix == "repo" else "uploaded",
                              "megabytes": round(os.path.getsize(path) / 1e6, 1)})
    return items


def resolve_video(video_id):
    """Map a video id from the page to a file path, refusing anything outside the two folders."""
    if not isinstance(video_id, str) or ":" not in video_id:
        raise ValueError("Choose a video")
    prefix, name = video_id.split(":", 1)
    folder = {"repo": VIDEOS, "upload": UPLOADS}.get(prefix)
    if folder is None or os.path.basename(name) != name or not name.lower().endswith(VIDEO_EXT):
        raise ValueError("Unknown video")
    path = os.path.join(folder, name)
    if not os.path.isfile(path):
        raise ValueError("That video is no longer on disk")
    return path


def status():
    problem = live.dependency_problem()
    return {
        "repository": os.path.basename(REPO),
        "results": results.available(),
        "live_ready": problem is None,
        "live_problem": problem,
        "configs": live.CONFIGS,
        "parameters": live.describe_parameters(),
        "ldev_px": live.ldev_value() if results.available()["ldev"] else None,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "FallDashboard/1.0"

    def log_message(self, fmt, *args):             # keep the console quiet unless DASHBOARD_LOG is set
        if os.environ.get("DASHBOARD_LOG"):
            super().log_message(fmt, *args)

    # ------------------------------------------------------------ helpers
    def send_json(self, payload, code=200):
        body = json.dumps(payload, default=_json_default).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path, content_type=None):
        if not os.path.isfile(path):
            return self.send_json({"error": "not found"}, 404)
        ctype = content_type or mimetypes.guess_type(path)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def send_video(self, path):
        """Serve an MP4 with HTTP range support, so the browser can seek along the timeline."""
        if not os.path.isfile(path):
            return self.send_json({"error": "not found"}, 404)
        size = os.path.getsize(path)
        start, end, code = 0, size - 1, 200
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
        if match and (match.group(1) or match.group(2)):
            if match.group(1):
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else size - 1
            else:                                   # suffix range: the last N bytes
                start = max(size - int(match.group(2)), 0)
            end = min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            code = 206
        length = end - start + 1
        self.send_response(code)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass                                    # the browser stopped reading (for example, a seek)

    def read_json_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > 1_000_000:
            raise ValueError("Send a JSON body")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    # ------------------------------------------------------------ routes
    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path in ("/", "/index.html"):
                return self.send_file(os.path.join(STATIC, "index.html"), "text/html; charset=utf-8")
            if path.startswith("/static/"):
                return self.static_asset(path[len("/static/"):])
            if path == "/api/status":
                return self.send_json(status())
            if path == "/api/scenarios":
                return self.send_json({"scenarios": results.scenarios()})
            if path == "/api/sweeps":
                return self.send_json({"sweeps": results.sweeps()})
            if path == "/api/mcnemar":
                return self.send_json({"tests": results.mcnemar()})
            if path == "/api/robustness":
                return self.send_json(results.robustness())
            if path == "/api/videos":
                return self.send_json({"videos": video_list()})
            m = re.fullmatch(r"/api/jobs/([0-9a-f]{12})", path)
            if m:
                job = JOBS.get(m.group(1))
                return self.send_json(job if job else {"error": "unknown job"}, 200 if job else 404)
            m = re.fullmatch(r"/api/jobs/([0-9a-f]{12})/thumb/(\d+)\.jpg", path)
            if m and JOB_ID.match(m.group(1)):
                return self.send_file(live.job_thumb_path(m.group(1), m.group(2)), "image/jpeg")
            m = re.fullmatch(r"/api/jobs/([0-9a-f]{12})/video\.mp4", path)
            if m and JOB_ID.match(m.group(1)):
                return self.send_video(live.job_video_path(m.group(1)))
            return self.send_json({"error": "not found"}, 404)
        except FileNotFoundError as exc:
            return self.send_json({"error": str(exc)}, 404)
        except Exception as exc:
            return self.send_json({"error": str(exc)}, 500)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/analyse":
                return self.start_analysis()
            if path == "/api/upload":
                return self.receive_upload()
            return self.send_json({"error": "not found"}, 404)
        except ValueError as exc:
            return self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            return self.send_json({"error": str(exc)}, 500)

    def static_asset(self, name):
        target = os.path.realpath(os.path.join(STATIC, name))
        if not target.startswith(os.path.realpath(STATIC) + os.sep):
            return self.send_json({"error": "not found"}, 404)
        return self.send_file(target)

    def start_analysis(self):
        problem = live.dependency_problem()
        if problem:
            raise ValueError(problem)
        body = self.read_json_body()
        video_path = resolve_video(body.get("video"))
        config = body.get("config", "C1")
        if config not in live.CONFIGS:
            raise ValueError("Choose a configuration from C1 to C4")
        params = live.validate_params(body.get("params"))
        merge = bool(body.get("merge", False))
        job_id = JOBS.submit(body["video"], video_path, config, params, merge)
        return self.send_json({"job_id": job_id}, 202)

    def receive_upload(self):
        query = parse_qs(urlparse(self.path).query)
        name = os.path.basename((query.get("name") or [""])[0])
        if not name.lower().endswith(VIDEO_EXT):
            raise ValueError("Upload an .mp4, .avi, .mov or .mkv video")
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise ValueError("The upload is empty")
        if length > MAX_UPLOAD:
            raise ValueError("The upload is larger than 300 MB")
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", name)
        os.makedirs(UPLOADS, exist_ok=True)
        digest = hashlib.sha1()
        tmp = os.path.join(UPLOADS, f".incoming-{os.getpid()}-{threading.get_ident()}")
        remaining = length
        with open(tmp, "wb") as f:
            while remaining > 0:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    break
                digest.update(chunk)
                f.write(chunk)
                remaining -= len(chunk)
        if remaining:
            os.remove(tmp)
            raise ValueError("The upload was cut short")
        final_name = f"{digest.hexdigest()[:8]}_{safe}"
        with UPLOAD_LOCK:
            os.replace(tmp, os.path.join(UPLOADS, final_name))
        return self.send_json({"id": f"upload:{final_name}", "name": final_name}, 201)


def _json_default(value):
    try:
        import numpy as np
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
    except ImportError:
        pass
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def main():
    global JOBS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (default: local only)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    os.chdir(REPO)     # the application's detector loads yolov8n-pose.pt from the working folder
    for folder in (live.CACHE, live.JOBS_DIR, UPLOADS):
        os.makedirs(folder, exist_ok=True)
    JOBS = live.JobManager()

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Fall-detection dashboard: http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
