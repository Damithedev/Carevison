# Explainable pose-based fall detection

A fall detector built on YOLOv8n-Pose and ByteTrack, with rules that a person can read and check.
This repository holds:

- **`vision-worker/`**: the prototype application (webcam, pose tracking, staged fall rules).
- **`dashboard/`**: a local website to browse the evaluation results, compare configurations,
  and run the prototype's detector and rules on a video.
- **`thesis/evaluation/`**: the offline evaluation code (UR Fall and Le2i).
- **`thesis/results/final/`**: the results reported in the dissertation.

## Quick start: the dashboard

You need Python 3.9 or newer. Installing the packages downloads PyTorch, through Ultralytics, which is
a large download. The project was run with Python 3.9.6 on macOS.

Run these from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r dashboard/requirements.txt
python dashboard/server.py
```

Then open <http://127.0.0.1:8000> in a browser. Press Ctrl+C in the terminal to stop the server.

To use another port, add `--port 8001`. The server listens only on this computer by default.

The Results pages work as soon as the server starts. The Live video page needs the packages above
and the file `yolov8n-pose.pt` in the repository root. The page's status line says if either is missing.

## What the dashboard shows

| Tab | What it is for |
| --- | --- |
| **Live video** (opens first) | Choose a clip from `vision-worker/videos/` or upload one, pick a configuration and thresholds, then watch the clip with the alarms marked on a timeline. |
| **Results** | One dataset and one merge setting at a time, with every configuration: falls detected, sensitivity, specificity, precision, F1, false alarms per hour, and latency. 95% confidence intervals are shown in brackets. |
| **Compare scenarios** | Pick up to six scenarios and plot sensitivity against false alarms per hour (log scale, with intervals). Circles are UR Fall; triangles are Le2i. |
| **Threshold sweep** | Vary one threshold at a time with the others at their defaults. The sweep describes sensitivity only; it was run after the configurations were fixed and is not used to choose thresholds. |
| **Le2i by scene** | Le2i results split by annotated scene (Coffee room 01 and 02, Home 01 and 02). Distance and lighting are not recorded in the dataset, so scene is the only grouping. |
| **Paired tests** | Exact McNemar tests on which falls each pair of configurations detects. |

All Results, Compare, Sweep, Le2i and Paired numbers are read from `thesis/results/final/`. The
browser does not recalculate them.

## Live video

The Live page runs the application's own detector and tracker (`vision-worker/app/detection/detector.py`)
on the chosen video, then applies the fall rules with the thresholds you enter. Notes:

- The first run on a clip is the slow one: the model is loaded and every frame is processed. The
  detections are cached in `dashboard/cache/`, so running other thresholds or another configuration
  on the same clip only reapplies the rules. On the development Mac the detector and tracker ran at
  about 32 frames per second.
- Only one analysis runs at a time. The page shows progress and then the result.
- The result includes the clip with the skeletons drawn. A red banner shows on each frame where an
  alarm is active, and red marks on the timeline show when the alarms were. Click a mark or a Play
  button to jump there. The annotated video is written as H.264 so the browser can play it. Where
  OpenCV cannot write H.264, the page shows the alarm times without the video.
- An uploaded video is kept in `dashboard/uploads/`. The limit is 300 MB.
- There are no labels for these clips, so the page lists alarms but does not score them.
- "Join alarms one second apart" merges alarms on the same track that are one second apart or less.
  This is the merge variant in the Results pages.

## The prototype application

`vision-worker/app/main.py` opens the default webcam (camera 0), shows the annotated video, and
raises an alarm for a fall. Press `q` in the video window to quit. Run it from the repository root,
because the detector loads `yolov8n-pose.pt` from the current folder:

```bash
python vision-worker/app/main.py
```

The application needs the same packages as the dashboard, so the virtual environment above works
for it too. The application was not run with a webcam in the work described here; the dashboard's
Live page is the way to try it on the sample clips.

## Reproducing the evaluation

The datasets are not in this repository. The steps, with the commands and file layout, are in
[`thesis/evaluation/README.md`](thesis/evaluation/README.md). In outline:

1. Cache the detector's output for each recording.
2. Check that the offline C1 rule matches the application's `FallDetector` on every recording.
3. Run the evaluation, which writes the files in `thesis/results/final/`.
4. Run the Le2i scene breakdown.

## Project layout

```
dashboard/
  server.py          local web server (Python standard library only)
  live.py            runs the detector and the rules on a video; caches detections
  results.py         reads the results in thesis/results/final/
  static/            index.html, style.css and app.js (no internet connection needed)
  requirements.txt   the dashboard's packages (includes the application's)
thesis/
  evaluation/        offline evaluation code and its README
  results/final/     the results reported in the dissertation
vision-worker/
  app/               the prototype application
  videos/            sample clips used by the Live page
yolov8n-pose.pt      pretrained pose weights (used by the application and the dashboard)
```

The folders `dashboard/cache/`, `dashboard/uploads/` and `dashboard/jobs/` are created when the
server runs. Git ignores them, and they can be deleted at any time. The cache is rebuilt on the next run.

## Making changes

- **A threshold's limits or its default**: `PARAM_LIMITS` in `dashboard/live.py`, and the default
  values in `Params` in `thesis/evaluation/fall_eval.py`. The Live page reads the limits from the
  server, so no change is needed in the page.
- **A configuration's rules**: `simulate` and `stage_one` in `thesis/evaluation/fall_eval.py`. The
  Live page uses the same code, so a change here changes both the evaluation and the Live page.
  If the rule for C1 changes, re-run `thesis/evaluation/test_app_equivalence.py` to confirm that it
  still matches the application.
- **Scenarios on the Results pages**: they come from `thesis/results/final/results.json`. A new
  merge setting or threshold value needs the evaluation re-run. A new configuration also needs a
  description in `CONFIGS` (`dashboard/live.py`) and, if it has a caveat, a note in `NOTES`
  (`dashboard/results.py`).
- **Page layout and charts**: `dashboard/static/index.html`, `style.css` and `app.js`. The charts
  are drawn as inline SVG by hand, so no chart library is needed.
- **API routes**: `dashboard/server.py`. Restart the server after changing Python files.

## Caveats

- Stillness configurations (C3 and C4) are offline only. The application's stillness block is
  commented out and cannot run as written.
- C2 and C4 use a reference torso length measured on UR Fall. The Le2i results for those two
  configurations are shown but not interpreted.
- The reference length was set from two development recordings (`fall_test1` and `Fall2_Cam4`).
  These recordings are not part of the reported results.
- The dashboard has no login. Keep it on `127.0.0.1` unless you know who can reach the network.
- Python 3.9.6 is the version the project was run with. The `Dockerfile` uses Python 3.12, which
  has not been tested with the dashboard.

## Troubleshooting

- **"Live analysis not set up"**: the notice on the Live page names what is missing: a package, or
  `yolov8n-pose.pt`. Install `dashboard/requirements.txt` in the active environment, and start the
  server from the repository root or with `python dashboard/server.py`.
- **"Address already in use"**: another program is using port 8000. Run with `--port 8001`.
- **The header says "Some results missing"**: a file in `thesis/results/final/` is missing or
  unreadable. The page shows a notice at the top with the file's name, and the tables that depend on
  it stay empty.
