"""Offline evaluation of fall-detection rule configurations on cached pose detections.

Configurations (thesis Sections 3.5-3.10)
  C1  the application's rules, unchanged: raw pixel values, no stillness check
  C2  C1 with hip movement and bounding-box change divided by each person's reference
      torso length, and the movement/box thresholds divided by the frozen scale Ldev
      (ablation)
  C3  C1 plus a stillness check (ablation; not in the application)
  C4  C2 plus a stillness check (ablation)

Alarm rule for C1 and C2 (as vision-worker/app/main.py):
  * a track raises an alarm on the first frame at which the initial fall conditions hold and
    the track is not already in the alerted state;
  * the alerted state is cleared only by a detected frame on which the conditions fail;
  * a track that is not detected in a frame keeps its state, because the app does not clear it.
An alarm episode is therefore a run of frames on one track in which the conditions hold, with
frames where the track is missing bridging the run. Episodes can be joined (sensitivity
variant, merge_gap_s) when two episodes on the same track are separated by a short gap.

Scoring (Section 3.8): a fall is detected if an alarm starts between the labelled fall start and
two seconds after the labelled end (ground contact). Other alarms are false alarms. Frames inside
each fall's window (start to end + 2 s) are excluded from the non-fall exposure used for false
alarms per hour; the alternative that keeps them is reported too.

Usage
  python fall_eval.py --ur-cache DIR --labels CSV --le2i-cache DIR --le2i-root DIR --out DIR
"""
import argparse
import csv
import glob
import json
import math
import os
import pickle
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
APP = os.path.join(REPO, "vision-worker", "app")
sys.path.insert(0, APP)
from analysis.analyzer import Analyze  # noqa: E402

A = Analyze()
REF_FRAMES = 30            # observations used to estimate a track's reference torso length
UR_FPS = 30.0              # UR Fall cam0 RGB is recorded at 30 fps
LE2I_FPS = 25.0            # Le2i is recorded at 25 fps
DEV_RECORDINGS = ["fall_test1", "Fall2_Cam4"]   # development recordings used only for Ldev


@dataclass(frozen=True)
class Params:
    angle_increase: float = 10.0   # degrees the torso angle must rise over the last five frames
    tilt: float = 30.0             # degrees: current torso angle must be at least this (horizontal)
    angle_change: float = 5.0      # degrees: one frame-to-frame change must be at least this
    movement: float = 15.0         # px: one hip movement must be at least this (C1)
    box_still: float = 10.0        # px: box change counted as still (C3/C4)
    still_frames: int = 18         # consecutive still frames before a stillness alarm (C3/C4)


DEFAULT = Params()


# ---------------------------------------------------------------- rules

def stage_one(history, p, movement_thr):
    """Initial fall conditions, as in FallDetector.check_fall (last five entries)."""
    if len(history) < 5:
        return False
    recent = list(history)[-5:]
    angles = [e["angle"] for e in recent if e["angle"] is not None]
    if len(angles) < 3:
        return False
    significant_angle = angles[-1] - angles[0] >= p.angle_increase
    horizontal = angles[-1] >= p.tilt
    rapid = any(e["angle_change"] is not None and e["angle_change"] >= p.angle_change for e in recent)
    moved = any(e["hip_movement"] is not None and e["hip_movement"] >= movement_thr for e in recent)
    return significant_angle and rapid and horizontal and moved


def simulate(frames, config, ldev, p=DEFAULT):
    """Return alarm episodes for one recording as dicts {track, start, end} (frame numbers)."""
    normalised = config in ("C2", "C4")
    stillness = config in ("C3", "C4")
    movement_thr = p.movement / ldev if normalised else p.movement
    box_thr = p.box_still / ldev if normalised else p.box_still

    last = {}                                   # track -> previous observation (raw values)
    hist = defaultdict(lambda: deque(maxlen=30))
    obs = defaultdict(int)
    torsos = defaultdict(list)
    ref = {}                                    # track -> reference torso length
    alerted = defaultdict(bool)                 # app's alerted_tracks membership
    current = {}                                # track -> open alarm episode
    pending = {}                                # C3/C4: track -> still-frame count
    alarms = []

    for fno, dets in frames:
        seen = set()
        for tid, kp, box in dets:
            seen.add(tid)
            obs[tid] += 1
            angle = A.get_body_angle(kp)
            hip = A.get_hip_center(kp)
            if tid not in ref:
                t = A.get_torso_length(kp)
                if t is not None:
                    torsos[tid].append(float(t))
                if obs[tid] == REF_FRAMES:
                    ref[tid] = float(np.median(torsos[tid])) if torsos[tid] else None
            L = ref.get(tid)

            prev = last.get(tid)
            hip_move = A.get_movement(prev["hip"], hip) if prev else None
            angle_change = A.get_angle_change(prev["angle"], angle) if prev else None
            box_change = A.get_bounding_box_change(prev["box"], box) if prev else None
            last[tid] = {"angle": angle, "hip": hip, "box": box}

            if normalised:
                hip_u = hip_move / L if (hip_move is not None and L) else None
                box_u = box_change / L if (box_change is not None and L) else None
            else:
                hip_u, box_u = hip_move, box_change

            hist[tid].append({"angle": angle, "angle_change": angle_change,
                              "hip_movement": hip_u, "box_change": box_u})
            s1 = stage_one(hist[tid], p, movement_thr)

            if not stillness:
                if s1:
                    if alerted[tid]:
                        current[tid]["end"] = fno          # same episode continues
                    else:
                        ep = {"track": tid, "start": fno, "end": fno}
                        alarms.append(ep)
                        current[tid] = ep
                        alerted[tid] = True
                else:
                    alerted[tid] = False                    # conditions failed: re-arm
            else:
                # Ablation (C3/C4): stillness must follow the initial conditions.
                if tid in pending:
                    if box_u is not None and box_u <= box_thr:
                        pending[tid] += 1
                        if pending[tid] >= p.still_frames:
                            del pending[tid]
                            ep = {"track": tid, "start": fno, "end": fno}
                            alarms.append(ep)
                            alerted[tid] = True
                    else:
                        del pending[tid]                    # the box moved: clear the pending state
                elif s1 and not alerted[tid]:
                    pending[tid] = 0
                if not s1 and tid not in pending:
                    alerted[tid] = False

        if stillness:
            for tid in list(pending):
                if tid not in seen:
                    del pending[tid]                        # stillness state is lost with the track
    return alarms


def merge_episodes(episodes, gap_frames):
    """Join episodes on the same track separated by at most gap_frames (sensitivity variant)."""
    by_track = defaultdict(list)
    for ep in episodes:
        by_track[ep["track"]].append(ep)
    out = []
    for items in by_track.values():
        items.sort(key=lambda e: e["start"])
        cur = dict(items[0])
        for ep in items[1:]:
            if ep["start"] - cur["end"] <= gap_frames:
                cur["end"] = max(cur["end"], ep["end"])
            else:
                out.append(cur)
                cur = dict(ep)
        out.append(cur)
    return out


# ---------------------------------------------------------------- statistics

def wilson(k, n, z=1.959963984540054):
    """Wilson 95% interval for a proportion (unrounded)."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [centre - half, centre + half]


def exact_rate(k, hours):
    """Exact Poisson 95% interval for an event rate per hour (unrounded)."""
    if hours <= 0:
        return None
    lo = 0.0 if k == 0 else chi2.ppf(0.025, 2 * k) / 2
    hi = chi2.ppf(0.975, 2 * k + 2) / 2
    return [lo / hours, hi / hours]


def _r(x, n=6):
    return None if x is None else round(float(x), n)


def _r_list(xs, n=6):
    return None if xs is None else [_r(x, n) for x in xs]


# ---------------------------------------------------------------- data

def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def ur_sequences(cache_dir, labels_csv):
    labels = defaultdict(list)
    with open(labels_csv, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row:
                labels[row[0]].append((int(row[1]), int(float(row[2]))))
    seqs = []
    for path in sorted(glob.glob(os.path.join(cache_dir, "*-cam0-rgb.pkl"))):
        name = os.path.basename(path)[:-4]
        frames = load(path)["frames"]
        if name.startswith("adl-"):
            seqs.append({"name": name, "kind": "adl", "frames": frames})
            continue
        pairs = labels[name.replace("-cam0-rgb", "")]
        start = min(fr for fr, lab in pairs if lab == 0)      # first falling-pose frame
        end = min(fr for fr, lab in pairs if lab == 1)        # first lying frame (ground contact)
        seqs.append({"name": name, "kind": "fall", "frames": frames, "start": start, "end": end})
    return seqs


def le2i_truth(archive_root):
    """Annotated Le2i videos: key 'Scene__video (n)' -> (start, end); ADL videos have start 0."""
    truth = {}
    for vp in sorted(glob.glob(os.path.join(archive_root, "**", "*.avi"), recursive=True)):
        rel = os.path.relpath(vp, archive_root)
        scene = rel.split(os.sep)[0]
        name = os.path.basename(vp)[:-4]
        ann = None
        for cand in glob.glob(os.path.join(os.path.dirname(os.path.dirname(vp)), "Annotation*", name + ".txt")):
            ann = cand
        if ann is None:
            continue
        with open(ann, encoding="utf-8", errors="replace") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        truth[f"{scene}__{name}"] = (int(lines[0].split(",")[0]), int(lines[1].split(",")[0]))
    return truth


def le2i_sequences(cache_dir, archive_root):
    truth = le2i_truth(archive_root)
    seqs = []
    for key in sorted(truth):
        path = os.path.join(cache_dir, key + ".pkl")
        if not os.path.exists(path):
            raise SystemExit(f"missing cache for annotated video: {key}")
        frames = load(path)["frames"]
        start, end = truth[key]
        if start == 0:
            seqs.append({"name": key, "kind": "adl", "frames": frames})
        else:
            seqs.append({"name": key, "kind": "fall", "frames": frames, "start": start, "end": end})
    return seqs


def ldev_from_development(cache_dir):
    """Median of per-track reference torso lengths over the development recordings."""
    per_track = []
    for name in DEV_RECORDINGS:
        frames = load(os.path.join(cache_dir, name + ".pkl"))["frames"]
        obs = defaultdict(int)
        torsos = defaultdict(list)
        done = set()
        for _, dets in frames:
            for tid, kp, _box in dets:
                if tid in done:
                    continue
                obs[tid] += 1
                t = A.get_torso_length(kp)
                if t is not None:
                    torsos[tid].append(float(t))
                if obs[tid] == REF_FRAMES:
                    done.add(tid)
                    if torsos[tid]:
                        per_track.append({"recording": name, "track": tid,
                                          "reference_torso_px": round(float(np.median(torsos[tid])), 2)})
    ldev = float(np.median([p["reference_torso_px"] for p in per_track]))
    return round(ldev, 2), per_track


# ---------------------------------------------------------------- scoring

def evaluate(seqs, config, ldev, fps, p=DEFAULT, merge_gap_s=None, window_s=2.0):
    window = int(round(window_s * fps))
    gap = None if merge_gap_s is None else int(round(merge_gap_s * fps))
    tp = fn = fp = tn = repeats = 0
    falls = adls = 0
    exposure = 0                # non-fall frames, with each fall's start..end+window excluded
    exposure_alt = 0            # non-fall frames, with only start..end excluded (alternative)
    latencies, missed, adl_alarm_seqs, mismatches = [], [], [], []

    for s in seqs:
        frames = s["frames"]
        n = len(frames)
        if [fno for fno, _ in frames] != list(range(1, n + 1)):
            mismatches.append(s["name"])            # frame numbers must run 1..N without gaps
        episodes = simulate(frames, config, ldev, p)
        if gap is not None:
            episodes = merge_episodes(episodes, gap)

        if s["kind"] == "adl":
            adls += 1
            exposure += n
            exposure_alt += n
            fp += len(episodes)
            if episodes:
                adl_alarm_seqs.append(s["name"])
            else:
                tn += 1
            continue

        falls += 1
        start, end = s["start"], s["end"]
        excluded_to = min(end + window, n)
        exposure += n - (excluded_to - start + 1)
        exposure_alt += n - (end - start + 1)

        matched = None
        for ep in sorted(episodes, key=lambda e: e["start"]):
            if start <= ep["start"] <= end + window:
                if matched is None:
                    matched = ep["start"]
                else:
                    repeats += 1
            else:
                fp += 1
        if matched is not None:
            tp += 1
            latencies.append((matched - end) / fps)
        else:
            fn += 1
            missed.append(s["name"])

    hours = exposure / fps / 3600
    hours_alt = exposure_alt / fps / 3600
    lat = np.array(latencies) if latencies else None
    precision_den = tp + fp
    return {
        "config": config,
        "merge_gap_s": merge_gap_s,
        "ldev_px": ldev,
        "fps": fps,
        "window_s": window_s,
        "falls": falls,
        "adl_videos": adls,
        "TP": tp, "FN": fn, "repeat_alarms": repeats, "FP": fp, "TN_adl_no_alarm": tn,
        "sensitivity": _r(tp / falls) if falls else None,
        "sensitivity_wilson95": _r_list(wilson(tp, falls)),
        "specificity": _r(tn / adls) if adls else None,
        "specificity_wilson95": _r_list(wilson(tn, adls)),
        "precision": _r(tp / precision_den) if precision_den else None,
        "precision_wilson95": _r_list(wilson(tp, precision_den)),
        "F1": _r(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None,
        "non_fall_hours": _r(hours, 4),
        "false_alarms_per_hour": _r(fp / hours) if hours else None,
        "false_alarms_per_hour_exact95": _r_list(exact_rate(fp, hours)),
        "false_alarms_per_hour_window_counted": _r(fp / hours_alt) if hours_alt else None,
        "latency_s_median": _r(np.median(lat)) if lat is not None else None,
        "latency_s_range": [_r(lat.min()), _r(lat.max())] if lat is not None else None,
        "missed_falls": missed,
        "adl_videos_with_alarms": adl_alarm_seqs,
        "frame_count_mismatches": mismatches,
    }


SWEEP_GRID = {
    "angle_increase": [5, 7.5, 10, 12.5, 15],
    "tilt": [15, 22.5, 30, 37.5, 45],
    "angle_change": [2.5, 3.75, 5, 6.25, 7.5],
    "movement": [7.5, 11.25, 15, 18.75, 22.5],
    "box_still": [5, 7.5, 10, 12.5, 15],        # stillness thresholds apply to C3 and C4 only
    "still_frames": [9, 13, 18, 22, 27],
}
STILLNESS_THRESHOLDS = {"box_still", "still_frames"}


def threshold_sweep(seqs, ldev, fps):
    """One-at-a-time sweep of every threshold, for each configuration it applies to (Table 3.3)."""
    rows = []
    for config in ("C1", "C2", "C3", "C4"):
        for name, values in SWEEP_GRID.items():
            if name in STILLNESS_THRESHOLDS and config not in ("C3", "C4"):
                continue
            for v in values:
                p = replace(DEFAULT, **{name: type(getattr(DEFAULT, name))(v)})
                r = evaluate(seqs, config, ldev, fps, p=p)
                rows.append({"config": config, "threshold": name, "value": v,
                             "default": v == getattr(DEFAULT, name),
                             "TP": r["TP"], "FP": r["FP"], "sensitivity": r["sensitivity"],
                             "specificity": r["specificity"],
                             "false_alarms_per_hour": r["false_alarms_per_hour"],
                             "latency_s_median": r["latency_s_median"]})
    return rows


def detected_falls(seqs, config, ldev, fps, p=DEFAULT, window_s=2.0):
    """Per-fall outcome (True = detected) for paired comparisons."""
    window = int(round(window_s * fps))
    out = {}
    for s in seqs:
        if s["kind"] != "fall":
            continue
        eps = simulate(s["frames"], config, ldev, p)
        hit = any(s["start"] <= e["start"] <= s["end"] + window for e in eps)
        out[s["name"]] = hit
    return out


def mcnemar(a, b):
    """Exact McNemar test on per-fall outcomes of two configurations (same falls)."""
    from scipy.stats import binomtest
    keys = sorted(set(a) & set(b))
    only_a = sum(1 for k in keys if a[k] and not b[k])
    only_b = sum(1 for k in keys if b[k] and not a[k])
    n = only_a + only_b
    p = 1.0 if n == 0 else binomtest(min(only_a, only_b), n, 0.5, alternative="two-sided").pvalue
    return {"falls": len(keys), "detected_by_first_only": only_a, "detected_by_second_only": only_b,
            "p_exact": float(p)}


# ---------------------------------------------------------------- command line

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ur-cache", required=True, help="folder of UR Fall cached detections (.pkl)")
    ap.add_argument("--labels", required=True, help="urfall-cam0-falls.csv")
    ap.add_argument("--le2i-cache", required=True, help="folder of Le2i cached detections (.pkl)")
    ap.add_argument("--le2i-root", required=True, help="Le2i archive folder (Videos and Annotation folders)")
    ap.add_argument("--out", required=True, help="output folder for results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ldev, per_track = ldev_from_development(args.ur_cache)
    with open(os.path.join(args.out, "ldev.json"), "w", encoding="utf-8") as f:
        json.dump({"ldev_px": ldev, "per_track": per_track,
                   "note": "median of per-track reference torso lengths over the development recordings"},
                  f, indent=2)

    ur = ur_sequences(args.ur_cache, args.labels)
    le2i = le2i_sequences(args.le2i_cache, args.le2i_root)
    datasets = [("UR Fall cam0 RGB", ur, UR_FPS), ("Le2i", le2i, LE2I_FPS)]

    results = []
    for name, seqs, fps in datasets:
        for config in ("C1", "C2", "C3", "C4"):
            for gap in (None, 1.0):
                r = evaluate(seqs, config, ldev, fps, merge_gap_s=gap)
                results.append({"dataset": name, **r})

    paired = []
    for name, seqs, fps in datasets:
        det = {c: detected_falls(seqs, c, ldev, fps) for c in ("C1", "C2", "C3", "C4")}
        for a, b in (("C1", "C2"), ("C1", "C3"), ("C1", "C4")):
            paired.append({"dataset": name, "comparison": f"{a} vs {b}", **mcnemar(det[a], det[b])})

    sweeps = [{"dataset": name, "rows": threshold_sweep(seqs, ldev, fps)} for name, seqs, fps in datasets]

    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(args.out, "paired_mcnemar.json"), "w", encoding="utf-8") as f:
        json.dump(paired, f, indent=2)
    with open(os.path.join(args.out, "sweep_all.json"), "w", encoding="utf-8") as f:
        json.dump(sweeps, f, indent=2)
    for row in paired:
        print(f'paired {row["dataset"]} {row["comparison"]}: falls={row["falls"]} '
              f'first-only={row["detected_by_first_only"]} second-only={row["detected_by_second_only"]} '
              f'exact p={row["p_exact"]}')

    print(f"Ldev = {ldev} px")
    for r in results:
        gap = "merged 1 s" if r["merge_gap_s"] else "app rule"
        print(f'{r["dataset"]:18s} {r["config"]} [{gap:10s}] falls={r["falls"]} TP={r["TP"]} '
              f'sens={r["sensitivity"]} spec={r["specificity"]} FP/h={r["false_alarms_per_hour"]} '
              f'(window counted {r["false_alarms_per_hour_window_counted"]}) '
              f'median latency={r["latency_s_median"]} mismatches={len(r["frame_count_mismatches"])}')


if __name__ == "__main__":
    main()
