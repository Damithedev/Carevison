"""Robustness across Le2i scenes (Section 4.4).

Section 3.9 groups recordings by camera view, distance and lighting. The datasets used here do not
record distance or lighting, and only UR Fall camera 0 is used, so the grouping available is the
four annotated Le2i scenes (Coffee_room_01, Coffee_room_02, Home_01, Home_02). Each scene is scored
with the same rules, alarm rule and scoring as the main Le2i result in results.json.

The per-scene rows are summed and checked against the all-scene result, so the grouping cannot
change the totals.

Usage: python robustness_scene.py --le2i-cache <cache_le2i_dir> --le2i-root <Le2i_archive_folder>
                                  --ldev-json <results/final/ldev.json> --out <robustness_le2i_scene.json>
"""
import argparse
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fall_eval as fe  # noqa: E402

CONFIGS = ("C1", "C2", "C3", "C4")
COUNT_KEYS = ("falls", "adl_videos", "TP", "FN", "FP", "repeat_alarms")
RATE_KEYS = ("sensitivity", "sensitivity_wilson95", "specificity", "precision", "precision_wilson95",
             "non_fall_hours", "false_alarms_per_hour", "false_alarms_per_hour_exact95", "latency_s_median")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--le2i-cache", required=True)
    ap.add_argument("--le2i-root", required=True)
    ap.add_argument("--ldev-json", required=True)
    ap.add_argument("--results-json", required=True, help="results/final/results.json, for the check")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ldev = json.load(open(args.ldev_json, encoding="utf-8"))["ldev_px"]
    seqs = fe.le2i_sequences(args.le2i_cache, args.le2i_root)
    by_scene = defaultdict(list)
    for s in seqs:
        by_scene[s["name"].split("__")[0]].append(s)

    rows = []
    for config in CONFIGS:
        total = fe.evaluate(seqs, config, ldev, fe.LE2I_FPS)
        per_scene = []
        for scene in sorted(by_scene):
            r = fe.evaluate(by_scene[scene], config, ldev, fe.LE2I_FPS)
            per_scene.append({"scene": scene, **{k: r[k] for k in COUNT_KEYS + RATE_KEYS}})
        for key in ("TP", "FP", "falls"):
            assert sum(row[key] for row in per_scene) == total[key], (config, key)
        rows.append({"config": config, "scenes": per_scene,
                     "all_scenes": {k: total[k] for k in COUNT_KEYS + RATE_KEYS}})

    # Check the all-scene rows against the main result (Le2i, app rule, no merge).
    main_results = json.load(open(args.results_json, encoding="utf-8"))
    for row in rows:
        ref = next(r for r in main_results
                   if r["dataset"] == "Le2i" and r["config"] == row["config"] and r["merge_gap_s"] is None)
        for key in ("TP", "FP", "falls"):
            assert ref[key] == row["all_scenes"][key], (row["config"], key)

    out = {"ldev_px": ldev, "fps": fe.LE2I_FPS, "window_s": 2.0,
           "note": "Scenes are the only grouping the datasets support; distance and lighting are not recorded.",
           "rows": rows}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    for row in rows:
        for s in row["scenes"]:
            print(f'{row["config"]} {s["scene"]:14s} falls={s["falls"]:3d} TP={s["TP"]:3d} '
                  f'sens={s["sensitivity"]} spec={s["specificity"]} prec={s["precision"]} '
                  f'FP={s["FP"]} FP/h={s["false_alarms_per_hour"]} hours={s["non_fall_hours"]} '
                  f'lat={s["latency_s_median"]}')
        a = row["all_scenes"]
        print(f'{row["config"]} ALL            falls={a["falls"]:3d} TP={a["TP"]:3d} sens={a["sensitivity"]} '
              f'FP={a["FP"]} FP/h={a["false_alarms_per_hour"]}')


if __name__ == "__main__":
    main()
