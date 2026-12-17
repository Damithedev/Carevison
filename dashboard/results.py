"""Read the scored evaluation results written by thesis/evaluation (thesis/results/final).

Files:
  results.json                 every configuration on both datasets, with and without the 1 s merge
  sweep_all.json               one-at-a-time threshold sweeps (Table 3.3)
  paired_mcnemar.json          exact McNemar tests on the falls each pair of configurations detects
  robustness_le2i_scene.json   Le2i results by annotated scene (Section 4.4)
  ldev.json                    the development reference length
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "thesis", "results", "final")

FILES = {
    "results": "results.json",
    "sweep": "sweep_all.json",
    "mcnemar": "paired_mcnemar.json",
    "robustness": "robustness_le2i_scene.json",
    "ldev": "ldev.json",
}

# Shown next to results that the thesis does not interpret.
NOTES = {
    ("Le2i", "C2"): "The reference length is frozen at its UR Fall value, so C2 does not transfer to Le2i (Section 4.5).",
    ("Le2i", "C4"): "The reference length is frozen at its UR Fall value, so C4 does not transfer to Le2i (Section 4.5).",
}


def load(key):
    path = os.path.join(RESULTS, FILES[key])
    if not os.path.exists(path):
        raise FileNotFoundError(f"{FILES[key]} is missing from thesis/results/final. Run the evaluation first.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def available():
    return {key: os.path.exists(os.path.join(RESULTS, name)) for key, name in FILES.items()}


def scenarios():
    """Every scored scenario: dataset, configuration and merge setting, with its headline numbers."""
    rows = []
    for r in load("results"):
        rows.append({
            "id": f"{r['dataset']}|{r['config']}|{'merge' if r['merge_gap_s'] else 'app'}",
            "dataset": r["dataset"],
            "config": r["config"],
            "merge": bool(r["merge_gap_s"]),
            "note": NOTES.get((r["dataset"], r["config"])),
            **{k: r.get(k) for k in (
                "falls", "adl_videos", "TP", "FN", "FP", "repeat_alarms", "precision", "F1",
                "sensitivity", "sensitivity_wilson95", "specificity", "specificity_wilson95",
                "precision_wilson95", "non_fall_hours", "false_alarms_per_hour",
                "false_alarms_per_hour_exact95", "false_alarms_per_hour_window_counted",
                "latency_s_median", "latency_s_range", "missed_falls", "adl_videos_with_alarms")},
        })
    return rows


def sweeps():
    out = []
    for block in load("sweep"):
        out.append({"dataset": block["dataset"], "rows": block["rows"]})
    return out


def mcnemar():
    return load("mcnemar")


def robustness():
    data = load("robustness")
    for row in data["rows"]:
        row["note"] = NOTES.get(("Le2i", row["config"]))
    return data


def ldev():
    return load("ldev")
