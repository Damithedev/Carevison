# Offline evaluation of the fall-detection rules

Code for Chapter 3 (Sections 3.5–3.10) and Chapter 4 of the dissertation.

## Files

- `cache_detections.py`: runs the application's detector and tracker once per recording and
  caches the raw detections. All configurations are then computed from the same cache.
- `fall_eval.py`: the rules (configurations C1–C4), the alarm and scoring rules, the threshold
  sweeps, the paired McNemar tests, and the command-line entry point.
- `test_app_equivalence.py`: checks that the offline C1 raises exactly the alarms of the
  application's own `FallDetector` on every cached recording.
- `robustness_scene.py`: the Le2i breakdown by scene for Section 4.4 (C1–C4 for each of the four
  annotated scenes, with the same scoring). Distance and lighting are not recorded in the datasets,
  so scene is the only grouping used.

The results are written to `thesis/results/final/`:

- `results.json`: every configuration on both datasets, with and without the 1 s merge variant.
- `sweep_all.json`: one-at-a-time threshold sweeps (Table 3.3).
- `paired_mcnemar.json`: exact McNemar tests on the falls each pair of configurations detects.
- `ldev.json`: the development reference length (298.23 px).
- `robustness_le2i_scene.json`: per-scene results on Le2i (Section 4.4). Its all-scene rows are
  checked against `results.json`.

## Rules and definitions

- Alarm rule for C1 and C2, as in `vision-worker/app/main.py`: an alarm starts when the initial
  conditions first hold for a track, and the state is cleared only by a detected frame in which
  they fail. A track missing from a frame keeps its state.
- Fall window: from the labelled start to two seconds after the labelled end. Alarms in it are
  detections (the first) or repeats. Frames in it are left out of the non-fall time used for
  false alarms per hour. `results.json` also gives the rate with the window counted.
- Merge variant: alarms on the same track one second apart or less are joined into one episode.
- Ldev: median of the per-track reference torso lengths over `fall_test1` and `Fall2_Cam4`
  (development recordings, not reported as results).

## Reproducing the results

The detector weights are the pretrained `yolov8n-pose.pt` used by the application. The application
loads them by a relative path (`YOLO("yolov8n-pose.pt")` in `vision-worker/app/detection/detector.py`),
so run these scripts from a folder that contains that file. Otherwise Ultralytics downloads a copy
into the current folder. Use the Python environment that has the application's requirements installed.

1. Cache the detections (one run per recording folder or video):

   ```bash
   python cache_detections.py <cache_ur_dir> <UR_Fall_cam0_RGB_sequence_folders_and_fall_test1_and_Fall2_Cam4>
   python cache_detections.py <cache_le2i_dir> <Le2i_video_files_with_annotations>
   ```

2. Check the offline rule against the application:

   ```bash
   python test_app_equivalence.py --ur-cache <cache_ur_dir> --le2i-cache <cache_le2i_dir>
   ```

3. Run the evaluation:

   ```bash
   python fall_eval.py --ur-cache <cache_ur_dir> --labels <urfall-cam0-falls.csv> \
       --le2i-cache <cache_le2i_dir> --le2i-root <Le2i_archive_folder> --out ../results/final
   ```

4. Run the Le2i scene breakdown (it reads `ldev.json` and `results.json` from step 3):

   ```bash
   python robustness_scene.py --le2i-cache <cache_le2i_dir> --le2i-root <Le2i_archive_folder> \
       --ldev-json ../results/final/ldev.json --results-json ../results/final/results.json \
       --out ../results/final/robustness_le2i_scene.json
   ```

The UR Fall labels (`urfall-cam0-falls.csv`) come from the dataset's posture labels. The Le2i
annotations are read from the `Annotation*` folders next to each `Videos` folder. The two Le2i
scenes without annotations (Lecture room and Office) are ignored.

## Known limitations

- The stillness configurations (C3, C4) are not in the application. The application's
  stillness block is commented out and cannot run as written.
- C2 and C4 use the frozen UR Fall reference length, which does not transfer to Le2i.
- The Le2i annotated end frame was checked by eye in two videos only (see Section 3.8).
