# Results folders

- `final/`: the current evaluation, produced by `thesis/evaluation/fall_eval.py`. The dissertation
  tables and text use these numbers. The post-fall window is left out of the non-fall time, and
  alarms follow the application's rule (see `thesis/evaluation/README.md`).
- `urfall_cam0_rgb/`: the earlier run, before two changes: the post-fall window was counted as
  non-fall time, and a track that left the frame started a new alarm when it returned. It is
  superseded by `final/` and is kept on the author's machine only. It is not in this repository
  because it contains frames cut from the UR Fall dataset.
