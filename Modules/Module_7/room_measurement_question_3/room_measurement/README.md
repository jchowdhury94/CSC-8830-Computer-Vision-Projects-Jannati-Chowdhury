# room_measurement – technical reference (Module 7, Question 3)

This package implements the room-measurement estimator of Question 3 (classical computer vision only): **Wall A** (width and height, two
viewpoints) and **Wall B** (length, three viewpoints). It is a short technical reference; the objective, experimental setup, method, results
and limitations are in the [Module 7 README](../../README.md#4-question-3--room-measurement-using-stereo-videos).

**Base directory.** Relative paths below are relative to `Modules/Module_7/room_measurement_question_3/` (the *Question 3 directory*) unless
they start with `Modules/`. Commands are run from the repository root.

## Contents

| Path | Purpose |
|---|---|
| `features.py`, `pose.py`, `geometry.py`, `measure.py`, `lines.py`, `pipeline.py` | Wall A estimator: SIFT matching, shared stereo pose, triangulation and floor plane, boundary lines, corner inference and registration, end-to-end run. In the code the shared stereo-pose estimator is called "Method J". |
| `uncertainty.py` | Wall A uncertainty: quadrature of the frame-set/matching bootstrap, the pose-method difference, boundary perturbations and an assumed intrinsics perturbation; reported at ±1.96σ. |
| `three_view_wall_b.py`, `three_view_quality.py` | Wall B: per-viewpoint stereo pose and floor plane, registration of viewpoints 1 and 3 onto viewpoint 2, end-corner distance (the length), and quality classification of each frame set. |
| `calibration.py`, `frames.py` | Loading and validating the room-video calibration file; reading the private videos (hashing, manifest check, deterministic frame extraction by index). Videos are only read. |
| `validation.py` | The only code that knows the measured room size; the estimation code cannot import it (checked by a test). |
| `visitor_annotations.py`, `visitor_calibration.py`, `visitor_video_validation.py`, `stage_f2_boundary_detection.py` | Used by the standalone application: boundary refinement, calibration adapter, video checks and optional classical boundary suggestions. |
| `visitor_method_j_adapter.py` | Runs the unchanged two-viewpoint estimator on a visitor's calibration, frames and annotations and classifies the outcome. |
| `visitor_measurement.py`, `visitor_frame_selection.py`, `visitor_uncertainty.py` | Shared definitions the application imports (job limits, calibration check, failure wording, outcome rule). They also contain an earlier staged measurement workflow, frame selector and calibration-uncertainty analysis that the application's pages do not run and that produced none of the saved results. |
| `display_data.py` | Read-only loader for the website's results page (saved JSON, display images, playback videos). |
| `config/` | `frame_manifest.json` (Wall A videos with SHA-256 hashes, frame counts and the five frame sets), `wall_boundary_annotations.json` (Wall A boundary seeds) and `wall_b_three_viewpoint_annotations.json` (Wall B lines of the three frame sets). |
| `reference/` | `method_j_experiment_reference.json`, reference values from the original experiment used by regression tests. |
| `tools/` | Scripts that regenerate the display images (`make_display_images.py`, `make_calibration_and_boundary_images.py`), the playback videos (`make_display_videos.py`) and the exported calibration file (`export_recipe_a_calibration.py`) from the original recordings (the export script needs the original fit's saved output, which is not included). |

The visitor application is in `visitor_workflow/`, its upload and worker components in `f8_chunk_poc/`, and the boundary-annotation helper in
`annotation_ui/`; the calibration file is `calibration/room_video/room_video_recipe_a_calibration.json` and the saved results are in
`outputs/room_measurement/`.

## Wall A in brief

1. SIFT (up to 12,000 features) with Lowe's ratio test, 0.75 between the left and right camera and 0.85 between the two viewpoints, and a
   mutual check; matches across viewpoints link four-view tracks.
2. Shared stereo pose with the 225 mm baseline fixed: eight-point start, Tukey-robust Sampson epipolar cost over all stereo matches, then the
   four-view track reprojection cost. If the start is degenerate, a parallel-camera fallback is used. No measured dimension enters the fit.
3. Floor plane through reconstructed points in the lower image (robust, deterministic).
4. Boundary lines: manual seeds, then automatic sub-pixel edge search and robust line fits.
5. Bottom corner: intersection of the left- and right-camera planes of the vertical wall edge with the floor plane; top corner from the viewing ray
   through the ceiling intersection and the vertical edge.
6. Registration of viewpoint 1 onto viewpoint 2 (seeded RANSAC, 40 mm); width is the distance between the registered bottom corners, height the
   mean top height.

Manual inputs: frame selection, boundary seeds and windows, the 225 mm baseline and the choice of corners. Everything else is computed.
Coordinates are in millimetres in the left-camera frame (x right, y down, z forward).

## Wall B in brief

Three viewpoints and three frame sets (frames 60, 150 and 240 of all six videos). Each viewpoint has its own stereo pose and floor plane; two points are
marked along each required vertical wall edge of viewpoints 1 and 3, separately for every frame set; viewpoints 1 and 3 are registered onto viewpoint 2 from cross-view matches (ratio 0.90
between neighbouring viewpoints); the length is the 3D distance between the two outer bottom corners. No confidence interval is computed for the length.  (In the code, the width/height measurement is "Wall A" and the length
measurement is "Wall B".)

## Private inputs

The original recordings are not in Git. To reproduce an experiment, place them under `data/room_measurement/`:

- Wall A: `calibration_videos/` containing `left_air_wall_left`, `right_pro_wall_left`, `left_air_wall_right` and `right_pro_wall_right`
  (checked against `config/frame_manifest.json` before every run).
- Wall B: `wall_b_three_viewpoints/` containing `left_air_2_{1,2,3}.MOV` and `right_pro_2_{1,2,3}.MOV`. The annotations are already in
  `room_measurement/config/wall_b_three_viewpoint_annotations.json`.
- Display images only: `calibration_videos/left_air.MOV` and `right_pro.MOV` (checkerboard recordings).

`tools/make_display_videos.py` also needs `imageio-ffmpeg`, which is listed in the repository's root `requirements.txt` (not in the application's
requirements file).

The room-video calibration cannot be re-derived from this repository: the original exploratory fitting script is not available.

## Reproduction commands

```bash
# Wall A (--quick uses fewer uncertainty replicates). Existing results are not overwritten without --overwrite.
python Modules/Module_7/room_measurement_question_3/run_room_measurement.py --out DIR [--quick] [--skip-uncertainty]

# Wall B against the accepted values (opt-in, needs the private recordings)
M7_REAL_VIDEO_TESTS=1 python -m pytest Modules/Module_7/room_measurement_question_3/room_measurement/tests/test_three_view_real_data.py

# Synthetic-data tests (no private data needed)
python -m pytest Modules/Module_7/room_measurement_question_3/room_measurement/tests tests/test_module7_room_measurement.py
```

`run_room_measurement.py` writes `estimation_result.json` first and only then compares with the measured size (`validation.json`); the final
dimensions are never hard-coded. The saved results shown on the website are not modified by these commands unless `--out` points at them with
`--overwrite`.
