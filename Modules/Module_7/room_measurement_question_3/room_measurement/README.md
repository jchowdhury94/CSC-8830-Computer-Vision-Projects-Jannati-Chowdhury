# room_measurement - technical reference (Module 7, Question 3)

Room width and height (**Wall A**, two viewpoints) and room length (**Wall B**, three viewpoints) from stereo videos. The setup, results and limitations are in the [Module 7 README](../../README.md#room-measurement-using-stereo-videos-question-3). To run the application, see its [local installation instructions](../../README.md#installation-and-execution).

Paths are relative to `Modules/Module_7/room_measurement_question_3/` unless they start with `Modules/`. Run commands from the repository root.

## Code

| Path (in `room_measurement/` unless noted) | Purpose |
|---|---|
| `features.py`, `pose.py`, `geometry.py`, `measure.py`, `lines.py`, `pipeline.py` | Wall A estimator. The shared stereo-pose estimator is called "Method J" in the code. |
| `uncertainty.py` | Wall A uncertainty analysis |
| `three_view_wall_b.py`, `three_view_quality.py` | Wall B reconstruction and frame-set quality classification |
| `calibration.py`, `frames.py` | Calibration file loading and validation; video hashing, manifest check and frame extraction |
| `validation.py` | Comparison with the measured room size; the estimation code cannot import it (tested) |
| `visitor_annotations.py`, `visitor_calibration.py`, `visitor_video_validation.py`, `stage_f2_boundary_detection.py` | Application support: boundary refinement, calibration adapter, video checks, boundary suggestions |
| `visitor_method_j_adapter.py` | Runs the two-viewpoint estimator on visitor inputs |
| `visitor_measurement.py`, `visitor_frame_selection.py`, `visitor_uncertainty.py` | Definitions imported by the application. Some scripts and analyses in these files are not used by the application and produced no saved results. |
| `display_data.py` | Read-only loader for the website results page |
| `tools/` | Regenerate display images, playback videos and the exported calibration file from the original recordings |
| `visitor_workflow/`, `f8_chunk_poc/`, `annotation_ui/` (Question 3 directory) | Local application, upload and worker components, annotation helper |

## Configuration and calibration

| File | Content |
|---|---|
| `calibration/room_video/room_video_recipe_a_calibration.json` | Room-video calibration of both cameras (2160 x 3840 px; required for the saved experiment) |
| `room_measurement/config/frame_manifest.json` | Wall A recordings with SHA-256 hashes, frame counts and five frame sets |
| `room_measurement/config/wall_boundary_annotations.json` | Wall A boundary seed lines |
| `room_measurement/config/wall_b_three_viewpoint_annotations.json` | Wall B lines for frames 60, 150 and 240 (21 lines, original pixel coordinates) |
| `room_measurement/reference/method_j_experiment_reference.json` | Reference values for regression tests |

The calibration cannot be re-derived from this repository because the original fitting script is not available. `tools/export_recipe_a_calibration.py` records how the file was exported; its input is not included.

## Processing settings

| Setting | Value |
|---|---|
| Stereo baseline | 225 mm, fixed |
| SIFT features | up to 12,000 |
| Match ratio, left-right | 0.75, with mutual check |
| Match ratio, between viewpoints | 0.85 (Wall A), 0.90 (Wall B) |
| Viewpoint registration | Wall A: viewpoint 1 to 2, RANSAC threshold 40 mm. Wall B: viewpoints 1 and 3 to 2 |
| Units and frame | millimetres, left-camera frame |

Manual inputs are the frame selections, boundary lines, baseline and corner choices. No confidence interval is computed for the length.

## Private input files

The original recordings are not in the repository. To reproduce, place them under `data/room_measurement/`:

| Folder | Files | Used for |
|---|---|---|
| `calibration_videos/` | `left_air_wall_left.MOV`, `right_pro_wall_left.MOV`, `left_air_wall_right.MOV`, `right_pro_wall_right.MOV` | Wall A (checked against `frame_manifest.json`) |
| `wall_b_three_viewpoints/` | `left_air_2_{1,2,3}.MOV`, `right_pro_2_{1,2,3}.MOV` | Wall B |
| `calibration_videos/` | `left_air.MOV`, `right_pro.MOV` (checkerboard) | Display images only |

`tools/make_display_videos.py` also needs `imageio-ffmpeg` from the repository's root `requirements.txt`.

## Commands

```bash
# Wall A. --quick uses fewer uncertainty replicates; existing results need --overwrite.
python Modules/Module_7/room_measurement_question_3/run_room_measurement.py --out DIR [--quick] [--skip-uncertainty]

# Wall B against the saved accepted values (needs the private recordings; about 2 minutes and 2.5 GB of memory)
M7_REAL_VIDEO_TESTS=1 python -m pytest Modules/Module_7/room_measurement_question_3/room_measurement/tests/test_three_view_real_data.py

# Tests on synthetic and committed data
python -m pytest Modules/Module_7/room_measurement_question_3/room_measurement/tests tests/test_module7_room_measurement.py
```

## Outputs

`run_room_measurement.py` writes `estimation_result.json` and then `validation.json` to `DIR`. The saved results shown on the website are in `outputs/room_measurement/` (including `wall_b_accepted_results.json`) and change only if `--out` points there with `--overwrite`.
