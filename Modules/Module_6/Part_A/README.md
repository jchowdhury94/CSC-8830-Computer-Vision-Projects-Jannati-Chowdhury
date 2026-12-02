# Part A - Optical Flow and Motion Tracking

Tracks the motion of a soda can in two videos.

**Methods:** Shi–Tomasi feature detection, pyramidal Lucas–Kanade optical flow and bilinear interpolation.

For installation and local execution, see the [main README](../../../README.md#installation-and-local-execution).

## Experiment

| | Video 1 | Video 2 |
|---|---:|---:|
| Motion | Horizontal | Diagonal |
| Duration | about 31 s | about 32 s |
| Decoded frames | 917 | 950 |
| Resolution | 1080 x 1920 | 1080 x 1920 |
| Mean horizontal displacement (px/frame) | +0.8176 | +0.9394 |
| Mean vertical displacement (px/frame) | +0.0126 | +0.2597 |
| Mean displacement magnitude (px/frame) | 0.8206 | 0.9914 |

Tracking settings (`optical_flow.py`):

| Setting | Value |
|---|---|
| Maximum corners, quality level | 50, 0.3 |
| Minimum distance, block size | 7 px, 7 px |
| Lucas–Kanade window, maximum pyramid level | 21 x 21, 3 |
| Termination | 30 iterations or epsilon 0.01 |

## Validation

For one feature on one pair of consecutive frames per video, the manually calculated positions differ from OpenCV's by less than 0.32 px, and the manual displacement magnitudes are about 31-33% larger. The manual value is a single-step estimate and OpenCV's is iterative pyramidal tracking; OpenCV is a computational reference, not independently measured ground truth. Details are in `output/`.

## Visitor workflow

Open **Module 6 > Optical Flow and Motion Tracking**:

1. Upload Your Video
2. Select the Object (rectangle)
3. Run Tracking (the defaults match the experiment; see **Advanced Settings (Optional)**)
4. Tracking Results, with downloads: Video (MP4), Tracking (CSV) and Summary (JSON)

**Input requirements:** MP4, MOV, M4V, AVI, MKV or WebM, up to 50 MB. Only the first 20 seconds are analyzed, at most 600 frames are tracked (longer selections skip frames evenly), and larger videos are reduced to 960 px on the longest side.

## Files

| Path | Content |
|---|---|
| `optical_flow.py` | Original tracking; shared settings and arrow drawing |
| `render_arrow_visualization.py` | Arrow videos from the saved tracking data |
| `extract_validation_frames.py`, `extract_validation_frames_video2.py` | Consecutive-frame validation images |
| `annotate_validation_frames.py` | Motion arrows on the validation comparisons |
| `manual_lucas_kanade_validation.py`, `manual_lucas_kanade_validation_video2.py` | Manual Lucas–Kanade estimates |
| `bilinear_interpolation_validation.py` | Bilinear interpolation check |
| `visitor_tracking.py` | Visitor workflow backend |
| `output/` | Tracking CSVs, arrow videos, validation images and reports |

## Reproduce the saved outputs

Install the repository `requirements.txt` (NumPy, OpenCV, imageio-ffmpeg). The original recordings, `input/video_1_horizontal.MOV` and `input/video_2_diagonal.MOV`, are kept locally and are not in Git. The first three commands need them; all use the saved tracking data (`output/video_<n>_tracking.csv`). From the repository root, in this order:

> **Warning:** These commands overwrite the corresponding saved files in `output/`. Use a separate copy of the repository to preserve the original results.

```sh
.venv/bin/python -m Modules.Module_6.Part_A.render_arrow_visualization
.venv/bin/python -m Modules.Module_6.Part_A.extract_validation_frames
.venv/bin/python -m Modules.Module_6.Part_A.extract_validation_frames_video2
.venv/bin/python -m Modules.Module_6.Part_A.manual_lucas_kanade_validation
.venv/bin/python -m Modules.Module_6.Part_A.manual_lucas_kanade_validation_video2
.venv/bin/python -m Modules.Module_6.Part_A.annotate_validation_frames
.venv/bin/python -m Modules.Module_6.Part_A.bilinear_interpolation_validation
```

Arrows are yellow, 1 px thick and magnified 30x (maximum 90 px), with 2 px feature markers; magnification affects drawing only.

`optical_flow.py --video 1` (or `2`) created the tracking data. It asks for a hand-drawn rectangle around the can and **overwrites the tracking CSV**; the rectangle is not saved, so a new selection can give different features. It needs an OpenCV build with window support (`opencv-python`), while the requirements install the headless build.

## Limitations

- Validation covers one feature on one frame pair per video.
- Results depend on the selected rectangle and the detected features.

## Resources

- J. Shi and C. Tomasi, "Good features to track," *CVPR*, 593-600, 1994. <https://doi.org/10.1109/CVPR.1994.323794>
- [OpenCV documentation](https://docs.opencv.org/4.x/)
