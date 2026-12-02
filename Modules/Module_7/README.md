# Module 7 - Stereo Vision

Estimates real-world dimensions with a calibrated stereo pair of phones, using classical computer vision only.

| Question | Experiment | Where it runs |
|---|---|---|
| 1 | Calibrated Stereo Object Measurement | Website |
| 2 | Uncalibrated stereo (separate handwritten derivation; not an application experiment) | - |
| 3 | Room Measurement Using Stereo Videos | Saved results on the website; new measurements locally |

**Methods:** stereo calibration and geometric triangulation; for the room, also SIFT, floor-plane estimation and rigid registration.

For the combined website, see the [main README](../../README.md#installation-and-local-execution).

## Calibrated Stereo Object Measurement (Question 1)

### Setup and results

| Item | Value |
|---|---|
| Left / right camera | iPhone Air / iPhone 17 Pro Max |
| Photograph size | 4284 x 5712 px |
| Calibration | 30 stereo pairs, 8 x 6 inner corners, 20 mm squares |
| Calibration RMS reprojection error | 1.211 px (left), 1.302 px (right), 4.873 px (stereo) |
| Stereo baseline | 225 mm measured physically; 226.0877 mm calibrated (used for measurement) |
| Object | Notebook, 305 x 215 mm including its spine; three stereo pairs |
| Width mean absolute percentage error | **1.38%** |
| Height mean absolute percentage error | **1.69%** |

### Visitor workflow

Open **Module 7 > Run Your Own Experiment > Calibrated Stereo Object Measurement**.

1. Choose **Load Saved Calibration** or **Calibrate New Camera Setup**. For a new setup, enter the checkerboard settings, upload the photograph pairs, select **Run Stereo Calibration** and optionally **Download Calibration (.npz)**.
2. Upload one left and one right object photograph.
3. Select the four object corners in both photographs.
4. Select **Reconstruct 3D Points and Estimate Depth**, then view the depth and dimensions.
5. Optionally enter the actual dimensions and select **Validate Measurements**.

**Measure Another Stereo Pair** keeps the calibration; **Reset Experiment** starts over.

| Input | Requirement |
|---|---|
| Saved calibration | `.npz`, at most 1 MB |
| Checkerboard settings | 3-40 inner corners per side; square size 0.5-1000 mm |
| Calibration photographs | 8-50 left/right pairs, at least 8 accepted (15-30 recommended); shorter side at least 480 px |
| All photographs | JPEG or PNG, at most 30 MB and 50 megapixels each |
| Object photographs | Same image size as the calibration |

## Room Measurement Using Stereo Videos (Question 3)

### Setup

| Item | Value |
|---|---|
| Left / right camera | iPhone Air / iPhone 17 Pro Max (1x rear cameras) |
| Video | 2160 x 3840 px (portrait), about 30 fps; cameras not synchronized, frames selected independently |
| Viewpoints | Two for width and height (Wall A); three for length (Wall B) |
| Stereo baseline | 225 mm measured physically, used for room reconstruction |
| Camera lens height | 64 cm measured; used only as a supplementary check |
| Checkerboard | 8 x 6 inner corners, 20 mm squares |
| Calibration RMS reprojection error | 0.4825 px (left), 0.4756 px (right), 1.3081 px (stereo) |
| Calibration data | 36 left and 45 right corner sets; 22 stereo pairs |

The calibration estimated a baseline of 227.84 mm; its stored camera pose is not used directly for room measurement.

### Results

| Dimension | Estimated (cm) | Actual (cm) | Error | Standard deviation across frame sets (cm) |
|---|---:|---:|---:|---:|
| Width | **287.96** | 290.00 | 0.70% | 0.25 (5 sets) |
| Length | **380.23** | 393.70 | 3.42% | 1.06 (3 sets) |
| Height | **238.02** | 240.00 | 0.82% | 0.20 (5 sets) |

- The standard deviation describes consistency across frame sets, not accuracy. Two width/height frame sets share one left-camera frame.
- The length comparison provides an experimental estimate rather than a controlled accuracy validation. Tape-measurement conditions were not documented, geometric quality warnings were recorded, and no uncertainty analysis was computed for the length.
- Camera-height check: 64.27 cm (Viewpoint 1) and 64.02 cm (Viewpoint 2) estimated, 64.00 cm measured.

### Local room measurement

The website shows the saved results. New room measurements run **only on your own computer**, because high-resolution stereo videos need more memory than the public hosting provides. See [Installation and Execution](#installation-and-execution); the website's **Setup Instructions** page gives the same steps.

1. Choose **Calibrate My Cameras** (two checkerboard videos; defaults 8 x 6 inner corners and 20 mm squares; optional physically measured baseline) or **Upload Saved Calibration** (a previously downloaded JSON file; leaving the baseline at 0 uses the stored value).
2. Review the calibration, select **Accept Calibration & Continue** and optionally **Download Calibration (JSON)**.
3. Upload one left and one right room video per viewpoint (two or three viewpoints; default two for width and height, three for length).
4. Choose the frames, mark the wall boundaries, then select **Calculate Width and Height** or **Calculate Room Length**.
5. Review the results and select **Download Results** (JSON).

**Recording:** keep the stereo setup at one location and rotate it to cover each wall in overlapping views; use the same cameras and settings as in calibration; keep the scene still; show the wall boundaries and floor texture.

| Upload | Default limits in the local application |
|---|---|
| Calibration videos | 10-900 s and at most 40,000 frames each; left and right frame rates within 1 fps; 2,048 MB per file, 4,096 MB in total |
| Room videos | 1-120 s, 1-480 fps; 1,024 MB per video; 4,096 MB of temporary storage shared by both measurements |

Both accept MP4, M4V, MOV, MKV, WebM and AVI. Room videos must match the calibration resolution and orientation; they are not resized or rotated. H.265/HEVC decoding depends on the local OpenCV build.

## Installation and Execution

Developed and tested with Python 3.13.7 on macOS (Apple silicon); the verification tests and application startup were also checked with Python 3.12. Other systems have not been fully verified. At least 4 GB of available memory is recommended.

```bash
git clone https://github.com/jchowdhury94/CSC-8830-Computer-Vision-Projects-Jannati-Chowdhury.git
cd CSC-8830-Computer-Vision-Projects-Jannati-Chowdhury
python3.13 -m venv .venv                   # Windows PowerShell: py -3.13 -m venv .venv
source .venv/bin/activate                  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r Modules/Module_7/room_measurement_question_3/visitor_workflow/requirements.txt
python run_local.py                        # macOS/Linux without activation: .venv/bin/python run_local.py
```

This starts the website at <http://127.0.0.1:8501> and the room measurement application at <http://127.0.0.1:8640>. Choose **Module 7 > Run Your Own Experiment > Room Measurement Using Stereo Videos > Run Your Experiment (Local Only)**. Press Ctrl+C to stop.

- Options: `--website-port`, `--visitor-port` and `--calibration-memory-mb` (calibration memory limit, default 3000).
- Uploaded videos and extracted frames are temporary and expire after inactivity.
- The requirements file above covers the Module 7 pages and local application; the root `requirements.txt` covers the whole website.

## Files

| Path | Content |
|---|---|
| `stereo_measure/` | Stereo calibration, triangulation and measurement package |
| `object_measurement_question_1/` | Question 1 calibration, selected corners, results, display images and scripts |
| `room_measurement_question_3/room_measurement/` | Room estimation code, annotations and tests ([technical README](room_measurement_question_3/room_measurement/README.md)) |
| `room_measurement_question_3/visitor_workflow/` | Local application |
| `room_measurement_question_3/calibration/room_video/` | Room-video calibration file |
| `room_measurement_question_3/outputs/room_measurement/` | Saved results, display images and playback videos |
| `../../Pages/app_module7.py` | Website page |

## Reproducing the Saved Experiments

The website shows saved results without recomputing them. The original calibration photographs, object photographs and room recordings are not included in the repository.

**Question 1** (from `Modules/Module_7/object_measurement_question_1/`):

```bash
python verify_pipeline.py                 # check saved calibration, corners, results and display images
python run_calibration.py                 # recompute the calibration from saved checkerboard corners
python run_measurement.py --out DIR       # re-measure the three pairs (needs original photographs)
python verify_pipeline.py --full          # full check (needs original photographs)
python make_display_images.py             # rebuild display/ (needs original photographs)
```

Original photographs go in `data/calibration/{left,right}/` (`air_N.jpeg`, `pro_N.jpeg`, N = 1-30) and `data/object_measurement/{left,right}/` (`air_imageN.jpeg`, `pro_imageN.jpeg`, N = 1-3).

**Question 3:** file names and commands are in the [technical README](room_measurement_question_3/room_measurement/README.md). The room-video calibration file cannot be re-derived from this repository because the original fitting script is not available.

## Tests

From the repository root; tests that need private data are skipped when it is absent.

```bash
python -m pip install pytest
python -m pytest tests/test_module7_*.py
python -m pytest Modules/Module_7/room_measurement_question_3/room_measurement/tests
```

## Limitations

- Validated on one pair of phones, one object and one room.
- Results depend on calibration quality and manual corner or boundary selection.
- Room measurement assumes a rectangular room, uniform ceiling height, vertical walls and a planar floor. Hidden corners are inferred; height needs upper wall boundaries visible to the right camera.
- Room measurement accuracy depends on camera calibration quality; a low calibration or matching error alone does not establish measurement accuracy.
- The scene and relative camera positions must remain still.
- The visitor workflow has not been validated for every camera, recording setup or room.

## Resources

- Z. Zhang, "A flexible new technique for camera calibration," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 22, 1330-1334, 2000. <https://doi.org/10.1109/34.888718>
- D. G. Lowe, "Distinctive image features from scale-invariant keypoints," *International Journal of Computer Vision*, 60, 91-110, 2004. <https://doi.org/10.1023/B:VISI.0000029664.99615.94>
- M. A. Fischler and R. C. Bolles, "Random sample consensus," *Communications of the ACM*, 24, 381-395, 1981. <https://doi.org/10.1145/358669.358692>
- K. S. Arun, T. S. Huang and S. D. Blostein, "Least-squares fitting of two 3-D point sets," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-9, 698-700, 1987. <https://doi.org/10.1109/TPAMI.1987.4767965>
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004.
- [OpenCV camera calibration and 3D reconstruction documentation](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
- [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/)
- Libraries: [OpenCV](https://opencv.org/), [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [Pillow](https://python-pillow.org/), [Streamlit](https://streamlit.io/), [streamlit-image-coordinates](https://github.com/blackary/streamlit-image-coordinates)
