# Module 7 – Stereo Vision

Module 7 estimates real-world sizes from a calibrated pair of cameras, using stereo photographs and stereo video. All methods are **classical
computer vision** (OpenCV and NumPy); no machine-learning or deep-learning model is used.

Public website: <https://jannati-chowdhury-computer-vision-projects.streamlit.app/> (open **Module 7 – Stereo Vision**).

## 1. Assignment Objectives and Experiments

| Question | Objective | Implementation |
|---|---|---|
| **1 – Calibrated Stereo Object Measurement** | Calibrate a stereo camera pair and estimate the Z-depth, width and height of a rectangular object (a notebook). | Saved experiment and an interactive visitor workflow on the website. |
| **2 – Uncalibrated Stereo** | Mathematical derivation. | Handwritten and **submitted separately**; there is no code, experiment or website page for it in this repository. |
| **3 – Room Measurement Using Stereo Videos** | Estimate the width, length and height of a rectangular room from stereo videos. | Saved experiment on the website; interactive visitor workflow in a local application. |

Both experiments use an **iPhone Air** as the left camera and an **iPhone 17 Pro Max** as the right camera.

## 2. Directory Structure

```text
Modules/Module_7/
├── README.md
├── stereo_measure/                  shared stereo calibration, triangulation and measurement package
├── object_measurement_question_1/   Question 1
│   ├── calibration/                 saved stereo calibration (model_b/) and checkerboard corners of 30 image pairs
│   ├── selections/                  saved object corners of the three notebook pairs
│   ├── outputs/                     saved measurement tables and visualizations
│   ├── display/                     reduced photographs shown by the website
│   ├── reference/                   reference values used by verify_pipeline.py
│   └── *.py                         calibration, measurement, verification and display-image scripts
└── room_measurement_question_3/     Question 3
    ├── room_measurement/            estimation code, saved annotations (config/), tests and technical README
    ├── visitor_workflow/            local visitor application
    ├── f8_chunk_poc/                video upload, calibration worker and memory limits used by the application
    ├── annotation_ui/               boundary-annotation helper used by the application
    ├── calibration/room_video/      room-video calibration of both cameras
    ├── outputs/room_measurement/    saved results, display images and playback videos
    └── run_room_measurement.py, run_f8_integrated_app.py
```

The website page is `Pages/app_module7.py`; `run_local.py` (repository root) starts the website and the local application together.

## 3. Question 1 – Calibrated Stereo Object Measurement

### 3.1 Experimental setup

| | |
|---|---|
| Left / right camera | iPhone Air / iPhone 17 Pro Max |
| Photograph size | 4284 × 5712 px |
| Calibration data | 30 stereo checkerboard pairs, 8 × 6 inner corners, 20 mm squares |
| Physically measured baseline | 225 mm |
| Baseline estimated by calibration | 226.09 mm (used for triangulation) |
| Object | Notebook, 305 × 215 mm including its red spine |
| Measurement trials | Three stereo image pairs |

Calibration RMS reprojection error: 1.211 px (left), 1.302 px (right), 4.873 px (stereo).

### 3.2 Method

1. **Stereo Camera Calibration.** Each camera is calibrated from the checkerboard corners (`cv2.calibrateCamera`; radial coefficients k1 and
   k2, with k3 and tangential distortion fixed at zero). `cv2.stereoCalibrateExtended` with fixed intrinsics then estimates the rotation R and
   translation T between the cameras.
2. **Stereo Image Acquisition.** The notebook is photographed with the calibrated pair at three positions and orientations.
3. **Corresponding Corner Selection.** The same four corners (top-left, top-right, bottom-right, bottom-left) are selected manually in both
   images.
4. **3D Reconstruction and Z-Depth Estimation.** The selected pixels are undistorted and triangulated (`cv2.triangulatePoints`) with
   P_L = [I | 0] and P_R = [R | T]. The Z-depth is the corner coordinate along the left camera's optical axis.
5. **Object Dimension Estimation.** Edge lengths are 3D Euclidean distances. Width is the mean of the top and bottom edges; height is the
   mean of the left and right edges.
6. **Measurement Validation.** The estimates are compared with the physically measured dimensions, which are not used in the estimation. The
   only metric scale comes from the checkerboard square size.

### 3.3 Results

| Pair | Mean Z-depth (mm) | Width (mm) | Height (mm) | Width: absolute percentage error | Height: absolute percentage error |
|---|---:|---:|---:|---:|---:|
| 1 | 789.39 | 301.93 | 212.05 | 1.01% | 1.37% |
| 2 | 779.04 | 300.46 | 208.95 | 1.49% | 2.82% |
| 3 | 767.03 | 299.94 | 213.10 | 1.66% | 0.88% |

Mean absolute percentage error over the three pairs: **1.38% (width)** and **1.69% (height)**.

### 3.4 Visitor workflow

Open **Module 7 > Run Your Own Experiment > Calibrated Stereo Object Measurement**. The six steps are the same as above.

1. **Calibration.** Upload a calibration file saved earlier (`.npz`, at most 1 MB), or calibrate a new camera setup: enter the checkerboard's
   inner corners (3–40 per side) and square size (0.5–1000 mm) and upload 8–50 left/right photograph pairs (at least 8 valid pairs;
   15–30 recommended). The finished calibration can be downloaded and uploaded again later.
2. **Photographs.** Upload one left and one right photograph (JPEG or PNG, at most 30 MB each) with the calibration's image size.
3. **Corners.** Select the four corners in each image; a zoomed view allows precise placement.
4. **Reconstruction.** Obtain the 3D corner coordinates and the mean Z-depth.
5. **Dimensions.** Obtain the width, height and edge lengths.
6. **Validation (optional).** Enter the actual width and height to obtain the absolute and absolute percentage errors.

Visitor measurements use only the visitor's calibration, never the saved experiment's calibration, and do not modify the saved results.

## 4. Question 3 – Room Measurement Using Stereo Videos

The experiment has two measurement stages: **Room Width and Height Measurement** on one wall, and **Room Length Measurement** on an adjacent
wall.

### 4.1 Experimental setup

| | |
|---|---|
| Left / right camera | iPhone Air / iPhone 17 Pro Max (1× rear cameras) |
| Video | 2160 × 3840 px (portrait), approximately 30 fps |
| Physically measured stereo baseline | 225 mm, held fixed during estimation |
| Physically measured camera lens height | 64 cm (supplementary check only) |
| Calibration checkerboard | 8 × 6 inner corners, 20 mm squares |
| Calibration file | `room_measurement_question_3/calibration/room_video/room_video_recipe_a_calibration.json` |

For each wall, the stereo setup stayed at one fixed location and was **rotated** to capture overlapping viewpoints. The original experiment
used **two viewpoints for width and height** (four videos) and **three viewpoints for length** (six videos).

### 4.2 Method

1. **Stereo Camera Calibration.** Checkerboard videos give each camera's intrinsic matrix and lens distortion. The relative camera pose is
   re-estimated from the room recordings; the measured baseline fixes the metric scale.
2. **Room Video Acquisition.** Both cameras record each viewpoint. The recordings are not synchronized, so a static scene is assumed.
3. **Frame Selection and Boundary Annotation.**
   - *Width and height:* five frame sets selected by image sharpness (variance of the Laplacian). Approximate boundary seed lines are set
     manually and refined automatically from image gradients with robust line fits.
   - *Length:* three frame sets (frames 60, 150 and 240 of all six videos). The wall-corner edges at Viewpoints 1 and 3 are marked manually
     with two points each, separately for every frame set.
4. **Dimension Estimation.**
   - SIFT features are matched with Lowe's ratio test and a mutual-consistency check (ratio 0.75 between the cameras; between viewpoints,
     0.85 for width and height and 0.90 for length).
   - The stereo pose is estimated from epipolar geometry (E = [T]ₓR) with robust refinement: one shared pose for width and height, and one
     pose per viewpoint for length.
   - Matches are triangulated, and a floor plane is fitted robustly to the lower image points.
   - Each marked wall edge is back-projected to a plane in both cameras; the intersection with the floor plane gives the bottom corner, even
     when it is partly hidden. For height, the ceiling boundary in the right camera gives the top corner.
   - Viewpoints are registered with a rigid transformation found by RANSAC and refined by singular value decomposition: Viewpoint 1 onto
     Viewpoint 2 (width and height), and Viewpoints 1 and 3 onto Viewpoint 2 (length).
   - Width and length are distances between bottom corners; height is the mean of the two end heights.
5. **Room Measurement Results.** Each dimension is the mean over its frame sets and is then compared with physical measurements. Physical
   room dimensions are used only for validation, never for estimation.

The saved manual inputs of the original experiment are in `room_measurement_question_3/room_measurement/config/`:

| File | Content |
|---|---|
| `frame_manifest.json` | Width and height: the four recordings (with SHA-256 hashes) and the five selected frame sets |
| `wall_boundary_annotations.json` | Width and height: boundary seed lines |
| `wall_b_three_viewpoint_annotations.json` | Length: the hand-placed wall-corner and ceiling lines of frames 60, 150 and 240 (21 lines, in original 2160 × 3840 pixel coordinates). The length is computed from the corner lines |

The estimation code is described in the [technical README](room_measurement_question_3/room_measurement/README.md).

### 4.3 Results

| Dimension | Estimated | Actual | Absolute error | Absolute percentage error | Sample standard deviation | Frame sets used |
|---|---:|---:|---:|---:|---:|---:|
| Width | 287.96 cm | 290.00 cm | 2.04 cm | 0.70% | 0.25 cm | 5 of 5 |
| Length | 380.23 cm | 393.70 cm | 13.47 cm | 3.42% | 1.06 cm | 3 of 3 |
| Height | 238.02 cm | 240.00 cm | 1.98 cm | 0.82% | 0.20 cm | 5 of 5 |

The standard deviation describes consistency across frame sets, not accuracy. Two of the width/height frame sets share one left-camera
frame, so those sets are not independent.

### 4.4 Visitor workflow (local only)

The public website shows the saved results. Measuring a room from new videos runs **only on your own computer**, because processing
high-resolution stereo videos requires more memory than the public hosting environment provides. Start the application as described in
section 5.

1. **Calibration:** *Calibrate My Cameras* from two checkerboard videos, or *Upload Saved Calibration* (the JSON file downloaded after an
   earlier calibration). Review and accept the calibration.
2. **Room videos:** upload one left and one right video per viewpoint. Each measurement supports **two or three viewpoints**; the default is
   two for width and height and three for length.
3. **Frames and boundaries:** choose the frame sets and mark the wall boundaries.
4. **Calculation:** calculate the width and height, then the length.
5. **Results:** review the dimensions and download them.

| Upload (default limits in the local application) | Formats | Limits |
|---|---|---|
| Calibration videos | MP4, M4V, MOV, MKV, WebM, AVI | 10–900 s and at most 40,000 frames each; left and right frame rates within 1 fps; 2,048 MB per file, 4,096 MB in total |
| Room videos | MP4, M4V, MOV, MKV, WebM, AVI | 1–120 s and 1–480 fps each; 1,024 MB per video, with 4,096 MB of temporary storage shared by both measurements |

Room videos must have the same resolution and orientation as the calibration; they are never resized or rotated. File types are checked by
content, and H.265/HEVC decoding depends on the local OpenCV build. The application displays and enforces the limits in effect.

## 5. Installation and Execution

Developed and tested with **Python 3.13.7 on macOS (Apple silicon)**; other versions and operating systems have not been fully verified (the verification tests and application startup were also checked with Python 3.12). All
commands run from the repository root.

```bash
git clone https://github.com/jchowdhury94/CSC-8830-Computer-Vision-Projects-Jannati-Chowdhury.git
cd CSC-8830-Computer-Vision-Projects-Jannati-Chowdhury
python3.13 -m venv .venv                   # Windows PowerShell: py -3.13 -m venv .venv
source .venv/bin/activate                  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r Modules/Module_7/room_measurement_question_3/visitor_workflow/requirements.txt
python run_local.py                        # macOS/Linux without activation: .venv/bin/python run_local.py
```

| Application | Address |
|---|---|
| Website | <http://127.0.0.1:8501> |
| Room measurement application | <http://127.0.0.1:8640> |

Then choose **Module 7 > Run Your Own Experiment > Room Measurement Using Stereo Videos > Run Your Experiment (Local Only)**. The same
instructions are given on the website's **Setup Instructions** page. Press Ctrl+C to stop both applications. Other ports can be chosen with
`--website-port` and `--visitor-port`.

- **Dependencies.** The file above is sufficient for the Module 7 pages and the local application. The root `requirements.txt` covers the
  complete course website, including other modules.
- **Memory.** At least 4 GB of available memory is recommended. `run_local.py` limits a camera calibration to 3,000 MB
  (`--calibration-memory-mb` changes this). A room measurement starts only if enough memory is free.
- **Temporary files.** Uploaded videos and extracted frames are stored temporarily and expire after prolonged inactivity.

## 6. Reproducing the Saved Experiments

The website displays the saved results without recomputation. Running the applications and reproducing the original experiments are different
things: the applications run from a fresh clone, but re-estimating from raw images or video needs the original photographs and recordings, which
are large, private files that are **not included in the repository**.

| Included in the repository | Not included |
|---|---|
| Question 1 calibration, corrected checkerboard corners, selected object corners, result tables, visualizations, reduced photographs | Original calibration and object photographs |
| Question 3 room-video calibration file, frame selections, boundary annotations for both measurements, saved results, display images, reduced playback videos | Original room and checkerboard recordings |
| Estimation code and reproduction scripts | The script of the original exploratory fit that produced the room-video calibration file |

**Question 1** (from `Modules/Module_7/object_measurement_question_1/`):

```bash
python verify_pipeline.py                 # checks the saved calibration, corners, results and display images (repository files only)
python run_calibration.py                 # recomputes the calibration from the saved checkerboard corners and compares it
python run_measurement.py --out DIR       # re-measures the three pairs into DIR (requires the original object photographs)
python verify_pipeline.py --full          # also requires the original photographs
python make_display_images.py             # rebuilds display/ from the original photographs
```

To use the photographs, create the folders `data/calibration/{left,right}/` (`air_N.jpeg`, `pro_N.jpeg`, N = 1–30) and
`data/object_measurement/{left,right}/` (`air_imageN.jpeg`, `pro_imageN.jpeg`, N = 1–3).

**Question 3.** Place the recordings under `room_measurement_question_3/data/room_measurement/` with the file names given in the
[technical README](room_measurement_question_3/room_measurement/README.md), then run from the repository root:

```bash
# Width and height (needs the four wall recordings)
python Modules/Module_7/room_measurement_question_3/run_room_measurement.py --out DIR

# Length (needs the six three-viewpoint recordings; uses the included annotations; about 2 minutes and 2.5 GB of memory)
M7_REAL_VIDEO_TESTS=1 python -m pytest \
  Modules/Module_7/room_measurement_question_3/room_measurement/tests/test_three_view_real_data.py
```

**Room-video calibration.** The accepted calibration is provided as
`room_measurement_question_3/calibration/room_video/room_video_recipe_a_calibration.json`, including its fit quality and provenance. It cannot be
re-derived from this repository: the original fitting script is not available. `room_measurement/tools/export_recipe_a_calibration.py` records how
the file was exported from the fit's saved output, which is also not included.

## 7. Verification Tests

A focused set of tests checks the scientific computations and the saved results. They use synthetic data with known answers or committed files;
tests that need private data are skipped when it is absent. From the repository root:

```bash
python -m pip install pytest
python -m pytest tests/test_module7_*.py
python -m pytest Modules/Module_7/room_measurement_question_3/room_measurement/tests
```

| Test file | What it verifies |
|---|---|
| `tests/test_module7_user_calibration.py` | Stereo calibration: parameter recovery on synthetic rigs, distortion model, left/right correspondence, checkerboard detection |
| `tests/test_module7_calibration_io.py` | Calibration file round trip and validation; saved Question 1 results reproduce |
| `tests/test_module7_stereo.py` | Triangulation, Z-depth and dimensions equal the saved results; image coordinate mapping; upload checks |
| `tests/test_module7_visitor_annotations.py` | Boundary-line refinement, lens distortion and display-to-image coordinates |
| `tests/test_module7_room_measurement.py` | Stereo pose, floor plane, corner geometry, rigid registration, width and height; physical dimensions never enter the estimation |
| `tests/test_module7_application.py` | Website and room application load; saved results, annotations, images and videos are present and consistent |
| `room_measurement/tests/test_two_view_reconstruction.py` | Two-viewpoint application path returns the original estimator's numbers; unusable reconstructions are rejected |
| `room_measurement/tests/test_three_view_wall_b.py` | Three-viewpoint reconstruction recovers a known length |
| `room_measurement/tests/test_three_view_height.py` | Heights at the two wall ends |
| `room_measurement/tests/test_three_view_quality.py` | Quality rules and aggregation across frame sets |
| `room_measurement/tests/test_three_view_real_data.py` | Opt-in: the accepted length from the original recordings |

(The `room_measurement/` paths are inside `Modules/Module_7/room_measurement_question_3/`.)

## 8. Limitations

- Both experiments are approximate and were validated on one pair of phones, one object and one room.
- Calibration quality and manual corner or boundary selection affect accuracy.
- Question 3 assumes a rectangular room with a uniform ceiling height, vertical walls and a planar floor. Hidden or out-of-view corners are
  inferred from this geometry; height requires the upper wall boundaries to be visible to the right camera.
- Room estimates are sensitive to the camera intrinsics, and a small epipolar error alone does not prove that a reconstruction is metrically
  correct.
- The cameras are not synchronized; the scene and the relative camera positions must remain still.
- The visitor workflow has not been experimentally validated for every camera, recording configuration or room.

## 9. References

- Z. Zhang, "A flexible new technique for camera calibration," *IEEE TPAMI*, 22(11), 2000.
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004.
- D. G. Lowe, "Distinctive image features from scale-invariant keypoints," *IJCV*, 60(2), 2004.
- M. A. Fischler and R. C. Bolles, "Random sample consensus," *Communications of the ACM*, 24(6), 1981.
- K. S. Arun, T. S. Huang and S. D. Blostein, "Least-squares fitting of two 3-D point sets," *IEEE TPAMI*, 9(5), 1987.
- [OpenCV camera calibration and 3D reconstruction documentation](https://docs.opencv.org/)
- Libraries: [OpenCV](https://opencv.org/), [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/),
  [Pillow](https://python-pillow.org/), [Streamlit](https://streamlit.io/),
  [streamlit-image-coordinates](https://github.com/blackary/streamlit-image-coordinates).
