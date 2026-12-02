# CSC 8830 - Computer Vision Projects

- **Student:** Jannati Chowdhury
- **University:** Georgia State University
- **Semester:** Fall 2026
- **Instructor:** Dr. Ashwin Ashok
- **Web application:** <https://jannati-chowdhury-computer-vision-projects.streamlit.app/>
- **Repository:** <https://github.com/jchowdhury94/CSC-8830-Computer-Vision-Projects-Jannati-Chowdhury>

Course projects for Modules 2, 3, 4, 6 and 7, presented in one Streamlit application. Each module shows saved experiments and lets visitors process their own inputs (new room measurements run locally). The web application needs no installation.

## Modules

### Module 2 - 2D Object Measurement

Measures flat objects from photographs taken with a calibrated smartphone.

- **Methods:** Zhang camera calibration and geometric object measurement.
- **Result:** Mean percentage error of 1.75% for width and 2.19% for height over 20 trials.
- [Module 2 documentation](Modules/Module_2/README.md)

### Module 3 - Image Filtering

**Gaussian Blur — Spatial & Frequency Domain.**

- **Methods:** Gaussian filtering, spatial convolution and Fourier transform.
- **Result:** The spatial and frequency-domain outputs agree within floating-point precision (maximum absolute difference 5.12 × 10⁻¹³).
- [Module 3 documentation](Modules/Module_3/README.md)

### Module 4 - Edge Detection, Boundary Detection, and Features

**Human Boundary Detection in RGB Images** and **in Thermal Images**, with classical methods compared against SAM2.

- **Methods:** Canny edge detection, GrabCut, thermal color segmentation and SAM2.
- **Result:** Thermal classical-to-SAM2 mask IoU of 0.9813 (agreement between methods, not measured accuracy).
- [Module 4 documentation](Modules/Module_4/README.md)

### Module 6 - Optical Flow and Structure from Motion

**Part A - Optical Flow and Motion Tracking.** Tracks a soda can in two videos.

- **Methods:** Shi–Tomasi feature detection and pyramidal Lucas–Kanade optical flow.
- **Result:** Mean displacement of 0.82 px/frame (horizontal) and 0.99 px/frame (diagonal). Manual validation positions were within 0.32 px of OpenCV, which is a computational reference rather than ground truth.
- [Part A documentation](Modules/Module_6/Part_A/README.md)

**Part B - Structure from Motion Reconstruction.** Reconstructs a book cover from four photographs. Corner positions came from assisted visual identification followed by manual review and verification; interior points were identified automatically.

- **Methods:** SIFT, RANSAC and Tomasi–Kanade factorization.
- **Result:** Edge errors of 1.46% to 9.98%, with the scale set from the measured width and height.
- [Part B documentation](Modules/Module_6/Part_B/README.md)

### Module 7 - Stereo Vision

**Calibrated Stereo Object Measurement** and **Room Measurement Using Stereo Videos**. The uncalibrated stereo question is a separate handwritten derivation.

- **Methods:** Stereo calibration, geometric triangulation, floor-plane estimation and rigid registration.
- **Results:** Notebook mean absolute percentage error of 1.38% (width) and 1.69% (height). Room width, length and height of 287.96, 380.23 and 238.02 cm against 290.00, 393.70 and 240.00 cm measured; the length comparison is an experimental estimate, not a controlled accuracy validation.
- [Module 7 documentation](Modules/Module_7/README.md)

## Installation and Local Execution

**Python:** originally developed and tested with Python 3.13.7 on macOS (Apple silicon). `.python-version` specifies 3.12, and the notes in `requirements.txt` specify 3.12 for the Streamlit Community Cloud deployment. Other configurations have not been fully verified.

**Git** is required, including during installation because SAM2 is installed from its GitHub repository.

On macOS or Linux:

```bash
git clone https://github.com/jchowdhury94/CSC-8830-Computer-Vision-Projects-Jannati-Chowdhury.git
cd CSC-8830-Computer-Vision-Projects-Jannati-Chowdhury
python -m venv .venv
source .venv/bin/activate
SAM2_BUILD_CUDA=0 python -m pip install -r requirements.txt
python -m streamlit run home.py
```

Open the URL printed by Streamlit and choose a module. The first SAM2 run downloads the official SAM 2.1 Hiera Tiny checkpoint (about 156 MB); set `SAM2_CHECKPOINT` to use an existing local copy.

**Local room measurement (Module 7)** uses a separate launcher, `run_local.py`. See [Module 7 installation and execution](Modules/Module_7/README.md#installation-and-execution).

**Tests:**

```bash
python -m pip install pytest
python -m pytest tests
```

Tests that need private photographs or recordings are skipped when those files are absent.

## Repository Structure

```text
.
├── README.md
├── home.py                    application entry point
├── home_navigation.py         shared navigation
├── select_cards.py            shared selection cards
├── run_local.py, local_mode.py    local room-measurement launcher
├── requirements.txt
├── .python-version
├── uv.toml
├── Pages/                     app_module2.py, app_module3.py, app_module4.py, app_module6.py, app_module7.py
├── Modules/
│   ├── Module_2/              README.md
│   ├── Module_3/              README.md
│   ├── Module_4/              README.md
│   ├── Module_6/
│   │   ├── Part_A/            README.md
│   │   └── Part_B/            README.md
│   └── Module_7/              README.md
│       └── room_measurement_question_3/room_measurement/    README.md
└── tests/
```

## Deployment Limitations

- New room measurements from stereo videos run only locally; the web application shows the saved room experiment.
- Visitor workflows have file-size, resolution and duration limits, listed in the module documentation.
- SAM2 needs its checkpoint at first use and can be limited by the memory and processing power of the host.
- Original videos and several original photograph sets are not included in the repository, so some experiments cannot be fully reproduced from a clone.
