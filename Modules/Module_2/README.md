# Module 2 - 2D Object Measurement

Estimates the width and height of flat objects from single photographs taken with a calibrated smartphone camera.

**Methods:** Zhang camera calibration and geometric object measurement.

For installation and local execution, see the [main README](../../README.md#installation-and-local-execution).

## Experimental setup

| Item | Value |
|---|---|
| Camera | iPhone 17 Pro Max, 1x main camera, 6.765 mm, f/1.78 |
| Photograph size | 4284 x 5712 px |
| Checkerboard | 8 x 6 inner corners, 20 mm squares |
| Calibration photographs | 20 taken, 18 accepted |
| Validation | 20 measurement trials, 5 objects, distances of 210, 220, 230 and 250 cm |

## Results

| Metric | Width | Height |
|---|---:|---:|
| Mean absolute error (cm) | 0.60 | 0.61 |
| Mean percentage error | 1.75% | 2.19% |
| Standard deviation of percentage error | 0.91% | 1.25% |
| Root mean square error (cm) | 0.68 | 0.70 |

Calibration reprojection error:

- RMS: 3.0875 px, stored in `camera_calibration.npz`.
- Mean: 2.358 px, recorded in the results shown by the application.

## Visitor workflow

Open **Module 2 > Run Your Own Experiment**.

1. **Calibrate Your Camera.** Load a saved `.npz` calibration (at most 1 MB) or calibrate a new camera.
   - New calibration: 10-40 photograph slots, at least 10 accepted photographs (15-25 recommended). Checkerboard inner corners 3-40 per side and square size 0.5-1000 mm; the defaults are 8 x 6 and 20 mm. A new calibration can be saved with **Download Calibration (.npz)**.
   - A saved file without an image resolution asks you to detect it from a calibration photograph or to enter it.
2. **Configure Your Experiment.** Choose the number of measurements (default 20, up to 100). A complete validation experiment needs at least 20 measurements at distances greater than 200 cm.
3. **Measure Your Objects.** Enter the object name, actual width and height and distance, upload a photograph, and click its corners in the order top-left, top-right, bottom-right, bottom-left.
4. **Experiment Results.** Review, edit or delete measurements and use **Download Results (CSV)**.

### Input requirements

- JPG, JPEG or PNG photographs.
- Measurement photographs must match the resolution of the active calibration and come from the same camera, lens and settings.
- The measured face should be flat and approximately parallel to the image plane.

Visitor photographs, calibrations and measurements are held for the current application session and are not persistently saved by the application.

## Relevant files

| Path | Content |
|---|---|
| `calibration_images/` | 20 original calibration photographs |
| `measurement_images/` | 20 original measurement photographs |
| `display/` | 11 images shown by the application |
| `camera_calibration.npz` | Calibration used for all 20 trials |
| `measurement_results.csv` | Recorded trials |
| `calibration.py` | Original calibration script |
| `measurement.py` | Original interactive measurement script |
| `analyze_results.py` | Error statistics from the recorded trials |
| `visitor_calibration.py`, `calibration_file.py` | Visitor calibration and calibration files |
| `../../Pages/app_module2.py` | Application page |

The original photographs are kept for reproducibility.

## Reproduction

Regenerating the calibration is not required to run the website.

> **Warning:** `calibration.py` overwrites `camera_calibration.npz`, and measurements approved in `measurement.py` are appended to `measurement_results.csv`. Work in a separate copy of this directory.

`measurement.py` opens image windows and needs a GUI-enabled OpenCV build (`opencv-python`); the repository requirements install the headless build.

The scripts use relative paths. From the repository root:

```bash
cp -R Modules/Module_2 ../Module_2_copy
cd ../Module_2_copy
python calibration.py        # calibration from calibration_images/
python measurement.py        # interactive measurement
python analyze_results.py    # statistics from measurement_results.csv
```

## Limitations

- Accuracy depends on calibration quality, corner selection, the entered distance and how parallel the object face is to the image plane.
- The results apply to the tested camera, objects and distances.

## Resources

- Z. Zhang, "A flexible new technique for camera calibration," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 22, 1330-1334, 2000. <https://doi.org/10.1109/34.888718>
- [OpenCV camera calibration and 3D reconstruction documentation](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)
