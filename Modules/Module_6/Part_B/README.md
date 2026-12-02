# Part B - Structure from Motion Reconstruction

Reconstructs the front cover of the book *The Swan's Daughter*, an approximately planar object, from four viewpoints.

**Methods:** SIFT, RANSAC and Tomasi–Kanade factorization.

For installation and local execution, see the [main README](../../../README.md#installation-and-local-execution).

## Experiment

- **Object:** book cover, measured 14.5 x 21.7 cm.
- **Photographs:** `IMG_7596`, `IMG_7597`, `IMG_7598` and `IMG_7603` (Views 1-4), iPhone 17 Pro Max rear wide camera, 6.765 mm, 4284 x 5712 px.
- **Points:** eight corresponding points. P1-P4 are the top-left, top-right, bottom-right and bottom-left cover corners (title upright); P5-P8 are interior features.

The initial positions of the four book-cover corners in all four views were obtained through assisted visual identification and subsequently manually reviewed and verified. Four interior feature points were identified automatically using SIFT feature matching and RANSAC. All eight corresponding points were verified before reconstruction.

The verified corner coordinates replaced the automatic corner estimates in Views 2-4. The corner coordinates are visual estimates, not subpixel-refined ground truth. No interior point required manual correction. The coordinates and their provenance are recorded in `correspondence_selection.json`.

## Results

| Edge | Reference (cm) | Reconstructed (cm) | Error |
|---|---:|---:|---:|
| Top | 14.500 | 13.108 | 9.60% |
| Bottom | 14.500 | 15.948 | 9.98% |
| Left | 21.700 | 21.346 | 1.63% |
| Right | 21.700 | 22.016 | 1.46% |

## Limitations

- The reconstruction is orthographic and the object is only approximately planar.
- Accuracy depends on point localization; the rounded spine-side corners may shift with viewpoint.
- The measured dimensions set the scale, so the edge comparison is not an independent validation of scale.

## Visitor workflow

Open **Module 6 > Structure from Motion Reconstruction**:

1. Upload exactly four photographs: JPG, PNG or HEIC/HEIF, up to 25 MB each, 100 MB in total and 64 megapixels each.
2. Select the four corners in the first photograph, find the corresponding points automatically, then verify or correct all eight points in every photograph.
3. Enter the measured width and height in centimeters.
4. Reconstruct.
5. View the points, boundary, 3D reconstruction and edge measurements, and download **Points and Edges (CSV)**.

Changing the photographs, points or dimensions discards the dependent results; **Reset All** starts over. Visitor reconstructions use the visitor's own photographs and points and do not change the saved experiment.

## Files

| Path | Content |
|---|---|
| `automatic_landmark_experiment.py` | Runs the experiment and draws its figures |
| `sfm_pipeline.py` | Correspondence and reconstruction functions (shared with the visitor workflow) |
| `visitor_reconstruction.py` | Image decoding, features, point markers and CSV export |
| `results_data.py` | Loads the saved experiment for the results page |
| `correspondence_selection.json` | Verified corner coordinates, measured dimensions and provenance |
| `submission_images/` | The four photographs, full resolution, without location metadata |
| `sanitize_submission_images.py` | Recreates those copies from the local originals in `input/` (not in Git) |
| `output/revised/` | Final coordinates, reconstructed points, measurements, summary and figures |

## Reproduce the saved experiment

Install the repository `requirements.txt` (NumPy, OpenCV, Pillow, pillow-heif, Plotly). From the repository root:

```sh
.venv/bin/python Modules/Module_6/Part_B/automatic_landmark_experiment.py
```

The script reads the corner file and `submission_images/`, writes only `output/revised/` (overwriting the saved files there) and checks that no other Part B file changed. Add `--figures-only` to redraw the two results-page figures from the saved coordinates. Figure label fonts depend on the system (Arial on macOS, otherwise DejaVu).

## Resources

- C. Tomasi and T. Kanade, "Shape and motion from image streams under orthography: a factorization method," *International Journal of Computer Vision*, 9, 137-154, 1992. <https://doi.org/10.1007/BF00129684>
- D. G. Lowe, "Distinctive image features from scale-invariant keypoints," *International Journal of Computer Vision*, 60, 91-110, 2004. <https://doi.org/10.1023/B:VISI.0000029664.99615.94>
- M. A. Fischler and R. C. Bolles, "Random sample consensus," *Communications of the ACM*, 24, 381-395, 1981. <https://doi.org/10.1145/358669.358692>
