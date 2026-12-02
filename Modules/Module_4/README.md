# Module 4 - Edge Detection, Boundary Detection, and Features

Detects the boundary of a person in an RGB image and in a thermal (false-color) image using classical computer vision, and compares each result with SAM2 as a separate, non-classical method.

**Methods:** Canny edge detection, GrabCut, color thresholding with connected components (thermal), and SAM2 (SAM 2.1 Hiera Tiny) with a box prompt.

For installation and local execution, see the [main README](../../README.md#installation-and-local-execution).

## RGB experiment (Question 1)

| Setting or result | Value |
|---|---|
| Gaussian smoothing | 3 x 3, standard deviation 0.80 |
| Canny thresholds | 50 / 150 |
| GrabCut | 5 iterations, no morphological cleanup |
| Person rectangle | 1766 x 5620 px |
| Classical contour area | 6,574,847.0 px² |
| SAM2 | SAM 2.1 Hiera Tiny, box prompt, run on MPS |
| SAM2 predicted mask-quality score | 0.989319 (model estimate, not measured accuracy) |

The classical boundary included part of the connected cast shadow; SAM2 followed the person more closely.

## Thermal experiment (Question 2)

| Setting or result | Value |
|---|---|
| Image size | 1080 x 1440 px |
| Foreground components | 20 |
| Selected region | 392,206 px (25.22% of the image) |
| SAM2 box | top-left (263, 57), size 574 x 1380 px |
| SAM2 predicted mask-quality score | 0.977383 (model estimate, not measured accuracy) |
| IoU between classical and SAM2 masks | **0.9813** (agreement between the two masks, not measured accuracy) |

## Visitor workflow

Open Module 4 and choose **Detect Human Boundaries in Your Own RGB Image** or **Detect Human Boundaries in Your Own Thermal Image**.

| Workflow | Steps |
|---|---|
| RGB | Upload RGB Image, Select Person Rectangle (two clicks), Classical Method, SAM2, Compare Results |
| Thermal | Upload Thermal Image, Classical Method, SAM2 (select the rectangle here), Compare Results |

- **RGB settings (defaults):** Gaussian kernel 1, 3, 5 or 7 (3); standard deviation 0.1-3.0 (0.8); Canny lower threshold 0-255 (50), below the upper threshold 1-255 (150); GrabCut iterations 1-10 (5); optional morphological cleanup with a 3 or 5 kernel (off). The Canny result is shown separately and is not an input to GrabCut.
- **Thermal settings:** fixed. The classical method uses the displayed colors, not temperature values.
- **Outputs:** boundaries, masks, side-by-side comparison and mask IoU, shown on the page. Changing an input discards the dependent results; **Reset Experiment** starts over.

### Input requirements

- JPG, JPEG or PNG; the page shows the upload limit.
- Larger images are reduced for processing to at most 1,500 px on the longest side and about 500,000 pixels in total. Images are never enlarged, and masks and IoU use the processing size.

## SAM2 checkpoint

The checkpoint is not stored in Git. The application reuses verified local weights (`SAM2_CHECKPOINT`, default `~/Models/sam2/sam2.1_hiera_tiny.pt`) or downloads the official checkpoint (about 156 MB) when SAM2 is first needed.

## Relevant files

| Path | Content |
|---|---|
| `rgb_preprocessing.py`, `thermal_preprocessing.py` | Image decoding and processing size |
| `human_boundary.py`, `thermal_boundary.py` | Classical boundary detection |
| `sam2_comparison.py`, `sam2_runtime.py` | SAM2 inference and checkpoint handling |
| `requirements-sam2.txt` | Separate environment for offline SAM2 comparison |
| `display/` | Saved experiment images |
| `../../Pages/app_module4.py` | Application page |

## Offline SAM2 comparison

From the repository root, with SAM2 installed and an existing checkpoint file:

```bash
python -m Modules.Module_4.sam2_comparison --image IMAGE --box X Y WIDTH HEIGHT \
  --checkpoint /path/to/sam2.1_hiera_tiny.pt --output-dir NEW_DIR
```

It writes `sam2_mask.png`, `sam2_overlay.png` and `metadata.json`. Use `--device auto|mps|cuda|cpu` to choose the device.

## Limitations

- The classical RGB result depends on the selected rectangle and on contrast with the background; shadows and similar colors can affect it.
- The classical thermal result assumes the person is the largest warm-colored region; other warm objects or a different color palette can affect it.
- SAM2 results depend on the image and the selected rectangle.

## Resources

- J. Canny, "A computational approach to edge detection," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-8, 679-698, 1986. <https://doi.org/10.1109/TPAMI.1986.4767851>
- C. Rother, V. Kolmogorov and A. Blake, "GrabCut," *ACM Transactions on Graphics*, 23, 309-314, 2004. <https://doi.org/10.1145/1015706.1015720>
- N. Ravi et al., "SAM 2: Segment Anything in Images and Videos," 2024. <https://arxiv.org/abs/2408.00714>
- [SAM 2 (Meta AI)](https://ai.meta.com/research/sam2/) and [official implementation](https://github.com/facebookresearch/sam2)
- Assignment-provided thermal imaging resource: [Thermal infrared datasets for computer vision](https://blog.roboflow.com/thermal-infrared-dataset-computer-vision/)
