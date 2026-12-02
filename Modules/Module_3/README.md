# Module 3 - Image Filtering

**Gaussian Blur — Spatial & Frequency Domain.** Compares spatial-domain and frequency-domain Gaussian blurring of the same image.

**Methods:** Gaussian filtering, spatial convolution and Fourier transform.

For installation and local execution, see the [main README](../../README.md#installation-and-local-execution).

## Experiment

| Setting or result | Value |
|---|---|
| Gaussian kernel | 9 x 9 |
| Standard deviation | 2.0 |
| Image boundaries | Reflected; color channels filtered independently |
| Maximum absolute difference | 5.115908 × 10⁻¹³ |
| Mean absolute difference (MAE) | 8.668103 × 10⁻¹⁴ |

The two results agree within floating-point precision.

## Visitor workflow

Open **Module 3 > Apply Gaussian Blur to Your Own Image**.

1. Upload a JPG, JPEG or PNG image (the page shows the upload limit).
2. Choose an odd kernel size from 1 to 15 and a standard deviation from 0.1 to 5.0. The defaults, 1 and 0.1, leave the image unchanged.
3. Generate the kernel and apply both filters. Images above 4 megapixels show a processing-time warning.
4. Compare the two results and their difference values.

## Files

| Path | Content |
|---|---|
| `image_filtering.py` | Filtering functions |
| `display/` | Original image and both saved results |
| `../../Pages/app_module3.py` | Application page |
