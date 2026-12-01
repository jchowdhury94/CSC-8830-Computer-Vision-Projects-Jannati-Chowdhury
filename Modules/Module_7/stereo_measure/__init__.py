"""Shared stereo calibration and measurement package of Module 7.

Calibration of a stereo camera pair, safe calibration file input/output, lens-distortion removal, triangulation and rectangle measurement,
used by the Question 1 scripts and web page and by the Question 3 application.  "Model B" is the saved 30-pair calibration of Question 1.
Imported as a package; it is not run directly.
"""
from .calibration import calibrate_model_b, load_model_b
from .measurement import load_selection, measure_pair
from .triangulation import triangulate

__all__ = ["calibrate_model_b", "load_model_b", "load_selection", "measure_pair", "triangulate"]
