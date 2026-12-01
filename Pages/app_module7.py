"""Module 7 - Stereo Vision: the website page for calibrated stereo object measurement (Question 1) and room measurement from stereo
videos (Question 3).

Role: shows both saved experiments, runs the Question 1 visitor workflow, and gives the Setup Instructions and the link to the local room
measurement application.  It performs no room-video processing.

Inputs: the saved calibration, corner selections, result tables, display images and videos under Modules/Module_7/; for the visitor
workflow, the uploaded calibration or checkerboard photographs, the left/right object photographs, the selected corners and optional
physical dimensions.
Outputs: the rendered page and a downloadable calibration (.npz).  Saved experiment files are never modified.

Usage: registered as the "/module-7" page by home.py (``python -m streamlit run home.py``, or ``python run_local.py``).
"""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

MODULE_DIR = Path(__file__).resolve().parents[1] / "Modules" / "Module_7"
Q3_DIR = MODULE_DIR / "room_measurement_question_3"
for _p in (str(MODULE_DIR), str(Q3_DIR)):    # MODULE_DIR: the shared stereo_measure package; Q3_DIR: room_measurement (results page reader)
    if _p not in sys.path:
        sys.path.insert(0, _p)

ROOT_DIR = str(Path(__file__).resolve().parents[1])
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import local_mode  # noqa: E402  (set by run_local.py only; never true on the public deployment)
from home_navigation import nav_row  # noqa: E402
from select_cards import card_link, panel_label, select_css  # noqa: E402  (card design shared with the standalone room measurement app)
from stereo_measure import calibration_wizard as wiz  # noqa: E402
from stereo_measure import load_model_b, load_selection  # noqa: E402
from stereo_measure import selection as sel  # noqa: E402
from stereo_measure import corner_drag as cd  # noqa: E402
from stereo_measure.calibration_io import CalibrationFileError, export_calibration, load_calibration  # noqa: E402
from stereo_measure.config import (CORNER_NAMES, IMAGE_SIZE, NOTEBOOK_PAIR_IDS, OUTPUT_DIR,  # noqa: E402
                                   PATTERN, SQUARE_MM)
from stereo_measure.live import measure_points  # noqa: E402
from room_measurement import display_data as room_data  # noqa: E402  (JSON/image reader only: no estimator, no ground truth)
from visitor_workflow import f8_setup_figures as room_figures  # noqa: E402  (static SVG diagrams only)

Q1_DIR = MODULE_DIR / "object_measurement_question_1"
DISPLAY_DIR = Q1_DIR / "display"
CALIB_SAMPLE_PAIR = 8       # one matching left/right checkerboard pair (cropped display copies)
CALIB_SAMPLE_IMAGES = {side: DISPLAY_DIR / f"calibration_sample_{side}_pair_{CALIB_SAMPLE_PAIR}.jpg" for side in ("left", "right")}
ACCENT = "#C9363E"
# st.session_state["m7_visitor_model"] is the active visitor calibration (computed here or loaded from a file); it never falls back
# to Model B. Object measurement is enabled exactly while a visitor calibration is active (m7_measurement_enabled mirrors that).

# Styles are scoped by widget keys (Streamlit adds the class st-key-<key>), so no other expander or button is affected.
def _svg_mask(path):
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'><path d='{path}'/></svg>"
    url = "url(\"data:image/svg+xml;utf8," + svg.replace("<", "%3C").replace(">", "%3E").replace("#", "%23") + "\")"
    return f"-webkit-mask-image: {url}; mask-image: {url};"


# Material Symbols "photo_camera" and "expand_more" outlines (Apache 2.0)
CAMERA_MASK = _svg_mask("M12 15.2a3.2 3.2 0 1 0 0-6.4 3.2 3.2 0 0 0 0 6.4zM9 2 7.17 4H4c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V6"
                        "c0-1.1-.9-2-2-2h-3.17L15 2H9zm3 15c-2.76 0-5-2.24-5-5s2.24-5 5-5 5 2.24 5 5-2.24 5-5 5z")
CHEVRON_MASK = _svg_mask("M16.59 8.59 12 13.17 7.41 8.59 6 10l6 6 6-6z")

EXPANDER_CSS = f"""
.st-key-m7_calib_ref details {{
    border: 2px solid {ACCENT} !important; border-radius: 14px; overflow: hidden;
}}
.st-key-m7_calib_ref details > summary {{
    position: relative; padding: 1.15rem 3.6rem; cursor: pointer; width: 100%; box-sizing: border-box;
}}
.st-key-m7_calib_ref details > summary:hover {{ background: color-mix(in srgb, {ACCENT} 12%, transparent); }}
.st-key-m7_calib_ref details > summary:focus-visible {{ outline: 3px solid {ACCENT}; outline-offset: -5px; }}
.st-key-m7_calib_ref details > summary [data-testid="stMarkdownContainer"] p {{ margin: 0; line-height: 1.55; }}
.st-key-m7_calib_ref details > summary strong {{ font-size: 1.35rem; font-weight: 700; }}
/* Streamlit's single icon slot swaps the left icon for a chevron when open; hide it and draw both icons here. */
.st-key-m7_calib_ref details > summary [data-testid="stExpanderIcon"],
.st-key-m7_calib_ref details > summary [data-testid="stExpanderToggleIcon"],
.st-key-m7_calib_ref details > summary [data-testid="stIconMaterial"],
.st-key-m7_calib_ref details > summary > span > span:first-child {{ display: none; }}
.st-key-m7_calib_ref details > summary::before, .st-key-m7_calib_ref details > summary::after {{
    content: ""; position: absolute; top: 50%; width: 1.9rem; height: 1.9rem; margin-top: -0.95rem;
    background-color: {ACCENT}; -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;
    -webkit-mask-position: center; mask-position: center; -webkit-mask-size: contain; mask-size: contain;
}}
.st-key-m7_calib_ref details > summary::before {{
    left: 1.2rem; {CAMERA_MASK}
}}
.st-key-m7_calib_ref details > summary::after {{
    right: 1.2rem; transition: transform 0.2s ease; {CHEVRON_MASK}
}}
.st-key-m7_calib_ref details[open] > summary::after {{ transform: rotate(180deg); }}
.st-key-m7_calib_ref [data-testid="stExpanderDetails"] {{ padding: 0.5rem 1.35rem 1.25rem; }}
"""
# "Measure Another Stereo Pair": compact secondary button with the red outline and normal theme text.
BUTTON_CSS = f"""
.st-key-m7_another_image button {{ background-color: transparent; border: 1px solid {ACCENT}; border-radius: 8px; color: inherit; }}
.st-key-m7_another_image button p {{ color: inherit; font-weight: 600; }}
.st-key-m7_another_image button:hover, .st-key-m7_another_image button:active {{
    background-color: color-mix(in srgb, {ACCENT} 10%, transparent); border-color: {ACCENT}; color: inherit; }}
.st-key-m7_another_image button:focus-visible {{ outline: 2px solid {ACCENT}; outline-offset: 2px; }}
"""
# Calibration method buttons: compact, red outline, normal text; the selected one (type "primary", shown with a check mark) is only tinted.
MODE_CSS = f"""
.st-key-m7_cal_mode_load button, .st-key-m7_cal_mode_run button {{
    width: 100%; min-height: 2.6rem; padding: 0.35rem 0.75rem; border-radius: 8px; border: 1px solid {ACCENT};
    background-color: transparent; color: inherit;
}}
.st-key-m7_cal_mode_load button p, .st-key-m7_cal_mode_run button p {{ font-size: 0.95rem; font-weight: 600; color: inherit; }}
.st-key-m7_cal_mode_load button:hover, .st-key-m7_cal_mode_run button:hover,
.st-key-m7_cal_mode_load button:active, .st-key-m7_cal_mode_run button:active {{
    background-color: color-mix(in srgb, {ACCENT} 8%, transparent); border-color: {ACCENT}; color: inherit;
}}
.st-key-m7_cal_mode_load button[kind="primary"], .st-key-m7_cal_mode_run button[kind="primary"] {{
    background-color: color-mix(in srgb, {ACCENT} 18%, transparent); border-color: {ACCENT}; color: inherit;
}}
.st-key-m7_cal_mode_load button:focus-visible, .st-key-m7_cal_mode_run button:focus-visible {{ outline: 2px solid {ACCENT}; outline-offset: 2px; }}
"""
DOWNLOAD_BLUE = "#2563EB"
DOWNLOAD_CSS = f"""
.st-key-m7_cal_download button {{ border-radius: 12px; padding: 0.6rem 1.4rem; font-weight: 700; }}
.st-key-m7_cal_download button:not(:disabled) {{
    background-color: {DOWNLOAD_BLUE}; border: 2px solid {DOWNLOAD_BLUE}; color: #FFFFFF;
}}
.st-key-m7_cal_download button:not(:disabled), .st-key-m7_cal_download button:not(:disabled) p,
.st-key-m7_cal_download button:not(:disabled) span {{ color: #FFFFFF; font-weight: 700; }}
.st-key-m7_cal_download button:not(:disabled):hover {{ background-color: #1D4ED8; border-color: #1D4ED8; color: #FFFFFF; }}
.st-key-m7_cal_download button:not(:disabled):active {{ background-color: #1E40AF; border-color: #1E40AF; }}
.st-key-m7_cal_download button:not(:disabled):focus-visible {{ outline: 3px solid #FFFFFF; outline-offset: 2px; box-shadow: 0 0 0 6px {DOWNLOAD_BLUE}; }}
/* disabled: Streamlit's own grey disabled look is kept (only the corners and weight above apply) */
"""
# Calibration reference only: subtler than the shared look above (thin border, light tint, modestly larger bold label).
CALIB_REF_CSS = f"""
.st-key-m7_calib_ref details {{
    border: 1px solid color-mix(in srgb, {ACCENT} 55%, transparent) !important;
    background: color-mix(in srgb, {ACCENT} 6%, transparent);
}}
.st-key-m7_calib_ref details > summary {{ padding-top: 0.8rem; padding-bottom: 0.8rem; }}
.st-key-m7_calib_ref details > summary strong {{ font-size: 1.15rem; }}
"""
# Visitor page: the 900px width, centred heading and bordered step boxes of the other visitor workflows. A step whose prerequisites
# are not met shows its title only, muted.
VISITOR_PAGE_CSS = """
.stMainBlockContainer, .block-container { max-width: 900px !important; }
.st-key-m7v_head { gap: 0.5rem; padding-bottom: 0.75rem; }
.st-key-m7v_head h1 {
    font-size: clamp(1.75rem, 7vw, 40px); font-weight: 800; line-height: 1.15; text-align: center; padding: 0; margin: 0;
    text-wrap: balance; overflow-wrap: anywhere;
}
.st-key-m7v_head :is([data-testid="stElementContainer"], [data-testid="stMarkdown"], [data-testid="stMarkdownContainer"]) { width: 100% !important; }
.st-key-m7v_head p { text-align: center; opacity: 0.8; margin: 0; }
.st-key-m7v_head [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
[class*="st-key-m7v_step_"] h2 { font-size: 1.5rem; font-weight: 700; line-height: 1.25; padding: 0.25rem 0; }
[class*="st-key-m7v_step_"] h3 { font-size: 1.15rem; font-weight: 700; line-height: 1.3; padding: 0.5rem 0 0; }
[class*="st-key-m7v_locked_"] h2 { opacity: 0.45; }
.st-key-m7_cal_loaded_file [data-testid="stHorizontalBlock"], [class*="st-key-m7_object_file_"] [data-testid="stHorizontalBlock"] {
    flex-wrap: nowrap; min-height: 4.5rem; align-items: center; padding: 0.35rem 0.75rem; border-radius: 0.5rem;
    background: color-mix(in srgb, currentColor 5%, transparent); border: 1px solid color-mix(in srgb, currentColor 30%, transparent);
}
.st-key-m7_cal_loaded_file p, [class*="st-key-m7_object_file_"] p { overflow-wrap: anywhere; }
:is(.st-key-m7_cal_loaded_file, [class*="st-key-m7_object_file_"]) [data-testid="stColumn"]:first-child { flex: 1 1 0; min-width: 0; }
:is(.st-key-m7_cal_loaded_file, [class*="st-key-m7_object_file_"]) [data-testid="stColumn"]:last-child { flex: 0 0 2.5rem; min-width: 2.5rem; }
.st-key-m7_zoom_box { max-width: 100%; }
@media (prefers-color-scheme: light) {
    :root:not([data-theme="dark"]) .st-key-m7v_head h1 { color: #31333F; }
    :root:not([data-theme="dark"]) [class*="st-key-m7v_locked_"] h2 { color: #6B7280; opacity: 1; }
    :root:not([data-theme="dark"]) .st-key-m7v_head p { color: #31333F; opacity: 1; }
    :root:not([data-theme="dark"]) [class*="st-key-m7v_step_"] :is([data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *,
        [data-testid="stImageCaption"], [data-testid="stImageCaption"] *,
        [data-testid="stTable"] th, [data-testid="stTable"] th *, [data-testid="stTable"] td, [data-testid="stTable"] td *,
        [data-testid="stFileUploaderDropzoneInstructions"], [data-testid="stFileUploaderDropzoneInstructions"] *) {
        color: #31333F !important; opacity: 1 !important;
    }
    :root:not([data-theme="dark"]) [class*="st-key-m7v_step_"] button:disabled,
    :root:not([data-theme="dark"]) [class*="st-key-m7v_step_"] button:disabled * { color: #6B7280 !important; }
}
"""
PART_ONE_CSS = ("<style>" + VISITOR_PAGE_CSS + MODE_CSS + EXPANDER_CSS + CALIB_REF_CSS + BUTTON_CSS + DOWNLOAD_CSS
                + "</style>")
STEP_TITLES = {1: "Stereo Camera Calibration", 2: "Stereo Image Acquisition", 3: "Corresponding Corner Selection",
               4: "3D Reconstruction and Z-Depth Estimation", 5: "Object Dimension Estimation", 6: "Measurement Validation"}
Q1_DESCRIPTION = "Estimate the depth, width and height of a rectangular object using calibrated stereo images."
# Static example only (not a required board): 9 x 7 squares, so 8 x 6 inner corners, with the side of one square dimensioned.
CHECKERBOARD_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='400' height='350' viewBox='0 0 400 350'>"
    "<rect width='400' height='350' rx='10' fill='#FFFFFF'/>"
    + "".join(f"<rect x='{20 + 40 * c}' y='{20 + 40 * r}' width='40' height='40' fill='#22262E'/>"
              for r in range(7) for c in range(9) if (r + c) % 2 == 0)
    + "<rect x='20' y='20' width='360' height='280' fill='none' stroke='#22262E' stroke-width='1.5'/>"
    + "".join(f"<circle cx='{60 + 40 * c}' cy='{60 + 40 * r}' r='5' fill='#C9363E' stroke='#FFFFFF' stroke-width='1.5'/>"
              for r in range(6) for c in range(8))
    + "<path d='M20 312H60M20 306V318M60 306V318' stroke='#C9363E' stroke-width='2' fill='none'/>"
    "<text x='72' y='317' font-family='sans-serif' font-size='14' fill='#22262E'>square size: side of one square (mm)</text>"
    "<circle cx='25' cy='334' r='5' fill='#C9363E'/>"
    "<text x='38' y='339' font-family='sans-serif' font-size='14' fill='#22262E'>inner corner</text></svg>")
ZOOM_BUTTON_CSS = f"""<style>
.st-key-m7_zoom_accept button {{ background-color: {ACCENT}; border: 1px solid {ACCENT}; color: #FFFFFF; }}
.st-key-m7_zoom_accept button p {{ color: #FFFFFF; font-weight: 600; }}
.st-key-m7_zoom_accept button:hover, .st-key-m7_zoom_accept button:active {{ background-color: #A62A31; border-color: #A62A31; color: #FFFFFF; }}
.st-key-m7_zoom_accept button:focus-visible {{ outline: 2px solid {ACCENT}; outline-offset: 2px; }}
</style>"""
CALIBRATION_SUMMARY_CSS = """<style>
.st-key-m7_calibration_summary [data-testid="stMetricValue"],
.st-key-m7_calibration_summary [data-testid="stMetricValue"] > div,
.st-key-m7_calibration_summary [data-testid="stMetricLabel"],
.st-key-m7_calibration_summary [data-testid="stMetricLabel"] * {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important; overflow-wrap: anywhere; }
.st-key-m7_calibration_summary [data-testid="stMetricValue"] { font-size: 1.6rem; line-height: 1.25; }
</style>"""
# My Experiment & Results (Question 1): the heading, section dividers and conclusion of the other results pages, at the visitor page's width.
Q1_RESULTS_CSS = """<style>
.stMainBlockContainer, .block-container { max-width: 900px !important; }
.st-key-m7q1res_head { gap: 0; padding-bottom: 28px; }
.st-key-m7q1res_head h1 {
    font-size: clamp(2.5rem, 8vw, 60px); font-weight: 800; line-height: 1.1; text-align: center; padding: 0; margin: 0;
    color: inherit; overflow-wrap: anywhere;
}
.st-key-m7q1res_head h2 {
    font-size: clamp(1.4rem, 4.6vw, 2.4rem); font-weight: 600; line-height: 1.2; text-align: center; padding: 0; margin: 0;
    color: inherit; opacity: 0.85; overflow-wrap: anywhere;
}
.st-key-m7q1res_title { padding-bottom: 28px; }
.st-key-m7q1res_body h2 { text-align: center; font-size: clamp(1.7rem, 5.2vw, 2.4rem); font-weight: 800; line-height: 1.2; padding: 1.5rem 0 0.25rem; overflow-wrap: anywhere; }
.st-key-m7q1res_body h5 { text-align: left; font-weight: 700; margin: 0; padding: 0.5rem 0 0.25rem; }
.st-key-m7q1res_body [data-testid="stMetric"] { text-align: left; }
.st-key-m7q1res_body [data-testid="stMetricValue"] { font-size: clamp(1.3rem, 5vw, 1.6rem); }
.st-key-m7q1res_body [data-testid="stMetricValue"], .st-key-m7q1res_body [data-testid="stMetricValue"] * {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important; overflow-wrap: anywhere; }
.st-key-m7q1res_body [data-testid="stMetricLabel"] p, .st-key-m7q1res_body [data-testid="stMetricLabel"] [data-testid="stMarkdownContainer"] {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }
.st-key-m7q1res_body [data-testid="stTable"] { overflow-x: auto; }
.st-key-m7q1res_body img { max-width: 100%; height: auto; }
.st-key-m7q1res_body .katex-display { overflow-x: auto; overflow-y: hidden; padding: 0.2rem 0; margin: 0.2rem 0; }
[class*="st-key-m7q1res_sec_"] { border-top: 1px solid color-mix(in srgb, currentColor 16%, transparent); margin-top: 1.5rem; padding-top: 0.5rem; }
.st-key-m7q1res_conclusion {
    background: color-mix(in srgb, currentColor 5%, transparent); border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
    border-radius: 16px; padding: 0.5rem 28px 28px; margin-top: 2rem;
}
@media (max-width: 640px) { .st-key-m7q1res_conclusion { padding: 0.25rem 14px 18px; } }
@media (prefers-color-scheme: light) {
    :root:not([data-theme="dark"]) :is(.st-key-m7q1res_head h1, .st-key-m7q1res_head h2) { color: #31333F; opacity: 1; }
    :root:not([data-theme="dark"]) .st-key-m7q1res_body :is([data-testid="stMarkdown"], [data-testid="stCaptionContainer"],
        [data-testid="stImageCaption"], [data-testid="stMetricLabel"], [data-testid="stTable"] th, [data-testid="stTable"] td,
        [data-testid="stExpander"] summary:not(:hover), .katex),
    :root:not([data-theme="dark"]) .st-key-m7q1res_body :is([data-testid="stMarkdown"] :is(p, li), [data-testid="stCaptionContainer"] *,
        [data-testid="stImageCaption"] *, [data-testid="stMetricLabel"] *, [data-testid="stTable"] th *, [data-testid="stTable"] td *,
        [data-testid="stExpander"] summary:not(:hover) p) {
        color: #31333F !important; opacity: 1 !important;
    }
}
</style>"""
LEFT_CAMERA, RIGHT_CAMERA = "iPhone Air", "iPhone 17 Pro Max"
MEASURED_BASELINE_MM = 225
SIDES = ("left", "right")
SIDE_LABEL = {"left": "Left", "right": "Right"}
PREVIEW_WIDTH = 700
ZOOM_HALF = 80          # zoom crop is 160 x 160 original pixels
ZOOM_DISPLAY_WIDTH = 440   # on-screen width of the zoom view (display only; coordinates stay in original pixels)
CORNER_LABELS = {"TL": "Top-left", "TR": "Top-right", "BR": "Bottom-right", "BL": "Bottom-left"}


# ---------------------------------------------------------------- cached data

@st.cache_resource
def get_model():
    """Model B is read from the stored npz once; the app never recalibrates."""
    return load_model_b()


@st.cache_resource(max_entries=4, ttl=3600)
def prepare_image(digest, _data, size):
    """Decode an upload once at the calibration's frame size for its side. Cached objects are shared: treat them as read-only."""
    full = sel.decode_upload(_data, size)
    return {"full": full, "size": tuple(size), "preview": sel.make_preview(full, PREVIEW_WIDTH), "large": sel.make_preview(full, 1000)}


@st.cache_data
def load_saved_results():
    """Final saved notebook pipeline outputs (written by run_measurement.py)."""
    return {
        "summary": json.loads((OUTPUT_DIR / "measurement_summary.json").read_text()),
        "corners": pd.read_csv(OUTPUT_DIR / "corner_coordinates_and_depths.csv"),
        "edges": pd.read_csv(OUTPUT_DIR / "edge_length_calculations.csv"),
    }


# ---------------------------------------------------------------- session state

MODULE7_RETURN_VIEWS = ("home", "run_own", "3_visitor")   # views the standalone room measurement app's Back / breadcrumb links return to (?view=...)


def requested_view():
    """The landing view named by a ?view= query parameter (one of MODULE7_RETURN_VIEWS), else "home".  The parameter is consumed so the URL stays clean."""
    view = st.query_params.get("view")
    if view is not None:
        del st.query_params["view"]
    return view if view in MODULE7_RETURN_VIEWS else "home"


def init_state():
    ss = st.session_state
    if "module7_part" not in ss:
        ss["module7_part"] = requested_view()
    ss.setdefault("m7_upload_gen", 0)
    ss.setdefault("m7_gen", 0)                  # bumped whenever a click is consumed, so each click event is used once
    ss.setdefault("m7_file_left", None)
    ss.setdefault("m7_file_right", None)
    ss.setdefault("m7_pair_id", None)
    ss.setdefault("m7_ack", None)               # pair id whose corner selection was started
    ss.setdefault("m7_validated", None)         # (actual width, actual height) last submitted with Validate Measurements
    ss.setdefault("m7_validation_error", None)
    ss.setdefault("m7_scroll_to_step2", False)
    ss.setdefault("m7_scroll_to_cal_pair", False)
    ss.setdefault("m7_points", {"left": [], "right": []})
    ss.setdefault("m7_pending", None)           # (side, coarse point) awaiting zoom refinement
    ss.setdefault("m7_refined", None)           # dragged position of the pending corner (original pixels), uncommitted
    ss.setdefault("m7_left_confirmed", False)   # the four left corners were reviewed and confirmed
    ss.setdefault("m7_right_confirmed", False)
    ss.setdefault("m7_stage", "left")           # current selection stage: "left" / "right" / "ready"
    ss.setdefault("m7_calculated", False)
    ss.setdefault("m7_visitor_model", None)     # active visitor calibration (never Model B)
    ss.setdefault("m7_cal", wiz.new_state())    # calibration wizard: settings, pair slots, per-photo results
    ss.setdefault("m7_cal_error", None)
    ss.setdefault("m7_cal_notice", None)
    ss.setdefault("m7_cal_load_error", None)
    ss.setdefault("m7_cal_loaded_name", None)
    ss.setdefault("m7_cal_run_requested", False)
    ss.setdefault("m7_cal_workflow", None)      # selected Section 3 workflow: None / "run" / "load" (UI only)
    ss.setdefault("m7_cal_source", "none")      # source of the active calibration: "none" / "computed" / "loaded"
    ss.setdefault("m7_cal_npz_gen", 0)
    ss.setdefault("m7_cal_form_gen", 0)         # suffix of the checkerboard / pair-count widget keys; bumped by Reset Experiment
    ss.setdefault("m7_measurement_enabled", False)
    ss.setdefault("m7_saved_inputs", {})        # widget values kept across navigation (see save_inputs)


def reset_selection():
    ss = st.session_state
    ss["m7_points"] = {"left": [], "right": []}
    ss["m7_pending"] = None                     # (side, coarse point) awaiting zoom refinement
    ss["m7_refined"] = None
    ss["m7_left_confirmed"] = ss["m7_right_confirmed"] = False
    ss["m7_calculated"] = False
    ss["m7_validated"] = ss["m7_validation_error"] = None
    ss["m7_stage"] = "left"


def invalidate_confirmation(side=None):
    """A changed corner invalidates its image's confirmation and any result. Changing the left image also sends the workflow back
    to the left stage, so both images must be confirmed again; the right corners themselves are kept."""
    ss = st.session_state
    if side in (None, "left"):
        ss["m7_left_confirmed"] = False
    ss["m7_right_confirmed"] = False
    ss["m7_calculated"] = False
    ss["m7_validated"] = ss["m7_validation_error"] = None


# Widget-owned values that Streamlit drops while their widget is not rendered. Navigation keeps a copy in m7_saved_inputs and puts it back
# (only if the key is missing) before the widget is created. The corner-click and zoom components (m7_coarse_*, m7_zoom_*) are deliberately
# not restored: replaying a stored click could be consumed twice, and the refined corner already lives in m7_pending / m7_refined.
SAVED_INPUT_KEYS = ("m7_exp_pair",)
SAVED_INPUT_PREFIXES = ("m7_gt_w_", "m7_gt_h_")


def _is_saved_input(key):
    key = str(key)
    if key in SAVED_INPUT_KEYS:
        return True
    return key.startswith(SAVED_INPUT_PREFIXES) and key.endswith(f"_{st.session_state['m7_upload_gen']}")


def save_inputs():
    ss = st.session_state
    saved = ss.setdefault("m7_saved_inputs", {})
    for key in list(ss.keys()):
        if _is_saved_input(key):
            saved[key] = ss[key]


def restore_inputs(*, experiment, measurement):
    """Called before the widgets of the view are created; never overwrites a value that is already present."""
    ss = st.session_state
    for key, value in ss.get("m7_saved_inputs", {}).items():
        wanted = experiment if key == "m7_exp_pair" else measurement
        if wanted and key not in ss and _is_saved_input(key):
            ss[key] = value


def forget_saved_inputs(prefixes=SAVED_INPUT_PREFIXES):
    saved = st.session_state.get("m7_saved_inputs", {})
    for key in [k for k in saved if str(k).startswith(prefixes)]:
        del saved[key]


def select_part(part):
    save_inputs()
    st.session_state["module7_part"] = part


def store_upload(side):
    uploaded = st.session_state.get(f"m7_up_{side}_{st.session_state['m7_upload_gen']}")
    st.session_state[f"m7_file_{side}"] = (uploaded.name, uploaded.getvalue()) if uploaded is not None else None
    new_trial()


def remove_object_photo(side):
    st.session_state[f"m7_file_{side}"] = None
    new_trial()


def new_trial():
    """A changed object photograph starts a new measurement: corners, results, reference sizes and validation are dropped. The
    other photograph and the calibration are kept."""
    ss = st.session_state
    ss["m7_upload_gen"] += 1                    # fresh uploader and actual-size widgets: the browser cannot restore old values
    forget_saved_inputs()
    reset_selection()
    ss["m7_pair_id"] = ss["m7_ack"] = None


def remove_uploads():
    st.session_state["m7_file_left"] = st.session_state["m7_file_right"] = None
    new_trial()


def measure_another_image():
    """Drop the current object photographs, corners and results; the active calibration is kept. The page returns to Step 2."""
    remove_uploads()
    st.session_state["m7_scroll_to_step2"] = True


def undo_point():
    ss = st.session_state
    if ss["m7_pending"] is not None:
        ss["m7_pending"] = ss["m7_refined"] = None
        ss["m7_gen"] += 1
        return
    side = "right" if ss["m7_left_confirmed"] and ss["m7_points"]["right"] else "left"
    if ss["m7_points"][side]:
        ss["m7_points"][side].pop()
        invalidate_confirmation(side)


def reset_side(side):
    st.session_state["m7_points"][side] = []
    st.session_state["m7_pending"] = st.session_state["m7_refined"] = None
    st.session_state["m7_gen"] += 1
    invalidate_confirmation(side)


def reset_both():
    reset_selection()


def confirm_side(side):
    """Confirm a complete, geometrically valid set of four corners. Confirming the left image moves on to the right stage."""
    ss = st.session_state
    if len(ss["m7_points"][side]) != 4 or ss["m7_pending"] is not None or sel.check_corners(ss["m7_points"][side])[0]:
        return
    if side == "left":
        ss["m7_left_confirmed"] = True
    elif ss["m7_left_confirmed"]:
        ss["m7_right_confirmed"] = True


def calculate_now():
    st.session_state["m7_calculated"] = True


def start_selection(pair_id):
    st.session_state["m7_ack"] = pair_id


def validate_measurements():
    """Record the reference sizes submitted with the button; the comparison is shown only for exactly these values."""
    ss = st.session_state
    values = tuple(ss.get(key) for key in actual_size_keys())
    ss["m7_validated"] = ss["m7_validation_error"] = None
    if all(value is None for value in values):
        ss["m7_validation_error"] = (values, "Enter the actual width, the actual height, or both.")
    elif any(value is not None and not (np.isfinite(value) and value > 0) for value in values):
        ss["m7_validation_error"] = (values, "Actual dimensions must be greater than 0 mm.")
    else:
        ss["m7_validated"] = values


# ---------------------------------------------------------------- visitor calibration state

def reset_measurement():
    """Drop everything derived from the previous visitor calibration (the saved notebook experiment is untouched)."""
    remove_uploads()


def set_visitor_model(model, loaded_name=None):
    st.session_state["m7_visitor_model"] = model
    st.session_state["m7_cal_loaded_name"] = loaded_name
    st.session_state["m7_cal_source"] = "none" if model is None else ("loaded" if loaded_name is not None else "computed")
    st.session_state["m7_cal_error"] = st.session_state["m7_cal_load_error"] = None
    reset_measurement()


def clear_calibration():
    set_visitor_model(None)
    st.session_state["m7_cal_notice"] = None


def select_workflow(workflow):
    """Only records which Section 3 workflow is shown; never runs a calibration or touches the active model."""
    st.session_state["m7_cal_workflow"] = workflow


def request_run():
    """Callback of the Run Stereo Calibration button: selects the Run workflow and asks for ONE calibration attempt.

    Callbacks fire once per click, so reruns, navigation and uploads never re-trigger it; the flag is consumed in run_workflow.
    """
    st.session_state["m7_cal_workflow"] = "run"
    st.session_state["m7_cal_run_requested"] = True


def clear_all_photos():
    wiz.remove_all_photos(st.session_state["m7_cal"])
    drop_stale_calibration()


def form_key(name):
    """Key of a checkerboard / pair-count widget in the current generation (see reset_all)."""
    return f"m7_cal_{name}_{st.session_state['m7_cal_form_gen']}"


RESET_WIDGET_KEYS = ("m7_cal_goto", "m7_cal_download")
OLD_FORM_PREFIXES = ("m7_cal_cols_", "m7_cal_rows_", "m7_cal_square_", "m7_cal_npairs_")
RESET_WIDGET_PREFIXES = ("m7_cal_up_", "m7_cal_npz_", "m7_up_", "m7_coarse_", "m7_zoom_", "m7_gt_", "m7_cal_manual_")


def reset_all():
    """The global 'Reset Experiment' control: the visitor's calibration and measurement workflow back to first-visit defaults.

    Runs as a button callback (before the next script run), so widget keys may be deleted safely. Touches session state only: Model B,
    the notebook selections and results, and the experiment view are never read or written here.
    """
    ss = st.session_state
    wiz.reset_all(ss["m7_cal"])
    set_visitor_model(None)                     # clears the model, load errors and, via reset_measurement, uploads and selections
    reset_selection()
    ss["m7_cal_error"] = ss["m7_cal_notice"] = ss["m7_cal_load_error"] = ss["m7_cal_loaded_name"] = None
    ss["m7_cal_workflow"] = None
    ss["m7_cal_run_requested"] = False
    ss["m7_cal_source"] = "none"
    ss["m7_cal_npz_gen"] += 1
    # Deleting a number_input's key is not enough: the browser still holds the old value and sends it back on the next rerun. New keys
    # make the four inputs brand-new widgets that start from the reset wizard state.
    ss["m7_cal_form_gen"] += 1
    ss["m7_gen"] += 1
    ss["m7_measurement_enabled"] = False
    ss["m7_saved_inputs"] = {k: v for k, v in ss.get("m7_saved_inputs", {}).items() if k == "m7_exp_pair"}   # not visitor state
    ss["m7_scroll_to_step2"] = False
    for key in list(ss.keys()):
        if key in RESET_WIDGET_KEYS or str(key).startswith(OLD_FORM_PREFIXES) or (str(key).startswith(RESET_WIDGET_PREFIXES) and not str(key).endswith("_gen")):
            del ss[key]


def calibration_inputs_valid():
    """False only while the checkerboard widgets are on the page and hold unusable values."""
    ss = st.session_state
    keys = [form_key(name) for name in ("cols", "rows", "square")]
    if not all(key in ss for key in keys):
        return True
    return wiz.validate_settings(*(ss[key] for key in keys))[0] is not None


def drop_stale_calibration():
    """Clear a newly computed calibration (and the measurement built on it) as soon as the inputs it came from change.
    A calibration loaded from a file does not depend on these inputs."""
    ss = st.session_state
    model = ss["m7_visitor_model"]
    if model is None or model.get("source") != wiz.SOURCE_NEW:
        return
    if calibration_inputs_valid() and wiz.is_current(ss["m7_cal"], model):
        return
    set_visitor_model(None)
    ss["m7_cal_notice"] = "The photos, exclusions or checkerboard settings changed, so the previous calibration was cleared."


def on_calibration_inputs():
    """Checkerboard or pair-count change: applied in the callback, before anything on the page can use the old calibration."""
    ss = st.session_state
    state = ss["m7_cal"]
    keys = [form_key(name) for name in ("cols", "rows", "square")]
    if all(key in ss for key in keys):
        settings = wiz.validate_settings(*(ss[key] for key in keys))[0]
        if settings is not None and wiz.apply_settings(state, settings) and state["photos"]:
            ss["m7_cal_settings_changed"] = True
    if form_key("npairs") in ss:
        wiz.set_pair_count(state, int(ss[form_key("npairs")]))
    ss["m7_cal_error"] = None
    drop_stale_calibration()


def on_photo_upload(index, side):
    ss = st.session_state
    uploaded = ss.get(f"m7_cal_up_{wiz.slot_key(index, side)}_{ss['m7_cal']['slot_gen'].get(wiz.slot_key(index, side), 0)}")
    if uploaded is not None:
        wiz.store_photo(ss["m7_cal"], index, side, uploaded.name, uploaded.getvalue())
        ss["m7_cal_error"] = None
        drop_stale_calibration()


def on_photo_remove(index, side):
    wiz.remove_photo(st.session_state["m7_cal"], index, side)
    st.session_state["m7_cal_error"] = None
    drop_stale_calibration()


def on_exclude(index):
    wiz.toggle_exclude(st.session_state["m7_cal"], index)
    st.session_state["m7_cal_error"] = None
    drop_stale_calibration()


def on_manual_camera(side, field):
    ss = st.session_state
    wiz.set_manual_camera(ss["m7_cal"], side, field, ss[form_key(f"manual_{side}_{field}")])


def change_pair(move):
    """Apply a pair change and request the one-shot scroll only if the selected pair really changed."""
    ss = st.session_state
    before = ss["m7_cal"]["current"]
    move(ss["m7_cal"])
    if ss["m7_cal"]["current"] != before:
        ss["m7_scroll_to_cal_pair"] = True


def on_step(delta):
    change_pair(lambda state: wiz.step(state, delta))


def on_goto():
    change_pair(lambda state: wiz.go_to(state, st.session_state["m7_cal_goto"]))


INCOMPATIBLE_FILE = ("This calibration file is incompatible with the supported format. Upload a compatible stereo calibration (.npz) "
                     "file or calibrate your camera setup.")
# loader messages about the file's layout (internal field names); every other message says what is wrong in usable terms and is kept
FORMAT_ERRORS = ("Unknown field(s)", "Calibration file is missing required field(s)", "This is not an NPZ", "This is not a stereo",
                 "The archive contains an unexpected entry", "The archive has an unexpected number", "The calibration arrays could not")


def load_error_text(error):
    text = str(error)
    layout = any(mark in text for mark in (" has the wrong data type", " has shape ", " must be a one-dimensional"))
    return INCOMPATIBLE_FILE if layout or text.startswith(FORMAT_ERRORS) else text


def on_calibration_file():
    ss = st.session_state
    uploaded = ss.get(f"m7_cal_npz_{ss['m7_cal_npz_gen']}")
    if uploaded is None:
        return
    ss["m7_cal_npz_gen"] += 1                   # empties the uploader so the same file can be chosen again
    try:
        model = load_calibration(uploaded.getvalue())
    except CalibrationFileError as error:
        ss["m7_cal_load_error"] = f"'{uploaded.name}' was not loaded. {load_error_text(error)}"
        return
    set_visitor_model(model, uploaded.name)
    ss["m7_cal_notice"] = None


# One-shot: runs on the render right after Previous / Next / the pair selector changed the pair.
# It brings the pair heading (the start of the left/right upload area) into view without going to the top of the module.
SCROLL_TO_CAL_PAIR_JS = """
<script>
setTimeout(function () {
  var anchor = document.getElementById("m7-cal-pair-anchor");
  if (!anchor) { return; }
  anchor.style.scrollMarginTop = "72px";
  anchor.scrollIntoView({behavior: "smooth", block: "start"});
}, 150);
</script>
"""


# ---------------------------------------------------------------- calibration reference

# One-shot after Measure Another Stereo Pair (the number makes each script a new element, so it runs every time).
SCROLL_TO_STEP2_JS = """
<script>
setTimeout(function () {  // trial __N__
  var step = document.querySelector(".st-key-m7v_step_2");
  if (!step) { return; }
  step.style.scrollMarginTop = "72px";
  step.scrollIntoView({behavior: "smooth", block: "start"});
}, 150);
</script>
"""


def matrix_table(matrix, digits):
    return st.table([[f"{value:.{digits}f}" for value in row] for row in matrix])


# ---------------------------------------------------------------- visitor calibration wizard

def calibration_settings():
    """Checkerboard inputs. Returns the validated settings (or None) and applies them to the wizard."""
    ss = st.session_state
    wiz_state = ss["m7_cal"]
    st.subheader("Checkerboard Settings", anchor=False)
    st.write("Enter valid checkerboard settings before uploading photographs.")
    c1, c2, c3 = st.columns(3)
    # 0 means "not configured". The widgets start from the last accepted settings (0 on first use), so they survive a trip away from
    # this page, and photos are only cleared when new valid settings really differ (apply_settings), never by an unrelated rerun.
    saved = wiz_state["settings"]
    cols = c1.number_input("Inner corners (columns)", min_value=0, max_value=wiz.CORNER_LIMITS[1], value=saved["cols"], step=1,
                           key=form_key("cols"), on_change=on_calibration_inputs)
    rows = c2.number_input("Inner corners (rows)", min_value=0, max_value=wiz.CORNER_LIMITS[1], value=saved["rows"], step=1,
                           key=form_key("rows"), on_change=on_calibration_inputs)
    square = c3.number_input("Square size (mm)", min_value=0.0, max_value=wiz.SQUARE_LIMITS_MM[1], value=float(saved["square_mm"]),
                             step=0.5, format="%.2f", key=form_key("square"), on_change=on_calibration_inputs)
    with st.columns([1, 3, 1])[1]:
        st.image(CHECKERBOARD_SVG, caption="Example: 8 × 6 inner corners. Count the intersections, not the squares.", width="stretch")
    st.caption("The physical square size sets the metric scale of the reconstructed measurements, so measure it on your printout.")
    settings, errors = wiz.validate_settings(cols, rows, square)
    if errors:
        # values not entered yet are only listed; values that were entered and are invalid are errors
        entered = (cols, rows, square)
        _, invalid = wiz.validate_settings(*(value or fallback for value, fallback in zip(entered, (8, 6, 20.0))))
        for error in invalid:
            st.error(error)
        if any(entered) and not all(entered):
            st.caption(errors[0])
        return None
    changed = wiz.apply_settings(wiz_state, settings)
    if ss.pop("m7_cal_settings_changed", False) or changed:
        st.warning("The checkerboard settings changed, so the photos analysed earlier were cleared from the pair slots. "
                   "Upload them again.")
    return settings


def capture_instructions():
    st.subheader("Camera Setup and Capture Instructions", anchor=False)
    st.write("Use two cameras mounted in a fixed stereo setup. Capture matching checkerboard photographs at different positions, "
             "angles and distances.")
    with st.expander("View Capture Instructions"):
        st.markdown(
            "- Keep the relative positions of the two cameras fixed.\n"
            "- For each pair, photograph the **same board position** with both cameras.\n"
            "- Keep the **entire checkerboard visible** in both photos, sharp and adequately lit.\n"
            "- Vary the board position, distance and tilt between pairs.\n"
            "- Keep the same lenses, zoom, image resolution and orientation throughout.\n"
            "- Do not change the stereo rig after calibration; the result only describes this setup.")


def detected_camera_text(info, size=None):
    """One line from the photo metadata and image size; "" when there is nothing to report."""
    parts = []
    name = " ".join(str(info[k]) for k in ("make", "model") if info.get(k))
    if name:
        parts.append(name)
    if info.get("lens_model"):
        parts.append(str(info["lens_model"]))
    if info.get("focal_length_mm"):
        parts.append(f"{info['focal_length_mm']:g} mm focal length")
    if info.get("focal_length_35mm"):
        parts.append(f"{info['focal_length_35mm']:g} mm (35 mm equivalent)")
    if size:
        parts.append(f"{size[0]} × {size[1]} px")
    return " · ".join(parts)


def manual_camera_text(info):
    parts = []
    if info.get("manual_camera"):
        parts.append(str(info["manual_camera"]))
    if info.get("manual_focal_length_mm"):
        parts.append(f"{info['manual_focal_length_mm']:g} mm focal length")
    return " · ".join(parts)


def camera_information():
    """What the uploaded photos say about each camera, with optional manual entry for what they do not say."""
    wiz_state = st.session_state["m7_cal"]
    seen = {side: wiz.detected_camera(wiz_state, side) for side in SIDES}
    if not any(n for _, _, n in seen.values()):
        st.caption("Camera details are automatically extracted from uploaded photographs when available.")
        return
    st.markdown("**Camera information** (optional)")
    for column, side in zip(st.columns(2), SIDES):
        info, size, count = seen[side]
        manual = wiz_state["manual_camera"].get(side, {})
        with column:
            st.markdown(f"{SIDE_LABEL[side]} camera")
            if not count:
                st.caption("No photographs uploaded yet.")
                continue
            st.caption("Detected automatically: " + (detected_camera_text(info, size) or "no camera details in the photo metadata"))
            if not (info.get("make") or info.get("model")):
                key = form_key(f"manual_{side}_camera")
                st.text_input(f"{SIDE_LABEL[side]} camera make and model", value=manual.get("camera", ""), max_chars=100, key=key,
                              on_change=on_manual_camera, args=(side, "camera"), placeholder="Optional")
            if not info.get("focal_length_mm"):
                key = form_key(f"manual_{side}_focal")
                text = st.text_input(f"{SIDE_LABEL[side]} focal length (mm)", value=manual.get("focal", ""), max_chars=12, key=key,
                                     on_change=on_manual_camera, args=(side, "focal"), placeholder="Optional")
                if text.strip() and wiz.parse_focal(text) is None:
                    st.error("Enter the focal length as a positive number of millimetres, or leave it blank.")
    st.caption("Values you type are saved with the calibration as manually entered. They do not change the calculation.")


def photo_slot(index, side, enabled):
    ss = st.session_state
    wiz_state = ss["m7_cal"]
    key = wiz.slot_key(index, side)
    rec = wiz_state["photos"].get(key)
    st.markdown(f"**{SIDE_LABEL[side]} camera image**")
    if rec is not None:
        if rec.get("thumbnail"):
            st.image(rec["thumbnail"], width="stretch")
        st.caption(f"{rec['name']} · {rec['bytes'] / 1e6:.1f} MB" + (f" · {rec['size'][0]} × {rec['size'][1]} px" if rec.get("size") else ""))
        if rec["status"] == "ok":
            st.caption("Checkerboard detected.")
        else:
            st.error(f"Pair {index + 1}, {side} camera: {rec['message']}")
    if rec is None:
        # per-widget limit: the dropzone then states the size the app really accepts; other uploaders keep Streamlit's default
        st.file_uploader(f"Upload {side} camera image (pair {index + 1})", type=["jpg", "jpeg", "png"],
                         key=f"m7_cal_up_{key}_{wiz_state['slot_gen'].get(key, 0)}", on_change=on_photo_upload, args=(index, side),
                         disabled=not enabled, label_visibility="collapsed", max_upload_size=wiz.uc.MAX_FILE_BYTES // 1024 // 1024)
    else:
        st.button(f"Remove {side} photo", key=f"m7_cal_rm_{key}", on_click=on_photo_remove, args=(index, side))


def pair_navigator(evaluation, enabled):
    ss = st.session_state
    wiz_state = ss["m7_cal"]
    n, current = wiz_state["n_pairs"], wiz_state["current"]
    row = evaluation["pairs"][current]
    st.html('<div id="m7-cal-pair-anchor"></div>')
    st.markdown(f"#### Pair {current + 1} of {n} · {row['status']}")
    for side_col, side in zip(st.columns(2), SIDES):
        with side_col:
            photo_slot(current, side, enabled)
    shown_in_slots = {f"Pair {current + 1}, {side} camera: {row[side]['message']}" for side in SIDES
                      if row[side] is not None and row[side]["status"] != "ok"}
    for message in row["messages"]:
        if message in shown_in_slots:
            continue
        (st.caption if row["status"] == wiz.VALID else st.info if row["status"] == wiz.INCOMPLETE else st.warning)(message)
    excluded = current in wiz_state["excluded"]
    nav = st.columns([1, 2, 1])
    nav[0].button("Previous", key="m7_cal_prev", on_click=on_step, args=(-1,), disabled=current == 0, width="stretch")
    ss["m7_cal_goto"] = current
    # filter_mode=None turns the dropdown into a plain, non-editable select (no text cursor); arrow keys and Enter still work
    nav[1].selectbox("Go to pair", list(range(n)), key="m7_cal_goto", on_change=on_goto, label_visibility="collapsed", filter_mode=None,
                     format_func=lambda i: f"Pair {i + 1} – {evaluation['pairs'][i]['status']}")
    nav[2].button("Next", key="m7_cal_next", on_click=on_step, args=(1,), disabled=current == n - 1, width="stretch")
    if excluded or row["left"] is not None or row["right"] is not None:
        st.button("Include this pair again" if excluded else "Exclude this pair from calibration", key="m7_cal_exclude",
                  on_click=on_exclude, args=(current,))
    if ss.pop("m7_scroll_to_cal_pair", False):       # last element, so the pair section has rendered before the script runs
        st.html(SCROLL_TO_CAL_PAIR_JS, unsafe_allow_javascript=True)


def pair_overview(evaluation):
    def side_text(rec):
        return "-" if rec is None else ("OK" if rec["status"] == "ok" else rec["status"].replace("_", " "))
    st.dataframe(pd.DataFrame([{"Pair": r["number"], "Status": r["status"], "Left photo": side_text(r["left"]),
                                "Right photo": side_text(r["right"])} for r in evaluation["pairs"]]).set_index("Pair"),
                 width="stretch")


# ---------------------------------------------------------------- calibration results (both methods)

def calibration_results(model):
    """The one results presentation for a computed and a loaded calibration: summary, quality, feedback, optional details."""
    computed = model.get("source") == wiz.SOURCE_NEW
    st.success("Stereo calibration completed successfully." if computed else "Stereo calibration loaded successfully.")
    for text in model.get("load_warnings", []):
        st.warning(text)

    st.html(CALIBRATION_SUMMARY_CSS)
    with st.container(key="m7_calibration_summary"):
        st.subheader("Calibration Summary", anchor=False)
        left, right = model["image_size_left"], model["image_size_right"]
        row = st.columns(2)       # two wide columns; Streamlit stacks them on narrow screens
        row[0].metric("Valid pairs used", model.get("pairs_valid", len(model["pairs"])))
        row[1].metric("Estimated stereo baseline", f"{model['baseline_mm']:.1f} mm")
        row = st.columns(2)
        row[0].metric("Left image resolution", f"{left[0]} × {left[1]} px")
        row[1].metric("Right image resolution", f"{right[0]} × {right[1]} px")
        for side in SIDES:
            info = (model.get("camera") or {}).get(side) or {}
            lines = [f"{label}: {text}" for label, text in (("from photo metadata", detected_camera_text(info)),
                                                            ("entered manually", manual_camera_text(info))) if text]
            if lines:
                st.caption(f"{SIDE_LABEL[side]} camera, " + "; ".join(lines))

        st.subheader("Calibration Quality", anchor=False)
        cards = st.columns(3)
        for card, (label, key) in zip(cards, (("Left camera RMS", "rms_left"), ("Right camera RMS", "rms_right"),
                                              ("Stereo RMS", "stereo_rms"))):
            card.metric(label, f"{model[key]:.3f} px", border=True)
        st.caption("RMS describes calibration reprojection error, not physical measurement error.")

    st.subheader("Calibration Feedback", anchor=False)
    items = wiz.feedback(model)
    if items:
        st.warning("\n".join(f"- {item}" for item in items))
        st.caption("These points are advisory. You can continue to Step 2, or improve the photographs and calibrate again.")
    elif model.get("warnings") is None:
        st.info("The statistics stored in this file are within the quality guides. The checkerboard views were not re-examined, so "
                "other limitations cannot be ruled out.")
    else:
        st.info("No quality warnings were raised. This does not guarantee measurement accuracy.")

    with st.expander("View Calibration Details"):
        calibration_details(model)


def calibration_details(model):
    for side, key in (("Left", "K1"), ("Right", "K2")):
        st.write(f"**{side} intrinsic matrix K (pixels)**")
        matrix_table(model[key], 4)
    st.write("**Distortion coefficients**")
    st.table({"Coefficient": ["k1", "k2", "p1", "p2", "k3"], "Left": [f"{v:.6f}" for v in model["D1"].ravel()],
              "Right": [f"{v:.6f}" for v in model["D2"].ravel()]})
    names = {"radial2": "radial (k1, k2)", "radial3": "radial (k1, k2, k3)", "full": "radial and tangential"}
    if model.get("distortion_left"):
        st.write(f"**Distortion model:** left {names[model['distortion_left']]}, right {names[model['distortion_right']]}")
    st.write("**Rotation matrix R (right camera relative to left)**")
    matrix_table(model["R"], 6)
    st.write("**Translation vector T (mm)**")
    st.table({"Component": ["Tx", "Ty", "Tz"], "Value (mm)": [f"{v:.4f}" for v in model["T"].ravel()]})
    if model.get("pattern") is not None:
        st.write(f"**Checkerboard:** {model['pattern'][0]} × {model['pattern'][1]} inner corners, {model['square_mm']:g} mm squares")
    metrics = model.get("metrics") or {}
    residuals = [(label, metrics.get(key)) for label, key in (("Epipolar distance", "epipolar_px"),
                                                               ("Vertical misalignment after rectification", "rectification_vertical_px"))]
    residuals = [(label, stats) for label, stats in residuals if stats is not None]
    if residuals:
        st.write("**Residuals (pixels)**")
        st.table(pd.DataFrame([[label] + [f"{stats[k]:.2f}" for k in ("mean", "median", "max")] for label, stats in residuals],
                              columns=["Residual", "Mean", "Median", "Max"]).set_index("Residual"))


def calibration_download(model):
    """Download of a newly computed calibration (shown only after a successful run)."""
    try:
        data = export_calibration(model, model.get("pairs_uploaded"), model.get("camera"), model.get("created_utc"))
    except (ValueError, KeyError, TypeError) as error:
        data = None
        st.error(f"This calibration cannot be exported, so downloading is disabled: {error}")
    st.download_button("Download Calibration (.npz)", data if data is not None else b"", file_name="stereo_calibration.npz",
                       mime="application/octet-stream", key="m7_cal_download", icon=":material/download:", disabled=data is None)
    if data is not None:
        st.caption("Load this file next time to skip calibration. It contains calibration data, not your photographs, and applies "
                   "only while the cameras, lenses, settings and stereo setup stay unchanged.")


# ---------------------------------------------------------------- the two calibration methods

def active_calibration_message(workflow):
    """One status line when the active calibration came from the other method than the one being shown."""
    source = st.session_state["m7_cal_source"]
    if source == "computed" and workflow != "run":
        st.caption(":material/check_circle: Active calibration: computed from your photographs. Step 2 uses it until you load a file.")
    elif source == "loaded" and workflow != "load":
        st.caption(f":material/check_circle: Active calibration: loaded file '{st.session_state['m7_cal_loaded_name']}'. Step 2 uses "
                   "it until a new calibration completes.")


def load_workflow():
    ss = st.session_state
    model = ss["m7_visitor_model"]
    loaded = model is not None and ss["m7_cal_source"] == "loaded"
    st.markdown("**Upload Stereo Calibration File**")
    if loaded:                                  # the file replaces the uploader; the × button is the one way to clear it
        with st.container(key="m7_cal_loaded_file"):
            name, remove = st.columns([12, 1], vertical_alignment="center")
            name.markdown(f":material/description: **{ss['m7_cal_loaded_name']}**")
            remove.button(":material/close:", key="m7_cal_remove_file", on_click=clear_calibration, type="tertiary",
                          help="Remove this file and clear its calibration")
    else:
        st.file_uploader("Upload Stereo Calibration File", type=["npz"], key=f"m7_cal_npz_{ss['m7_cal_npz_gen']}",
                         on_change=on_calibration_file, label_visibility="collapsed", max_upload_size=1)
        st.caption("Supported format: NPZ. Maximum file size: 1 MB per file.")
        st.write("Use a calibration file created for your stereo camera setup. Loading a new file replaces the active calibration.")
    if ss["m7_cal_load_error"]:
        st.error(ss["m7_cal_load_error"])
    active_calibration_message("load")
    if loaded:
        st.caption("Use this calibration with the same camera setup and capture settings.")
        calibration_results(model)


def run_workflow(evaluation, enabled):
    """Run button (disabled while essential requirements are missing), then the results of a computed calibration."""
    ss = st.session_state
    wiz_state = ss["m7_cal"]
    problems = wiz.validate_run(enabled, evaluation)
    st.button("Run Stereo Calibration", key="m7_cal_run", type="primary", on_click=request_run, disabled=bool(problems))
    if problems:
        st.info("To run the calibration:\n\n" + "\n".join(f"- {problem}" for problem in problems))
    if ss.pop("m7_cal_run_requested", False) and not problems:
        try:
            with st.spinner("Calibrating the stereo cameras (this can take a minute)..."):
                result = wiz.run_calibration(wiz_state)
        except wiz.WizardError as error:
            ss["m7_cal_error"] = str(error)       # a failed attempt leaves any active model untouched
        else:
            set_visitor_model(result)             # clears errors and dependent measurements
            ss["m7_cal_notice"] = None
    if ss["m7_cal_error"]:
        st.error(ss["m7_cal_error"])
    active_calibration_message("run")
    model = ss["m7_visitor_model"]
    if model is not None and ss["m7_cal_source"] == "computed":
        wiz.apply_manual_camera(wiz_state, model)
        calibration_results(model)
        calibration_download(model)
        st.button("Clear Calibration", key="m7_cal_clear", on_click=clear_calibration)


def workflow_selector():
    """The two calibration method buttons; they only select a method and never run anything."""
    workflow = st.session_state["m7_cal_workflow"]
    columns = st.columns(2)
    for column, (name, key, label) in zip(columns, (("load", "m7_cal_mode_load", "Load Saved Calibration"),
                                                    ("run", "m7_cal_mode_run", "Calibrate New Camera Setup"))):
        with column:
            selected = workflow == name
            st.button(label, key=key, type="primary" if selected else "secondary", icon=":material/check:" if selected else None,
                      on_click=select_workflow, args=(name,), width="stretch")
    return workflow


def new_calibration_steps():
    """New camera setup: capture instructions, checkerboard settings, image pairs, run."""
    ss = st.session_state
    wiz_state = ss["m7_cal"]
    capture_instructions()
    camera_information()
    enabled = calibration_settings() is not None

    st.subheader("Calibration Image Pairs", anchor=False)
    if enabled or wiz_state["photos"]:
        st.write(f"Upload each left and right camera photograph of the same board position. JPG, JPEG or PNG, up to "
                 f"{wiz.uc.MAX_FILE_BYTES // 1024 // 1024} MB per file.")
        choice = st.number_input("Number of stereo pairs", min_value=wiz.MIN_PAIRS, max_value=wiz.MAX_PAIRS, value=wiz_state["n_pairs"],
                                 step=1, key=form_key("npairs"), on_change=on_calibration_inputs,
                                 help=f"{wiz.MIN_PAIRS} to {wiz.MAX_PAIRS} pairs. Lowering the count hides the last "
                                 "slots but keeps their photos; raising it brings them back.")
        wiz.set_pair_count(wiz_state, int(choice))
    else:
        st.caption("The photograph uploads appear once the checkerboard settings are valid.")
    evaluation = wiz.evaluate(wiz_state)
    if enabled or wiz_state["photos"]:
        st.progress(evaluation["n_valid"] / wiz_state["n_pairs"])
        st.write(f"**{evaluation['n_uploaded']} of {wiz_state['n_pairs']} pairs uploaded** · **{evaluation['n_valid']} valid stereo pairs**")
        st.caption(f"At least {wiz.uc.MIN_VALID_PAIRS} valid pairs are required; {wiz.uc.RECOMMENDED_PAIRS[0]}-"
                   f"{wiz.uc.RECOMMENDED_PAIRS[1]} are recommended. Pairs are matched by their slot number, never by file name.")
        pair_navigator(evaluation, enabled)
    if wiz_state["photos"]:
        review, remove = st.columns(2)
        with review.popover("Review All Calibration Pairs", width="stretch"):
            pair_overview(evaluation)
        remove.button("Remove All Calibration Photos", key="m7_cal_clear_photos", on_click=clear_all_photos, width="stretch")
    run_workflow(evaluation, enabled)


def calibrate_workflow():
    """The content of Step 1."""
    ss = st.session_state
    drop_stale_calibration()                      # safety net: the input callbacks have normally done this already
    st.write("Choose a calibration method to begin.")
    workflow = workflow_selector()
    if ss["m7_cal_notice"]:
        st.info(ss["m7_cal_notice"])
    if workflow == "run":
        new_calibration_steps()
    elif workflow == "load":
        load_workflow()
    else:
        active_calibration_message("none")


# ---------------------------------------------------------------- upload handling

def object_photo_slot(side):
    """The uploader, replaced by the filename and its removal control once a photograph is stored."""
    stored = st.session_state[f"m7_file_{side}"]
    st.markdown(f"**{SIDE_LABEL[side]} Camera Image**")
    if stored is None:
        # per-widget limit: the dropzone then states the size the app really accepts
        st.file_uploader(f"{SIDE_LABEL[side]} Camera Image", type=["jpg", "jpeg", "png"],
                         key=f"m7_up_{side}_{st.session_state['m7_upload_gen']}", on_change=store_upload, args=(side,),
                         label_visibility="collapsed", max_upload_size=wiz.uc.MAX_FILE_BYTES // 1024 // 1024)
        return
    with st.container(key=f"m7_object_file_{side}"):
        name, remove = st.columns([8, 1], vertical_alignment="center")
        name.markdown(f":material/image: {stored[0]}")
        remove.button(":material/close:", key=f"m7_remove_object_{side}", on_click=remove_object_photo, args=(side,), type="tertiary",
                      help=f"Remove the {side} image")


def upload_section(model):
    """Uploaders and validation against the active calibration. Returns side -> {name, data, digest, warnings, size} when both
    uploads are usable, else None."""
    ss = st.session_state
    if ss["m7_cal_workflow"] == "run" and ss["m7_cal_source"] == "loaded":
        st.caption("Using the loaded calibration.")
    elif ss["m7_cal_workflow"] == "load" and ss["m7_cal_source"] == "computed":
        st.caption("Using the calibration computed from your photographs.")
    st.write("Upload left and right photographs of the same stationary rectangular object using your calibrated camera setup. Keep "
             "the object, camera positions and capture settings unchanged.")
    left, right = model["image_size_left"], model["image_size_right"]
    st.markdown(f"**Required image size:** left {left[0]} × {left[1]} px · right {right[0]} × {right[1]} px")
    st.caption(f"JPG, JPEG or PNG, up to {wiz.uc.MAX_FILE_BYTES // 1024 // 1024} MB per image. Sizes are checked after applying the "
               "photo's EXIF orientation; images are not resized or rotated to fit.")
    for column, side in zip(st.columns(2), SIDES):
        with column:
            object_photo_slot(side)

    files = {side: ss[f"m7_file_{side}"] for side in SIDES}
    uploads, blocked = {}, False
    for side in SIDES:
        if files[side] is None:
            continue
        name, data = files[side]
        try:
            report = sel.check_upload_for_calibration(data, side, model)
        except sel.UploadError as error:
            st.error(f"{SIDE_LABEL[side]} image was rejected: {error}")
            blocked = True
            continue
        # missing metadata is normal and not actionable; only real differences are shown
        warnings = [w["message"] for w in report["warnings"] if w["code"] not in ("no_exif", "metadata_incomplete")]
        for warning in warnings:
            st.warning(warning)
        uploads[side] = {"name": name, "data": data, "digest": hashlib.sha256(data).hexdigest(), "warnings": warnings,
                         "size": tuple(report["size"])}
    if blocked or len(uploads) < 2:
        return None
    if uploads["left"]["digest"] == uploads["right"]["digest"]:
        st.error("The left and right uploads are the same file. Upload two different photographs.")
        return None
    return uploads


def corner_instructions():
    """How to select the corners: shown in full before selection starts, and on request afterwards."""
    st.write("Select the same four physical corners of the same rectangular face in both images, starting with the left image.")
    st.markdown(" → ".join(f"{i}. **{CORNER_LABELS[c]} ({c})**" for i, c in enumerate(CORNER_NAMES, 1)))
    with st.container(horizontal_alignment="center"):
        st.image(sel.guide_image(), caption="Corner order", width=260)
    st.write("Click near each corner, adjust the marker in the zoomed view, and accept the selection.")


# ---------------------------------------------------------------- corner selection

def to_preview_points(points, preview, full_size):
    """Original-frame points -> positions in the preview, using the preview's actual size."""
    shown = (preview.shape[1], preview.shape[0])
    return [sel.source_to_shown(p, (0, 0), full_size, shown) for p in points]


COMPACT_WIDTH = 360     # CSS pixels per image during corner selection; same for the active and the inactive image
COMPACT_CSS = """<style>
/* Never give the click component's iframe `height: auto`: an iframe has no intrinsic height, so that collapses it to the 150 px
   default and clips the photograph. Its height is set by the component from the image it renders. */
.st-key-m7_compact_pair iframe { max-width: 100% !important; }
.st-key-m7_compact_pair img { max-width: 100% !important; height: auto; }
.st-key-m7_compact_pair [data-testid="stImage"] { width: auto !important; }
</style>"""


def compact_height(preview, width=COMPACT_WIDTH):
    """Whole-pixel display height that keeps the preview's aspect ratio at the given width. The click component sizes its frame
    from an integer image height (st.image scales with CSS instead), so the rounding is done here once, explicitly."""
    return max(1, round(width * preview.shape[0] / preview.shape[1]))


def compact_pair(images, active=None):
    """Both photographs side by side at one fixed compact size (each fills half the page, aspect ratio kept, the same in every
    stage). Only the active image takes clicks; it is returned as the component's click dict, else None. Display only: a click is
    mapped by the rendered size reported with it, so corners stay in original-image coordinates."""
    ss = st.session_state
    click = None
    st.markdown(COMPACT_CSS, unsafe_allow_html=True)
    with st.container(key="m7_compact_pair"):
        for column, side in zip(st.columns(2), SIDES):
            with column:
                preview = images[side]["preview"]
                pts = ss["m7_points"][side]
                drawn = sel.draw_points(preview, to_preview_points(pts, preview, images[side]["size"]), close=True)
                st.caption(f"{SIDE_LABEL[side]} image: {len(pts)}/4 corners")
                if side == active:
                    click = streamlit_image_coordinates(
                        drawn, width=COMPACT_WIDTH, height=compact_height(preview), cursor="crosshair", image_format="JPEG", jpeg_quality=90,
                        key=f"m7_coarse_{side}_{ss['m7_gen']}",
                    )
                else:
                    st.image(drawn, width=COMPACT_WIDTH)
    return click


def zoom_token(side):
    ss = st.session_state
    return f"{side}-{ss['m7_gen']}-{len(ss['m7_points'][side])}"


def zoom_key(side):
    return f"m7_zoom_{side}_{st.session_state['m7_gen']}"


def accept_corner(side):
    """Commit the dragged position (or the clicked one if the marker was never moved) of the pending corner."""
    ss = st.session_state
    pending = ss["m7_pending"]
    if pending is None or pending[0] != side or len(ss["m7_points"][side]) >= 4:
        return
    point = ss["m7_refined"]
    value = ss.get(zoom_key(side))
    if value is not None:       # the component value is current even if the last drag's rerun has not rendered yet
        full = ss["m7_images_size"][side]
        window = sel.zoom_window(pending[1], ZOOM_HALF, full)
        fresh = cd.refined_point(value, zoom_token(side), (window[0], window[1]), (window[2], window[3]), full)
        point = fresh if fresh is not None else point
    ss["m7_points"][side].append(point if point is not None else pending[1])
    ss["m7_pending"] = ss["m7_refined"] = None
    ss["m7_gen"] += 1
    invalidate_confirmation(side)


def cancel_corner():
    """Discard the pending corner and every unaccepted drag; accepted corners are untouched."""
    ss = st.session_state
    ss["m7_pending"] = ss["m7_refined"] = None
    ss["m7_gen"] += 1


def corner_prompt(side, index):
    name = CORNER_NAMES[index]
    st.markdown(f"**{SIDE_LABEL[side]} image — Corner {index + 1} of 4: {CORNER_LABELS[name]} ({name})**")


def annotation_controls():
    """Only the correction buttons that currently do something."""
    ss = st.session_state
    counts = {side: len(ss["m7_points"][side]) for side in SIDES}
    if not (counts["left"] or counts["right"] or ss["m7_pending"]):
        return
    with st.container(horizontal=True, gap="small"):
        st.button("Undo Last Point", on_click=undo_point)
        for side in SIDES:
            if counts[side]:
                st.button(f"Reset {SIDE_LABEL[side]}", on_click=reset_side, args=(side,))
        if counts["left"] and counts["right"]:
            st.button("Reset Both", on_click=reset_both)


def corner_selection(images):
    ss = st.session_state
    points = ss["m7_points"]
    counts = {side: len(points[side]) for side in SIDES}
    annotation_controls()

    active = "left" if not ss["m7_left_confirmed"] else "right" if not ss["m7_right_confirmed"] else None
    ss["m7_stage"] = active or "ready"
    if active is None:
        compact_pair(images)
        for message in sel.check_corner_match(points["left"], points["right"]):
            st.warning(message)
        return True
    if active == "right":
        st.caption("On the right image, select the corresponding physical corners in the same order.")
    if counts[active] == 4 and ss["m7_pending"] is None:
        compact_pair(images)
        errors, advice = sel.check_corners(points[active])
        if active == "right" and not errors:
            advice += sel.check_corner_match(points["left"], points["right"])
        for message in errors:
            st.error(message)
        for message in advice:
            st.warning(message)
        if not errors:
            st.write(f"Review the {active} image markers, then confirm.")
        st.button(f"Confirm {SIDE_LABEL[active]} Image Selections", key=f"m7_confirm_{active}", type="primary",
                  on_click=confirm_side, args=(active,), disabled=bool(errors))
        return False

    full = images[active]["full"]
    full_size = (full.shape[1], full.shape[0])
    ss["m7_images_size"] = {side: (images[side]["full"].shape[1], images[side]["full"].shape[0]) for side in SIDES}
    k = counts[active]
    pending = ss["m7_pending"]

    if pending is None or pending[0] != active:
        corner_prompt(active, k)
        click = compact_pair(images, active)
        if click is not None:
            try:
                point = sel.click_to_source(click, (0, 0), full_size)
            except (KeyError, ValueError, TypeError):
                st.warning("Could not read that click. Please click the image again.")
            else:
                ss["m7_pending"] = (active, point)
                ss["m7_refined"] = None
                ss["m7_gen"] += 1
                st.rerun()
        return False

    # Zoom refinement of the pending coarse point: the marker is dragged; nothing is committed until Accept Corner
    coarse = pending[1]
    window = sel.zoom_window(coarse, ZOOM_HALF, full_size)
    zoom, crop_size = sel.make_zoom(full, window, ZOOM_DISPLAY_WIDTH)
    zoom_shown = (zoom.shape[1], zoom.shape[0])
    origin = (window[0], window[1])
    inside = [(i, p) for i, p in enumerate(points[active])
              if window[0] <= p[0] < window[0] + window[2] and window[1] <= p[1] < window[1] + window[3]]
    drawn = sel.draw_points(zoom, [sel.source_to_shown(p, origin, crop_size, zoom_shown) for _, p in inside],
                            radius=8, ids=[i for i, _ in inside], lines=False)
    st.markdown(ZOOM_BUTTON_CSS, unsafe_allow_html=True)
    corner_prompt(active, k)
    st.caption("Drag the yellow marker onto the exact corner, then accept it.")
    token = zoom_token(active)
    with st.container(horizontal_alignment="center"):
        with st.container(key="m7_zoom_box", width=ZOOM_DISPLAY_WIDTH):
            value = cd.corner_drag(drawn, cd.source_to_fraction(ss["m7_refined"] or coarse, origin, crop_size),
                                   cd.fraction_limits(origin, crop_size, full_size), token, zoom_key(active))
            dragged = cd.refined_point(value, token, origin, crop_size, full_size)
            if dragged is not None:
                ss["m7_refined"] = dragged
            with st.container(key="m7_zoom_actions"):
                accept_col, cancel_col = st.columns(2)
                accept_col.button("Accept Corner", key="m7_zoom_accept", on_click=accept_corner, args=(active,), type="primary",
                                  width="stretch")
                cancel_col.button("Cancel", key="m7_zoom_cancel", on_click=cancel_corner, width="stretch")
    return False


# ---------------------------------------------------------------- results

def kv_table(index_name, rows, columns):
    return st.table(pd.DataFrame(rows, columns=[index_name] + columns).set_index(index_name))


def show_reconstruction(result):
    """Step 4 output: any geometry problem, the mean Z-depth and the reconstructed 3D corners."""
    for warning in result["warnings"]:
        st.warning(warning)
    if result["errors"]:
        for error in result["errors"]:
            st.error(error)
        st.error("Dimensions are not shown because the reconstructed geometry is invalid. Correct the corners in Step 3.")
        return

    st.metric("Mean Z-depth (mm)", f"{result['summary']['mean_Z_depth_mm']:.1f}")
    kv_table("Corner", [[c["corner"], f"{c['X_mm']:.2f}", f"{c['Y_mm']:.2f}", f"{c['Z_depth_mm']:.2f}"] for c in result["corners"]],
             ["X (mm)", "Y (mm)", "Z (mm)"])
    st.caption("Coordinates are relative to the left camera. Z represents depth along its optical axis. X points right, Y down and "
               "Z forward.")


def triangulation_explanation():
    with st.expander("How Stereo Triangulation Works"):
        st.write(
            "Each selected pixel is corrected for its camera's lens distortion using that camera's intrinsic parameters. The two "
            "cameras then have projection matrices [I | 0] for the left camera and [R | T] for the right camera, from the calibrated "
            "rotation and translation. For each pair of corresponding corners, triangulation estimates the 3D point (X, Y, Z) that "
            "is consistent with both observed image positions. The two viewing rays rarely intersect exactly, so the point is an "
            "estimate."
        )
        st.write(
            "This general calibrated method works with cameras at any relative orientation. The simpler formula Z = fB / d (focal "
            "length times baseline over disparity) applies only to rectified, parallel image pairs and is not used here."
        )


def show_dimensions(result):
    """Step 5 output: estimated width and height and the edge lengths behind them."""
    st.write("The object dimensions are estimated from the distances between the reconstructed 3D corners.")
    s = result["summary"]
    c1, c2 = st.columns(2)
    c1.metric("Estimated Width (mm)", f"{s['width_mm']:.2f}", border=True)
    c2.metric("Estimated Height (mm)", f"{s['height_mm']:.2f}", border=True)

    st.write("**Edge Measurements**")
    lengths = {e["edge"]: e["length_3D_mm"] for e in result["edges"]}
    kv_table("Edge", [[label, f"{lengths[key]:.2f}"] for label, key in (("Top", "top_width"), ("Bottom", "bottom_width"),
                                                                         ("Left", "left_height"), ("Right", "right_height"))],
             ["Length (mm)"])
    st.caption("Width and height are calculated by averaging the corresponding opposite edges.")


def actual_size_keys():
    generation = st.session_state["m7_upload_gen"]
    return f"m7_gt_w_{generation}", f"m7_gt_h_{generation}"


def error_summary(rows):
    """One sentence about the compared dimensions: rows of (name, signed percentage error)."""
    def direction(pct):
        return None if round(abs(pct), 2) == 0 else "over" if pct > 0 else "under"

    ways = [direction(pct) for _, pct in rows]
    if len(rows) == 2 and ways[0] and ways[0] == ways[1]:
        a, b = (f"{abs(pct):.2f}%" for _, pct in rows)
        if a == b:
            return f"Both dimensions were {ways[0]}estimated by approximately {a}."
        return f"Both dimensions were {ways[0]}estimated: width by approximately {a} and height by {b}."
    parts = [f"{name.lower()} matched the actual value (within 0.01%)" if way is None
             else f"{name.lower()} was {way}estimated by approximately {abs(pct):.2f}%" for (name, pct), way in zip(rows, ways)]
    text = " and ".join(parts)
    return text[0].upper() + text[1:] + "."


def show_validation(model):
    """Step 6 (optional): reference sizes, an explicit Validate Measurements action and the comparison for the submitted values."""
    ss = st.session_state
    st.write("Enter the actual object dimensions to compare them with the estimated dimensions.")
    width_key, height_key = actual_size_keys()
    c1, c2 = st.columns(2)
    c1.number_input("Actual Width (mm)", min_value=0.0, value=None, step=1.0, format="%.2f", key=width_key)
    c2.number_input("Actual Height (mm)", min_value=0.0, value=None, step=1.0, format="%.2f", key=height_key)
    current = (ss[width_key], ss[height_key])
    if ss["m7_validated"] is not None and ss["m7_validated"] != current:
        ss["m7_validated"] = None               # edited since the last submission: validate again
    st.button("Validate Measurements", key="m7_validate", type="primary", on_click=validate_measurements)
    if ss["m7_validation_error"] and ss["m7_validation_error"][0] == current:
        st.error(ss["m7_validation_error"][1])

    truth = ss["m7_validated"]
    if truth is None:
        return
    # the same measurement with the reference sizes added; they only enter the error figures
    summary = measure_points(model, np.array(ss["m7_points"]["left"]), np.array(ss["m7_points"]["right"]), truth)["summary"]
    rows, signed = [], []
    for label, key, actual in (("Width", "width", truth[0]), ("Height", "height", truth[1])):
        if actual is not None:
            rows.append([label, f"{actual:.2f}", f"{summary[key + '_mm']:.2f}", f"{summary[key + '_abs_err_mm']:.2f}",
                         f"{abs(summary[key + '_err_pct']):.2f}"])
            signed.append((label, summary[key + "_err_pct"]))
    st.write("**Measurement Comparison**")
    kv_table("Dimension", rows, ["Actual (mm)", "Estimated (mm)", "Absolute Error (mm)", "Absolute Percentage Error (%)"])
    st.write(error_summary(signed))


def corner_step(images, pair_id):
    """Step 3: instructions and an explicit start, then corner selection. Returns True when both images are confirmed."""
    ss = st.session_state
    ss["m7_stage"] = "left" if not ss["m7_left_confirmed"] else "right" if not ss["m7_right_confirmed"] else "ready"
    if ss["m7_ack"] != pair_id:
        corner_instructions()
        st.button("Start Corner Selection", key="m7_start_selection", type="primary", on_click=start_selection, args=(pair_id,))
        return False
    if ss["m7_stage"] != "ready":
        with st.expander("View Instructions"):
            corner_instructions()
    complete = corner_selection(images)
    if complete:
        st.success("Left and right image selections are confirmed.")
    return complete


def step_box(box, number, active):
    """Heading of one step; an inactive step shows nothing else."""
    with box:
        with st.container(key=f"m7v_{'active' if active else 'locked'}_{number}"):
            optional = " (Optional)" if number == 6 else ""
            st.header(f"Step {number}: {STEP_TITLES[number]}{optional}", anchor=False)


def part_one():
    ss = st.session_state
    restore_inputs(experiment=False, measurement=True)
    st.html(PART_ONE_CSS)
    with st.container(key="m7v_head"):
        st.title(Q1_TITLE, anchor=False)
        st.markdown(Q1_DESCRIPTION)
    boxes = {n: st.container(border=True, key=f"m7v_step_{n}") for n in STEP_TITLES}
    step_box(boxes[1], 1, True)
    with boxes[1]:
        calibrate_workflow()

    model = ss["m7_visitor_model"]              # read after the workflow, which may have just set or cleared it
    ss["m7_measurement_enabled"] = model is not None
    uploads = images = result = None
    complete = False
    step_box(boxes[2], 2, model is not None)
    if model is not None:
        with boxes[2]:
            uploads = upload_section(model)
            if uploads is not None:
                pair_id = hashlib.sha256((uploads["left"]["digest"] + uploads["right"]["digest"]).encode()).hexdigest()[:16]
                if ss["m7_pair_id"] != pair_id:
                    reset_selection()                # stored photographs differ from the ones the corners belong to
                    ss["m7_pair_id"] = pair_id
                try:
                    with st.spinner("Preparing images..."):
                        images = {side: prepare_image(uploads[side]["digest"], uploads[side]["data"], uploads[side]["size"])
                                  for side in SIDES}
                except (sel.UploadError, OSError, ValueError) as error:
                    st.error(f"The images could not be decoded: {error}")

    step_box(boxes[3], 3, images is not None)
    if images is not None:
        with boxes[3]:
            complete = corner_step(images, pair_id)

    step_box(boxes[4], 4, complete)
    if complete:
        with boxes[4]:
            st.write("Stereo triangulation reconstructs the corresponding corners in 3D using the calibrated camera parameters.")
            st.button("Reconstruct 3D Points and Estimate Depth", key="m7_reconstruct", type="primary", on_click=calculate_now)
            if ss["m7_calculated"]:
                result = measure_points(model, np.array(ss["m7_points"]["left"]), np.array(ss["m7_points"]["right"]))
                show_reconstruction(result)
            triangulation_explanation()

    measured = result is not None and not result["errors"]
    step_box(boxes[5], 5, measured)
    step_box(boxes[6], 6, measured)
    if measured:
        with boxes[5]:
            show_dimensions(result)
        with boxes[6]:
            show_validation(model)
            st.button("Measure Another Stereo Pair", key="m7_another_image", on_click=measure_another_image,
                      help="Clears these photographs, corners and results. The active calibration is kept.")

    # highlight the next thing to do: validation (or the next pair) once measured; back to the corners if the geometry is invalid
    invalid = result is not None and bool(result["errors"])
    current = 6 if measured else 3 if invalid else 4 if complete else 3 if images is not None else 2 if model is not None else 1
    st.html(f"<style>.st-key-m7v_step_{current} {{ border-color: {ACCENT} !important; }}</style>")
    if ss["m7_cal_workflow"] is not None or model is not None:
        st.button("Reset Experiment", key="m7_reset_experiment", on_click=reset_all,
                  help="Clears the calibration, photographs, corners and results of this visitor experiment.")
    if ss.pop("m7_scroll_to_step2", False):          # last element, so Step 2 has rendered before the script runs
        st.html(SCROLL_TO_STEP2_JS.replace("__N__", str(ss["m7_upload_gen"])), unsafe_allow_javascript=True)



# ---------------------------------------------------------------- saved notebook experiment

RESULT_EDGES = (("Top", "top_width"), ("Bottom", "bottom_width"), ("Left", "left_height"), ("Right", "right_height"))
CHART_COLORS = ("#2E7DD7", "#C9363E")     # width, height: mid tones that stay readable on both themes
REFERENCE_COLOR = "#8A8F98"
LIGHT_TEXT = "#31333F"                     # chart text in the light theme
PAIR_KEY, PAIR_STEP3_KEY = "m7_exp_pair", "m7_exp_pair_step3"     # the shared selection (Step 2's widget) and Step 3's widget


def experiment_overlay(pair_id, side, selection):
    """The saved corners drawn on the display copy of one photograph, scaled by the copy's actual size."""
    path = DISPLAY_DIR / f"pair_{pair_id}_{side}.jpg"
    if not path.is_file():
        return None
    image = sel.make_preview(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB), PREVIEW_WIDTH)
    src_size = tuple(selection["image_size_wh"])
    shown = (image.shape[1], image.shape[0])
    pts = [sel.source_to_shown(p, (0, 0), src_size, shown) for p in selection[f"{side}_px"]]
    return sel.draw_points(image, pts, close=True, radius=10, font_scale=0.9, names=True)


def camera_columns(images):
    """Left and right images side by side with their camera captions; images maps side -> path, array or None."""
    for column, side, camera in zip(st.columns(2), SIDES, (LEFT_CAMERA, RIGHT_CAMERA)):
        with column:
            image = images[side]
            if image is None or (isinstance(image, Path) and not image.is_file()):
                st.warning(f"The {side} camera image is unavailable.")
            else:
                st.image(str(image) if isinstance(image, Path) else image, caption=f"{SIDE_LABEL[side]} Camera — {camera}",
                         width="stretch")


def results_calibration(model):
    st.write(f"The stereo cameras were calibrated using {len(model['pairs'])} matching checkerboard image pairs to determine their "
             "intrinsic and extrinsic parameters.")
    st.markdown("##### Calibration Setup")
    width, height = model["image_size"]
    kv_table("Parameter", [["Checkerboard inner corners", f"{PATTERN[0]} × {PATTERN[1]}"], ["Square size", f"{SQUARE_MM:g} mm"],
                           ["Image resolution", f"{width} × {height} px"], ["Valid calibration pairs", f"{len(model['pairs'])}"]],
             ["Value"])
    st.markdown("##### Calibration Photographs")
    camera_columns(CALIB_SAMPLE_IMAGES)
    st.markdown("##### Calibration Results")
    row = st.columns(2)
    row[0].metric("Measured baseline", f"{MEASURED_BASELINE_MM:.1f} mm", border=True)
    row[1].metric("Estimated baseline", f"{model['baseline_mm']:.1f} mm", border=True)
    for card, (label, key) in zip(st.columns(3), (("Left camera RMS", "rms_left"), ("Right camera RMS", "rms_right"),
                                                   ("Stereo RMS", "stereo_rms"))):
        card.metric(label, f"{model[key]:.3f} px", border=True)
    st.write("RMS represents calibration reprojection error in pixels.")

    with st.expander("View Calibration Details"):
        st.write("The intrinsic parameters describe each camera's focal lengths, principal point and lens distortion. The extrinsic "
                 "parameters describe the relative rotation and translation between the two cameras.")
        for side, symbol, key in (("Left", "K_L", "K1"), ("Right", "K_R", "K2")):
            st.markdown(f"**{side} intrinsic matrix** ${symbol}$ (pixels)")
            matrix_table(model[key], 4)
        st.markdown("**Distortion coefficients**")
        kv_table("Coefficient", [[name, f"{left:.6f}", f"{right:.6f}"] for name, left, right in
                                 zip(("k1", "k2", "p1", "p2", "k3"), model["D1"].ravel(), model["D2"].ravel())], ["Left", "Right"])
        st.caption("The radial coefficients k1 and k2 were estimated; p1, p2 and k3 were fixed at zero.")
        st.markdown("**Stereo rotation matrix** $R$ (right camera relative to left)")
        matrix_table(model["R"], 6)
        st.markdown("**Stereo translation vector** $T$ (mm)")
        kv_table("Component", [[name, f"{v:.4f}"] for name, v in zip(("Tx", "Ty", "Tz"), model["T"].ravel())], ["Value (mm)"])


def results_depth(pair, corners):
    st.write("Stereo triangulation was used to reconstruct the corresponding notebook corners in 3D using the calibrated camera "
             "parameters.")
    st.metric("Mean Z-depth", f"{pair['mean_Z_depth_mm']:.2f} mm", border=True)
    st.markdown("##### Reconstructed 3D Coordinates")
    kv_table("Corner", [[r.corner, f"{r.X_mm:.2f}", f"{r.Y_mm:.2f}", f"{r.Z_depth_mm:.2f}"] for r in corners.itertuples()],
             ["X (mm)", "Y (mm)", "Z (mm)"])
    st.write("Coordinates are relative to the left camera: X points right, Y down and Z forward. Z represents depth along its "
             "optical axis.")
    st.markdown("##### Mean Z-Depth")
    st.latex(r"Z_{\mathrm{mean}} = \frac{Z_{TL} + Z_{TR} + Z_{BR} + Z_{BL}}{4}")
    st.write("The mean Z-depth is the average of the four reconstructed corner depths $Z_{TL}$, $Z_{TR}$, $Z_{BR}$ and $Z_{BL}$.")
    with st.expander("How Stereo Triangulation Works"):
        st.markdown("Each selected pixel is first corrected for lens distortion and converted to normalized image coordinates using "
                    "its camera's intrinsic matrix ($K_L$ or $K_R$) and distortion coefficients. In normalized coordinates, the "
                    "calibrated projection matrices are:")
        st.latex(r"P_L = [\,I \mid 0\,], \qquad P_R = [\,R \mid T\,]")
        st.markdown("- $P_L$, $P_R$: left and right camera projection matrices\n"
                    "- $I$: identity rotation matrix; $0$: zero translation\n"
                    "- $R$, $T$: rotation and translation from the left camera frame to the right camera frame")
        st.markdown("For each pair of corresponding corners, triangulation uses the two image positions and this camera geometry to "
                    "estimate the 3D point $(X, Y, Z)$ most consistent with both observations. The two viewing rays generally do not "
                    "intersect exactly.")


def results_dimensions(pair, edges):
    st.write("The notebook dimensions were calculated using the distances between the reconstructed 3D corners.")
    c1, c2 = st.columns(2)
    c1.metric("Estimated Width", f"{pair['width_mm']:.2f} mm", border=True)
    c2.metric("Estimated Height", f"{pair['height_mm']:.2f} mm", border=True)
    st.markdown("##### Edge Measurements")
    lengths = dict(zip(edges["edge"], edges["length_3D_mm"]))
    kv_table("Edge", [[label, f"{lengths[key]:.2f}"] for label, key in RESULT_EDGES], ["Length (mm)"])
    st.markdown("##### Dimension Estimation")
    st.latex(r"L_{AB} = \sqrt{(X_B - X_A)^2 + (Y_B - Y_A)^2 + (Z_B - Z_A)^2}")
    st.latex(r"W = \frac{L_{\mathrm{top}} + L_{\mathrm{bottom}}}{2}, \qquad H = \frac{L_{\mathrm{left}} + L_{\mathrm{right}}}{2}")
    st.markdown("- $L_{AB}$: 3D distance between the reconstructed points $A$ and $B$\n"
                "- $X, Y, Z$: reconstructed spatial coordinates\n"
                "- $W$, $H$: estimated width and height, each the average of two opposite edges")


def dimension_chart(pairs, truth):
    """Grouped bars of the estimated width and height of every pair, with the actual dimensions as dashed reference lines."""
    import altair as alt          # ships with Streamlit
    order = [f"Pair {p['pair']}" for p in pairs]
    series = ["Estimated width", "Estimated height"]
    data = pd.DataFrame([{"Pair": f"Pair {p['pair']}", "Dimension": name, "Millimetres": p[key]}
                         for p in pairs for name, key in zip(series, ("width_mm", "height_mm"))])
    references = [f"Actual width ({truth['width']:g} mm)", f"Actual height ({truth['height']:g} mm)"]
    lines = pd.DataFrame({"Reference": references, "Millimetres": [truth["width"], truth["height"]]})
    top = 1.1 * max(truth["width"], data["Millimetres"].max())
    y = alt.Y("Millimetres:Q", title="Dimension (mm)", scale=alt.Scale(domain=[0, top], nice=False))
    base = alt.Chart(data).encode(x=alt.X("Pair:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13)),
                                  xOffset=alt.XOffset("Dimension:N", sort=series), y=y)
    bars = base.mark_bar().encode(
        color=alt.Color("Dimension:N", sort=series, scale=alt.Scale(domain=series, range=list(CHART_COLORS)),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("Pair:N"), alt.Tooltip("Dimension:N"), alt.Tooltip("Millimetres:Q", format=".2f", title="mm")])
    values = base.mark_text(dy=14, fontSize=12, fontWeight="bold", color="#FFFFFF").encode(
        text=alt.Text("Millimetres:Q", format=".1f"))
    rules = alt.Chart(lines).mark_rule(color=REFERENCE_COLOR, strokeWidth=2).encode(
        y=y, strokeDash=alt.StrokeDash("Reference:N", sort=references, scale=alt.Scale(domain=references, range=[[9, 4], [3, 3]]),
                                       legend=alt.Legend(title=None, orient="top", symbolType="stroke", symbolSize=500,
                                                         symbolStrokeColor=REFERENCE_COLOR, labelLimit=220)),
        tooltip=[alt.Tooltip("Reference:N")])
    # reference lines first, so the height reference passes behind the taller width bars
    chart = alt.layer(rules, bars, values).properties(height=380).configure(background="rgba(0,0,0,0)")
    if st.context.theme.type == "light":          # the chart is drawn outside the reach of the page CSS
        chart = (chart.configure_axis(labelColor=LIGHT_TEXT, titleColor=LIGHT_TEXT, labelOpacity=1, titleOpacity=1)
                 .configure_legend(labelColor=LIGHT_TEXT, labelOpacity=1))
    return chart


def results_validation(pair, pairs, truth):
    st.write(f"The estimated notebook dimensions were compared with its physically measured dimensions of {truth['width']:g} × "
             f"{truth['height']:g} mm. These reference dimensions are used only for validation.")
    st.markdown(f"##### Measurement Comparison: Pair {pair['pair']}")
    kv_table("Dimension", [[label, f"{truth[key]:.2f}", f"{pair[key + '_mm']:.2f}", f"{abs(pair[key + '_mm'] - truth[key]):.2f}",
                            f"{100 * abs(pair[key + '_mm'] - truth[key]) / truth[key]:.2f}"]
                           for label, key in (("Width", "width"), ("Height", "height"))],
             ["Actual (mm)", "Estimated (mm)", "Absolute Error (mm)", "Absolute Percentage Error (%)"])
    st.latex(r"E_{\mathrm{abs}} = |D_{\mathrm{estimated}} - D_{\mathrm{actual}}|, \qquad "
             r"E_{\%} = \frac{E_{\mathrm{abs}}}{D_{\mathrm{actual}}} \times 100")
    st.write("Here $D$ is the width or height being compared.")

    st.markdown("##### Summary of All Three Stereo Pairs")
    kv_table("Pair", [[f"Pair {p['pair']}", f"{p['mean_Z_depth_mm']:.2f}", f"{p['width_mm']:.2f}", f"{p['height_mm']:.2f}"]
                      for p in pairs], ["Mean Z-depth (mm)", "Width (mm)", "Height (mm)"])
    st.markdown("##### Overall Measurement Performance")
    for card, (key, value) in zip(st.columns(2), mean_percentage_errors(pairs, truth).items()):
        card.metric(f"Mean absolute percentage {key} error", f"{value:.2f}%", border=True)
    st.markdown("##### Estimated Dimensions vs. Actual Dimensions")
    st.altair_chart(dimension_chart(pairs, truth), width="stretch")


def mean_percentage_errors(pairs, truth):
    """Mean absolute percentage error of the width and of the height over all pairs, from the full-precision estimates."""
    return {key: float(np.mean([100 * abs(p[key + "_mm"] - truth[key]) / truth[key] for p in pairs])) for key in ("width", "height")}


def share_step3_pair():
    st.session_state[PAIR_KEY] = st.session_state[PAIR_STEP3_KEY]


def pair_selector(key, **options):
    return st.radio("Stereo pair", NOTEBOOK_PAIR_IDS, format_func=lambda i: f"Pair {i}", horizontal=True, key=key, **options)


def show_experiment():
    """The "experiment" view (My Experiments & Results > Question 1); the top navigation Back arrow is its only Back."""
    st.html(Q1_RESULTS_CSS)
    with st.container(key="m7q1res_head"):
        with st.container(key="m7q1res_title"):
            st.title("My Experiment & Results", anchor=False)
        st.header(Q1_TITLE, anchor=False)
    try:
        saved = load_saved_results()
        model = get_model()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Saved experiment results are unavailable: {error}")
        return
    truth = saved["summary"]["ground_truth_mm"]
    pairs = saved["summary"]["pairs"]            # full precision; the CSV files hold the per-corner and per-edge values

    with st.container(key="m7q1res_body"):
        st.markdown("##### Objective")
        st.write("Estimate the Z-depth, width and height of a rectangular notebook using calibrated stereo images and classical "
                 "computer vision techniques.")
        st.markdown("##### Experimental Setup")
        kv_table("Parameter", [["Left camera", LEFT_CAMERA], ["Right camera", RIGHT_CAMERA],
                               ["Measured camera baseline", f"{MEASURED_BASELINE_MM} mm"],
                               ["Actual notebook dimensions", f"{truth['width']:g} × {truth['height']:g} mm"],
                               ["Object measurement trials", f"{len(pairs)} stereo pairs"]], ["Value"])
        st.write("The notebook width includes its red spine.")

        def step(number):
            box = st.container(key=f"m7q1res_sec_{number}")
            box.header(f"Step {number}: {STEP_TITLES[number]}", anchor=False)
            return box

        with step(1):
            results_calibration(model)

        with step(2):
            st.write("Three stereo image pairs of the notebook were captured at different positions and orientations using the "
                     "calibrated camera setup.")
            pair_id = int(pair_selector(PAIR_KEY))
            camera_columns({side: DISPLAY_DIR / f"pair_{pair_id}_{side}.jpg" for side in SIDES})

        pair = next(p for p in pairs if p["pair"] == pair_id)
        with step(3):
            st.write("The same four physical corners of the notebook were manually selected in both images in the order TL, TR, BR "
                     "and BL (top-left, top-right, bottom-right and bottom-left).")
            st.session_state[PAIR_STEP3_KEY] = st.session_state[PAIR_KEY]
            pair_selector(PAIR_STEP3_KEY, on_change=share_step3_pair)
            try:
                selection = json.loads((Q1_DIR / "selections" / f"pair_{pair_id}_corners.json").read_text())
                assert selection["confirmed"] is True and selection["corner_order"] == list(CORNER_NAMES)
                camera_columns({side: experiment_overlay(pair_id, side, selection) for side in SIDES})
            except (OSError, ValueError, AssertionError, KeyError) as error:
                st.error(f"The corner selection for pair {pair_id} is unavailable: {error}")

        with step(4):
            results_depth(pair, saved["corners"][saved["corners"]["pair"] == pair_id])
        with step(5):
            results_dimensions(pair, saved["edges"][saved["edges"]["pair"] == pair_id])
        with step(6):
            results_validation(pair, pairs, truth)

        errors = mean_percentage_errors(pairs, truth)
        with st.container(key="m7q1res_conclusion"):
            st.header("Conclusion", anchor=False)
            st.markdown(
                "Calibrated stereo vision was successfully used to reconstruct the notebook's 3D corners, estimate its Z-depth and "
                "determine its physical dimensions. Across three stereo image pairs, the mean absolute percentage errors were "
                f"{errors['width']:.2f}% for width and {errors['height']:.2f}% for height. The results demonstrate that calibrated "
                "stereo images can be used to estimate real-world object dimensions without requiring the actual dimensions as input. "
                "Calibration quality and manual corner selection may influence measurement accuracy.")


# ---------------------------------------------------------------- Part 3: Room Measurement Using Stereo Videos

ROOM_VISITOR_BUTTON = "Measure a Room Using Your Own Stereo Videos"
ROOM_RESULTS_BUTTON = "View My Experiment & Results"
ROOM_CSS = """
<style>
/* paired images and videos share one compact, centred width */
.st-key-m7_room_cal_images, .st-key-m7_room_width_videos, .st-key-m7_room_length_videos, .st-key-m7_room_length_images,
.st-key-m7_room_overlap {
    width: 100%; max-width: 640px; margin: 0 auto; }
.st-key-m7_room_width_overlay { width: 100%; max-width: 760px; margin: 0 auto; }
.st-key-m7_room_body [class*="st-key-m7_room_sec_"] img { border-radius: 6px; }
.st-key-m7_room_body video { width: 100%; height: auto; aspect-ratio: 9 / 16; object-fit: contain; background: #000; border-radius: 8px; }
.st-key-m7_room_legend { font-size: 0.9rem; }
</style>
"""


def room_page_css():
    """The Question 1 results styles applied to this page's containers, followed by the styles only this page needs."""
    return Q1_RESULTS_CSS.replace("st-key-m7q1res_", "st-key-m7_room_") + ROOM_CSS


REPO_URL = "https://github.com/jchowdhury94/CSC-8830-Computer-Vision-Projects-Jannati-Chowdhury"
LOCAL_GUIDE_CLONE = f"git clone {REPO_URL}.git\ncd CSC-8830-Computer-Vision-Projects-Jannati-Chowdhury"
LOCAL_GUIDE_VENV_UNIX = "python3.13 -m venv .venv\nsource .venv/bin/activate"
LOCAL_GUIDE_VENV_WINDOWS = "py -3.13 -m venv .venv\n.venv\\Scripts\\Activate.ps1"
LOCAL_GUIDE_INSTALL = "python -m pip install -r Modules/Module_7/room_measurement_question_3/visitor_workflow/requirements.txt"
LOCAL_GUIDE_RUN = "python run_local.py"
LOCAL_GUIDE_FORMATS = "MP4, M4V, MOV, MKV, WebM, AVI"
SETUP_BUTTON = "Setup Instructions"
SETUP_SUBTITLE = "How to run the experiment on your computer"
RUN_BUTTON = "Run Your Experiment (Local Only)"
RUN_SUBTITLE = "Measure your own stereo videos (room width, height and length)"
SETUP_VIEW = "3_setup"
# The Setup Instructions page: the 900px width of the experiment pages, a centred heading and readable body text.
SETUP_CSS = """<style>
.stMainBlockContainer, .block-container { max-width: 900px !important; }
.st-key-m7setup_head { gap: 0; padding-bottom: 0.75rem; }
.st-key-m7setup_title { padding-bottom: 28px; }
.st-key-m7setup_head h1 {
    font-size: clamp(1.75rem, 7vw, 40px); font-weight: 800; line-height: 1.15; text-align: center; padding: 0; margin: 0; overflow-wrap: anywhere; }
.st-key-m7setup_head h2 {
    font-size: clamp(1.05rem, 3.5vw, 1.35rem); font-weight: 600; line-height: 1.3; text-align: center; padding: 0; margin: 0; overflow-wrap: anywhere; }
.st-key-m7setup_body h3 { font-size: 1.35rem; font-weight: 700; padding: 1rem 0 0.25rem; }
.st-key-m7setup_body :is(p, li) { overflow-wrap: anywhere; }
.st-key-m7setup_body [data-testid="stCode"] :is(pre, code) { white-space: pre-wrap !important; overflow-wrap: anywhere; }
@media (prefers-color-scheme: light) {
    :root:not([data-theme="dark"]) :is(.st-key-m7setup_head h1, .st-key-m7setup_head h2) { color: #31333F; opacity: 1; }
    :root:not([data-theme="dark"]) .st-key-m7setup_body :is(h3, [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, [data-testid="stMarkdownContainer"] strong,
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] *, [data-testid="stExpander"] summary p) { color: #31333F !important; opacity: 1 !important; }
    :root:not([data-theme="dark"]) .st-key-m7setup_body [data-testid="stCode"] :is(pre, code, span) { color: #31333F !important; }
}
</style>"""
# Landing page: the public website's local-only explanation between the heading and the cards.  Light theme: the small label, that explanation
# and the note under the cards use the primary text colour instead of reduced opacity.
ROOM_LANDING_CSS = """<style>
.st-key-m7_room_local_notice { margin-bottom: 28px; }
.st-key-m7_room_local_notice [data-testid="stMarkdownContainer"] { margin: 0; }
.st-key-m7_room_local_notice p { font-size: 0.95rem; line-height: 1.5; text-align: center; margin: 0; opacity: 0.85; }
@media (prefers-color-scheme: light) {
    :root:not([data-theme="dark"]) :is(.st-key-m7_sel_label p, .st-key-m7_sel_heading h2, .st-key-m7_room_local_notice p, .st-key-m7_room_run_note p) { color: #31333F; opacity: 1; }
}
</style>"""
RUN_LOCAL_ONLY_NOTICE = ("Stereo video calibration and room measurement require local execution due to the computational resources needed to "
                         "process high-resolution videos. Follow the Setup Instructions to run the experiment on your computer.")
RUN_NOT_RUNNING_NOTE = ("The room measurement application is not running at {url}. Open **Setup Instructions** above, start everything with "
                        "`python run_local.py`, then press Check again.")


def room_visitor_choice():
    """Room Measurement landing page, shared by the Cloud website and the local website.  Setup Instructions opens its own page.  Run Your
    Experiment (Local Only) is enabled only in local mode (run_local.py) while the standalone application answers on its loopback port; it is
    then a plain link without a target attribute, so the standalone application opens in THIS browser tab (on its calibration page).  Nothing
    is uploaded, decoded or measured by this website."""
    st.markdown(select_css() + ROOM_LANDING_CSS, unsafe_allow_html=True)
    with st.container(key="m7_sel_layout"):
        with st.container(key="m7_sel_label"):
            st.markdown("MODULE 7")
        with st.container(key="m7_sel_heading"):
            st.header(ROOM_VISITOR_BUTTON, anchor=False)
        if not local_mode.is_local_mode():
            with st.container(key="m7_room_local_notice"):
                st.markdown(RUN_LOCAL_ONLY_NOTICE)
        with st.container(key="m7_sel_panels"):
            with st.container(key="m7_open_room_setup"):
                st.button(panel_label(SETUP_BUTTON, SETUP_SUBTITLE), key="m7_setup_card", on_click=select_part, args=(SETUP_VIEW,), width="stretch")
            note = None
            if not local_mode.is_local_mode():
                st.button(panel_label(RUN_BUTTON, RUN_SUBTITLE), key="m7_open_room_run", disabled=True, width="stretch")
            elif local_mode.visitor_app_running():
                with st.container(key="m7_open_room_run"):
                    st.html(card_link(local_mode.visitor_url(), RUN_BUTTON, RUN_SUBTITLE))
            else:
                st.button(panel_label(RUN_BUTTON, RUN_SUBTITLE), key="m7_open_room_run", disabled=True, width="stretch")
                note = RUN_NOT_RUNNING_NOTE.format(url=local_mode.visitor_url())
            if note:
                with st.container(key="m7_room_run_note"):
                    st.markdown(note)
                    if local_mode.is_local_mode():
                        st.button("Check again", key="m7_room_run_recheck")


def room_setup_instructions():
    """The Setup Instructions page.  It never uploads, decodes or measures anything: the room measurement application is a separate program
    that runs only on the visitor's own computer."""
    st.markdown(SETUP_CSS, unsafe_allow_html=True)
    with st.container(key="m7setup_head"):
        with st.container(key="m7setup_title"):
            st.title(SETUP_BUTTON, anchor=False)
        st.header(_Q3_NAME, anchor=False)
    with st.container(key="m7setup_body"):
        st.subheader("Why Run Locally?", anchor=False)
        st.markdown("Processing high-resolution stereo videos requires more memory than the public hosting environment provides. This "
                    "experiment runs locally on your computer.")
        st.markdown("The saved experimental results are available on this website under **My Experiments & Results > "
                    "Room Measurement Using Stereo Videos**.")

        st.subheader("System Requirements", anchor=False)
        st.markdown("- **Python 3.13** (tested version: 3.13.7).\n"
                    "- At least **4 GB of available memory** recommended.\n"
                    "- Developed and tested on **macOS with Apple silicon**. Other operating systems have not been fully verified.")

        st.subheader("Step 1: Download the Repository", anchor=False)
        st.markdown("**Option A: clone with Git** (requires [Git](https://git-scm.com/downloads)):")
        st.code(LOCAL_GUIDE_CLONE, language="bash", wrap_lines=True)
        st.markdown(f"**Option B: download a ZIP** from the [GitHub repository]({REPO_URL}) (**Code > Download ZIP**), extract it, "
                    "and open a terminal in the extracted folder.")

        st.subheader("Step 2: Create a Virtual Environment", anchor=False)
        st.markdown("**macOS or Linux:**")
        st.code(LOCAL_GUIDE_VENV_UNIX, language="bash", wrap_lines=True)
        st.markdown("**Windows (PowerShell):**")
        st.code(LOCAL_GUIDE_VENV_WINDOWS, language="powershell", wrap_lines=True)

        st.subheader("Step 3: Install Dependencies", anchor=False)
        st.code(LOCAL_GUIDE_INSTALL, language="bash", wrap_lines=True)

        st.subheader("Step 4: Launch the Application", anchor=False)
        st.code(LOCAL_GUIDE_RUN, language="bash", wrap_lines=True)
        st.markdown("This starts both applications, reachable only from your computer:\n"
                    "- Main local website: http://127.0.0.1:8501\n"
                    "- Standalone room measurement application: http://127.0.0.1:8640")
        st.markdown("On the local website, go to **Module 7 > Run Your Own Experiment > Room Measurement Using Stereo Videos > "
                    f"{RUN_BUTTON}**. Press **Ctrl+C** in the terminal to stop the applications.")

        st.subheader("Step 5: Run Your Experiment", anchor=False)
        st.markdown("1. Calibrate the stereo cameras or upload a saved calibration.\n"
                    "2. Upload the stereo room videos.\n"
                    "3. Select frames and annotate wall boundaries.\n"
                    "4. Estimate the room width, height and length.")
        st.markdown("The Room Width and Height Measurement uses two stereo video pairs by default. The Room Length Measurement uses "
                    "three stereo video pairs by default. Each measurement also supports the other number.")

        st.subheader("Recording Requirements", anchor=False)
        st.markdown("**Recommended when recording:**\n"
                    "- For each wall, keep the stereo setup at a fixed location and rotate it toward different portions of the wall.\n"
                    "- Maintain overlapping views between adjacent viewing orientations.\n"
                    "- Keep the relative camera configuration as consistent as possible.\n"
                    "- Use camera settings consistent with the calibration.\n"
                    "- Record a sufficiently stationary scene.\n"
                    "- Capture useful wall boundaries and floor texture.")
        st.markdown("**Required:** room videos must have the same resolution and orientation as the calibration. They are never resized "
                    "or rotated.")
        with st.expander("Video formats and limits"):
            st.markdown(f"**Formats:** {LOCAL_GUIDE_FORMATS}.")
            st.markdown("**Room videos:** 1\u2013120 seconds and 1\u2013480 fps per video; up to 1,024 MB per video, with 4,096 MB of "
                        "temporary storage shared by both measurements. H.265/HEVC decoding depends on your computer's OpenCV build.")
            st.markdown("**Calibration videos** have separate limits: 10\u2013900 seconds and at most 40,000 frames per video; matching "
                        "left and right resolution, with frame rates within 1 fps; up to 2,048 MB per file and 4,096 MB in total.")
            st.caption("These are the default limits. The application shows and enforces the limits in effect.")

        st.subheader("Memory and Temporary Files", anchor=False)
        st.markdown("- Uploaded videos and extracted frames are stored temporarily.\n"
                    "- Prolonged inactivity can cause unfinished input data to expire.")

        st.subheader("Practical Limitations", anchor=False)
        st.markdown("This experiment demonstrates room measurement using classical stereo vision. Estimated dimensions may vary with "
                    "camera positioning, calibration quality, scene visibility and manual boundary selection.")

        with st.expander("Troubleshooting"):
            st.markdown("- **Python command not found:** install Python 3.13 and check that the virtual environment is activated.\n"
                        "- **Dependency installation fails:** upgrade pip (`python -m pip install --upgrade pip`) and retry.\n"
                        "- **Port already in use:** `run_local.py` names the busy port and starts nothing. Close the program using it, "
                        "or choose other ports, for example `python run_local.py --website-port 8502 --visitor-port 8641`.\n"
                        f"- **{RUN_BUTTON} is unavailable:** you are on the public website, or the room measurement application "
                        "is not running. Start it with `python run_local.py` and press **Check again**.\n"
                        "- **A video upload is rejected:** read the message; it names the check that failed (file type, size, length, "
                        "frame rate, resolution or orientation).\n"
                        "- **Not enough memory:** close other large programs so that at least 4 GB is free, then try again.")
        st.markdown(f"Full source code and documentation: [GitHub repository]({REPO_URL}).")


def _viewpoint_counts():
    a, b = len(room_data.VIDEO_GROUPS), len(room_data.WALL_B_GROUPS)
    return a, b, a + b


ROOM_OBJECTIVE = ("The objective of this experiment is to estimate the width, length, and height of a rectangular room using stereo videos "
                  "captured from multiple viewpoints. Classical computer vision techniques are used to reconstruct wall boundaries and "
                  "obtain metric room dimensions, which are then compared with physical measurements.")


def room_diagram(svg):
    """One of the static room diagrams, centred; its secondary labels are drawn in the page's dark text colour."""
    with st.container(horizontal_alignment="center"):
        st.image(svg.replace("#4B5563", LIGHT_TEXT), width=520)


def video_pair(members):
    """The left and right playback copy of one viewpoint; ``members`` holds that viewpoint's (path, viewpoint, label, exists)."""
    for column, side, camera, (path, _, _, exists) in zip(st.columns(2), SIDES, (LEFT_CAMERA, RIGHT_CAMERA), members):
        with column:
            if exists:
                st.video(str(path), format="video/mp4")
            else:
                st.info(f"Video not available: {path.name} is not included in this deployment. "
                        "The measurement results do not depend on it.")
            st.caption(f"{SIDE_LABEL[side]} Camera — {camera}", text_alignment="center")


def viewpoint_videos(status, groups, key):
    """A viewpoint selector and the videos of the selected viewpoint only."""
    group = st.radio("Viewpoint", list(groups), format_func=lambda g: f"Viewpoint {list(groups).index(g) + 1}", horizontal=True,
                     key=f"{key}_view")
    with st.container(key=key):
        video_pair([item for item in status if item[1] == group])


def _room_acquisition(results):
    """Step 2: how the room was recorded, and the playback copies of the ten recordings."""
    a, b, total = _viewpoint_counts()
    width, height = results["image_size_wh"]

    st.markdown("##### 2.1 Stereo Camera Setup")
    kv_table("Parameter", [["Left camera", LEFT_CAMERA], ["Right camera", RIGHT_CAMERA],
                           ["Physical stereo baseline", f"{results['pose']['baseline_mm']:.0f} mm"],
                           ["Camera lens height", f"{results['lens_height_check']['measured_lens_height_mm'] / 10:g} cm"],
                           ["Recording resolution", f"{width} × {height} px"], ["Recording frame rate", "Approximately 30 fps"],
                           ["Orientation", "Portrait"]], ["Value"])
    st.write("For each wall, the stereo setup stayed at one fixed location and was rotated to capture overlapping viewpoints. Width and "
             f"height were measured on one wall and length on an adjacent wall: {_WORDS.get(total, total)} stereo viewpoints and "
             f"{_WORDS.get(2 * total, 2 * total)} recordings.")
    room_diagram(room_figures.ROOM_DIMENSIONS_SVG)
    st.caption("The videos below are resized web-playback copies of the original recordings.", text_alignment="center")

    st.markdown("##### 2.2 Room Width and Height Measurement")
    st.write("Viewpoint 1 covers the left part of the wall and Viewpoint 2 the right part, with overlap between them.")
    room_diagram(room_figures.VIEWPOINT_SVG[a])
    viewpoint_videos(room_data.video_status(), room_data.VIDEO_GROUPS, "m7_room_width_videos")

    st.markdown("##### 2.3 Room Length Measurement")
    st.write("Viewpoints 1 and 3 cover the two ends of the longer wall; Viewpoint 2 overlaps both and connects them.")
    room_diagram(room_figures.VIEWPOINT_SVG[b])
    viewpoint_videos(room_data.wall_b_video_status(), room_data.WALL_B_GROUPS, "m7_room_length_videos")


FRAME_COLUMNS = (("V1 Left", "AL"), ("V1 Right", "PL"), ("V2 Left", "AR"), ("V2 Right", "PR"))     # table heading, saved recording key
BOUNDARY_LEGEND = (("#00BCD4", "●", "Cyan dots", "detected edge points"), ("#E0B000", "▬", "Yellow lines", "fitted boundaries"),
                   (ACCENT, "◆", "Red diamonds (*)", "geometrically inferred corners"))


def _width_height_boundaries():
    st.markdown("##### 3.1 Room Width and Height Measurement")
    try:
        rows = room_data.width_height_frame_sets()
    except room_data.ResultsUnavailable as error:
        st.error(f"The width and height frame sets are unavailable. {error}")
        return
    count = _WORDS.get(len(rows), len(rows))
    st.write(f"{str(count).capitalize()} frame sets were selected by image sharpness (variance of the Laplacian), with a small penalty on "
             "frame-to-frame motion. Frame Set 1 uses each recording's sharpest frame; Frame Sets 2–5 use the sharpest frame within "
             "±15 frames of 20%, 40%, 60% and 80% of the video.")
    kv_table("Frame set", [[f"{r['set']}"] + [f"{r['frames'][key]}" for _, key in FRAME_COLUMNS] for r in rows],
             [title for title, _ in FRAME_COLUMNS])
    note = "Frame indices start at zero. The left and right recordings were not synchronized, so the experiment relies on a static scene."
    for key, index, sets in room_data.repeated_frames(rows):
        column = next(title for title, k in FRAME_COLUMNS if k == key)
        note += (f" Frame {index} ({column}) is used in Frame Sets {' and '.join(str(n) for n in sets)}, so the frame sets are not "
                 "independent.")
    st.caption(note)

    st.markdown("**Boundary selection**")
    st.write("Approximate seed lines were set manually, before any 3D result existed, and reused for all frame sets (a line scan guided "
             "the two Viewpoint 2 corner seeds). In each lens-corrected frame, image-gradient edge points near each seed were fitted with a "
             "robust line. Each viewpoint requires the vertical wall-corner line in both cameras and the ceiling line along the measured "
             "wall in the right camera.")

    images = [item for item in room_data.image_status() if item[1] == "corners"]
    view = st.radio("Viewpoint", range(len(images)), format_func=lambda i: f"Viewpoint {i + 1}", horizontal=True,
                    key="m7_room_width_overlay_view")
    path, _, _, exists = images[view]
    with st.container(key="m7_room_width_overlay"):
        if exists:
            st.image(str(path), width="stretch")
        else:
            st.warning(f"Visualization not available: {path.name} is missing from the committed outputs.")
    st.caption(f"Representative visualization from Frame Set 1, Viewpoint {view + 1}: left camera (left) and right camera (right).",
               text_alignment="center")
    with st.container(key="m7_room_legend"):
        st.markdown("".join(f"<p><span style='color:{color}'>{mark}</span> <strong>{name}:</strong> {meaning}</p>"
                            for color, mark, name, meaning in BOUNDARY_LEGEND), unsafe_allow_html=True)
    st.write("The ceiling line drawn along the side wall is not used.")


def _length_boundaries(wb):
    st.markdown("##### 3.2 Room Length Measurement")
    if wb is None:
        st.error("The room length frame sets are unavailable.")
        return
    frames = [r["frame"] for r in wb["per_frame"]]
    st.write(f"{str(_WORDS.get(len(frames), len(frames))).capitalize()} frame sets were used, each taking the same frame index from all "
             "six recordings.")
    kv_table("Frame set", [[f"{n}", f"{frame}"] for n, frame in enumerate(frames, 1)], ["Frame index across the six recordings"])
    st.write("Wall-corner edges were marked manually with two points each, separately for every frame set, in both cameras at Viewpoints 1 "
             "and 3. Viewpoint 2 connects the two end viewpoints during registration and needs no corner annotation.")

    frame = st.radio("Frame set", frames, format_func=lambda f: f"Frame Set {frames.index(f) + 1} — Frame {f}", horizontal=True,
                     key="m7_room_length_frame_set")
    viewpoint = st.radio("Viewpoint", room_data.LENGTH_BOUNDARY_VIEWPOINTS, format_func=lambda v: f"Viewpoint {v}", horizontal=True,
                         key="m7_room_length_overlay_view")
    with st.container(key="m7_room_length_images"):
        camera_columns({side: room_data.DISPLAY_DIR / room_data.length_boundary_name(frame, viewpoint, side) for side in SIDES})
    st.caption("Red line: saved wall-corner annotation between its two marked points (white circles). Frames are shown without lens "
               "correction.", text_alignment="center")


def _room_calibration():
    """Step 1: the saved room-video calibration. Every number comes from the calibration file; nothing is recalibrated."""
    try:
        cal = room_data.load_calibration()
    except room_data.ResultsUnavailable as error:
        st.error(f"Camera calibration details are unavailable. {error}")
        return
    cameras = {side: cal[side]["camera"].split(",")[0] for side in SIDES}
    cols, rows = cal["pattern"]

    st.markdown("##### 1.1 Calibration Setup")
    st.write("Checkerboard videos were used to estimate each camera's intrinsic parameters and lens distortion, and an initial stereo "
             "geometry.")
    kv_table("Parameter", [["Left camera", cameras["left"]], ["Right camera", cameras["right"]],
                           ["Calibration image resolution", f"{cal['width']} × {cal['height']} px"],
                           ["Checkerboard inner corners", f"{cols} × {rows}"], ["Checkerboard square size", f"{cal['square_mm']:g} mm"],
                           ["Left-camera corner sets", f"{cal['corner_sets']['left']}"],
                           ["Right-camera corner sets", f"{cal['corner_sets']['right']}"],
                           ["Stereo corner sets", f"{cal['corner_sets']['stereo']}"]], ["Value"])
    st.write("A corner set holds the inner corners from one checkerboard view; a stereo corner set holds them for both cameras.")
    with st.container(key="m7_room_cal_images"):
        camera_columns({side: room_data.DISPLAY_DIR / name for side, name in room_data.CALIBRATION_IMAGES.items()})
    st.caption("Representative checkerboard detections. These frames are not verified inputs to the original calibration fit or a "
               "synchronized stereo pair.", text_alignment="center")

    st.markdown("##### 1.2 Camera Parameters")
    st.write("Each intrinsic matrix holds a camera's focal lengths $f_x$, $f_y$ and principal point $(c_x, c_y)$ in pixels. The distortion "
             "coefficients describe how its lens bends straight lines.")
    for side, symbol in (("left", "K_L"), ("right", "K_R")):
        st.markdown(f"**{SIDE_LABEL[side]} intrinsic matrix** ${symbol}$ (pixels)")
        matrix_table(np.array(cal[side]["K"]), 4)
    st.markdown("**Distortion coefficients**")
    kv_table("Coefficient", [[name, f"{cal['left']['distortion'][name]:.6f}", f"{cal['right']['distortion'][name]:.6f}"]
                             for name in cal["left"]["distortion"]], ["Left", "Right"])
    st.caption("Coefficients are listed in OpenCV order: k1, k2, p1, p2, k3. The radial coefficients k1, k2 and k3 were estimated; "
               "p1 and p2 were fixed at zero.")

    st.markdown("##### 1.3 Calibration Reprojection Errors")
    st.write("Reprojection error is the distance between detected calibration points and their positions projected with the estimated "
             "camera parameters, summarized as a root mean square (RMS) value.")
    for card, (label, key) in zip(st.columns(3), (("Left camera RMS", "left"), ("Right camera RMS", "right"), ("Stereo RMS", "stereo"))):
        card.metric(label, f"{cal['rms_px'][key]:.3f} px", border=True)

    st.markdown("##### 1.4 Stereo Baseline")
    row = st.columns(2)
    row[0].metric("Estimated calibration baseline", f"{cal['estimated_baseline_mm']:.2f} mm", border=True)
    row[1].metric("Physical baseline used for reconstruction", f"{cal['baseline_mm']:.2f} mm", border=True)
    st.write(f"The physically measured baseline of {cal['baseline_mm']:g} mm was used to establish the metric scale. Relative camera poses "
             "were re-estimated from the room recordings, so the stereo RMS and estimated baseline describe the calibration only.")


# Display-only geometric schematic for Step 4.3 (not reconstructed data): each camera centre and the wall edge span one back-projected plane.
CORNER_GEOMETRY_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='520' height='360' viewBox='0 0 520 360' font-family='sans-serif' font-size='13' "
    f"fill='{LIGHT_TEXT}'>"
    "<rect width='520' height='360' rx='10' fill='#FFFFFF'/>"
    "<text x='260' y='24' text-anchor='middle'>Illustration, not to scale</text>"
    "<polygon points='130,200 390,200 500,342 20,342' fill='#E5E7EB' stroke='#9CA3AF'/>"
    "<text x='260' y='328' text-anchor='middle'>Floor plane (n, d)</text>"
    f"<polygon points='95,205 260,58 260,250' fill='{ACCENT}' fill-opacity='0.16' stroke='{ACCENT}'/>"
    f"<polygon points='425,205 260,58 260,250' fill='{DOWNLOAD_BLUE}' fill-opacity='0.16' stroke='{DOWNLOAD_BLUE}'/>"
    f"<path d='M95 214V296M425 214V296' stroke='{LIGHT_TEXT}' stroke-dasharray='3 4' fill='none'/>"
    f"<path d='M260 58V170' stroke='{LIGHT_TEXT}' stroke-width='4' fill='none'/>"
    f"<path d='M260 170V250' stroke='{LIGHT_TEXT}' stroke-width='3' stroke-dasharray='7 5' fill='none'/>"
    f"<rect x='73' y='196' width='30' height='19' rx='4' fill='{ACCENT}'/><rect x='417' y='196' width='30' height='19' rx='4' fill='{DOWNLOAD_BLUE}'/>"
    "<text x='80' y='171' text-anchor='middle' font-weight='700'>Left camera</text>"
    "<text x='80' y='188' text-anchor='middle'>center (origin)</text>"
    "<text x='440' y='171' text-anchor='middle' font-weight='700'>Right camera</text>"
    "<text x='440' y='188' text-anchor='middle'>center C<tspan baseline-shift='sub' font-size='10'>R</tspan></text>"
    f"<text x='175' y='112' text-anchor='end' fill='{ACCENT}' font-weight='700'>Left plane</text>"
    f"<text x='345' y='112' fill='{DOWNLOAD_BLUE}' font-weight='700'>Right plane</text>"
    "<text x='260' y='46' text-anchor='middle' font-weight='700'>Wall edge: intersection of the two planes</text>"
    f"<path d='M260 241l9 9l-9 9l-9-9z' fill='{ACCENT}' stroke='#FFFFFF' stroke-width='1.5'/>"
    "<text x='260' y='279' text-anchor='middle' font-weight='700'>Bottom corner B</text>"
    "</svg>")


def _dimension_estimation(results):
    """Step 4: the concepts and general formulas applied in the room experiment.  The only numbers are saved ones."""
    st.markdown("##### 4.1 Feature Matching and Stereo Pose Estimation")
    st.markdown(f"Features in the {LEFT_CAMERA} and {RIGHT_CAMERA} video frames were matched. Epipolar geometry was used to estimate the "
                f"relative rotation and translation between the cameras. The measured baseline of {results['pose']['baseline_mm']:.0f} mm "
                "provided the physical scale.")
    st.latex(r"\tilde{x}_R^{\top} E\,\tilde{x}_L = 0")
    st.latex(r"E = [T]_{\times} R")
    st.markdown("- $E$: essential matrix\n"
                "- $R$, $T$: camera rotation and translation\n"
                "- $\\tilde{x}_L$, $\\tilde{x}_R$: normalized homogeneous image coordinates\n"
                "- $[T]_{\\times}$: skew-symmetric matrix representing the cross product with $T$")
    frame_sets, length_sets = _WORDS.get(results["n_sets_ok"], results["n_sets_ok"]), len(room_data.LENGTH_BOUNDARY_FRAMES)
    st.markdown(f"**Width and height:** One shared stereo pose was estimated using both viewpoints across {frame_sets} frame sets.\n\n"
                f"**Length:** A separate stereo pose was estimated for each of the {_WORDS[len(room_data.WALL_B_GROUPS)]} viewpoints in "
                "each frame set.")

    st.markdown("##### 4.2 3D Reconstruction and Floor Plane Estimation")
    st.markdown("Stereo triangulation converted matched image points into 3D points. Reconstructed 3D points from the lower region of the "
                "room images were used to estimate the floor plane.")
    st.latex(r"n^{\top} X + d = 0, \qquad \|n\| = 1")
    st.markdown("- $n$: unit normal vector of the floor plane\n"
                "- $X$: 3D point on the floor plane\n"
                "- $d$: signed plane offset")
    check = results.get("lens_height_check")
    if check:
        st.markdown("**Camera Height Validation**")
        kv_table("Measurement", [[f"Estimated — Viewpoint {n}", f"{mm / 10:.2f} cm"]
                                 for n, mm in enumerate(check["estimated_floor_height_mm_view1_view2"], 1)]
                 + [["Physically measured", f"{check['measured_lens_height_mm'] / 10:.2f} cm"]], ["Height"])
        st.caption("Supplementary check from the width and height measurement. The estimated camera heights were compared with the "
                   "physically measured height, which was not used in the estimation.")

    st.markdown("##### 4.3 Wall Corner Reconstruction")
    st.markdown("The marked vertical wall boundaries were back-projected into 3D planes. The intersection of these planes with the floor "
                "plane determined the bottom wall corners, even when partially hidden by furniture.")
    room_diagram(CORNER_GEOMETRY_SVG)
    st.caption("Illustration of the geometry, not reconstructed data. The dashed part of the edge represents a hidden section.",
               text_alignment="center")
    st.latex(r"n_L^{\top} B = 0")
    st.latex(r"n_R^{\top} (B - C_R) = 0")
    st.latex(r"n^{\top} B + d = 0")
    st.markdown("- $B$: estimated bottom corner, in coordinates with the left camera center as the origin\n"
                "- $n_L$, $n_R$: back-projected plane normals, expressed in the same coordinate system\n"
                "- $C_R$: right-camera center\n"
                "- $n$, $d$: floor-plane normal and signed offset")
    st.markdown("**Width and height:** The bottom corners were reconstructed, and the upper corners were estimated using the ceiling "
                "boundaries in the right-camera images and the vertical direction.\n\n"
                "**Length:** Only the two bottom corners at the ends of the adjacent wall were reconstructed.")

    st.markdown("##### 4.4 Viewpoint Registration")
    st.markdown("Matched features in the overlapping room recordings were used to align the reconstructed 3D points from different "
                "viewpoints into a common coordinate system.")
    st.latex(r"Q = R P + t")
    st.markdown("- $P$: original 3D point\n"
                "- $Q$: transformed 3D point\n"
                "- $R$, $t$: rotation and translation between viewpoints")
    st.markdown("**Width and height:** Viewpoint 1 was aligned with Viewpoint 2.\n\n"
                "**Length:** Viewpoints 1 and 3 were aligned with Viewpoint 2.")
    overlap = next(item for item in room_data.image_status() if item[1] == "overlap")
    with st.container(key="m7_room_overlap"):
        if overlap[3]:
            st.image(str(overlap[0]), width="stretch")
            st.caption("Width and height measurement: a sample of matched features used for registration between Viewpoints 1 and 2 "
                       "(left camera).", text_alignment="center")
        else:
            st.warning(f"Visualization not available: {overlap[0].name} is missing from the committed outputs.")

    st.markdown("##### 4.5 Room Dimension Estimation")
    st.markdown("**Width:** The Euclidean distance between the two reconstructed bottom corners of the first wall.")
    st.latex(r"W = \left\| B'_2 - B'_1 \right\|")
    st.markdown("**Length:** The Euclidean distance between the two reconstructed bottom corners of the adjacent wall.")
    st.latex(r"L = \left\| B'_3 - B'_1 \right\|")
    st.markdown("$B'_i$ is the bottom corner from Viewpoint $i$, expressed in the common coordinate system of that wall's measurement. "
                "The width and length measurements have separate viewpoints and coordinate systems, so $B'_1$ is a different point in "
                "each equation.")
    st.markdown("**Height:** The average of the estimated heights at both ends of the first wall.")
    st.latex(r"H = \frac{H_1 + H_2}{2}")
    st.markdown("$H_1$ and $H_2$ are the estimated heights at the two ends.")
    st.markdown(f"The final dimensions were calculated by averaging the measurements across {frame_sets} frame sets for width and height "
                f"and {_WORDS.get(length_sets, length_sets)} frame sets for length.")


_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}

ROOM_SD_NOTE = "A smaller standard deviation indicates greater consistency across frame sets, but does not necessarily indicate greater accuracy."


def _room_measurement_results(results):
    """Step 5: the estimated dimensions, their consistency over the frame sets, their comparison with the physical measurements and the
    conclusion.  Every number is calculated from the full-precision saved values and rounded only here."""
    try:
        wall_b = room_data.load_wall_b()
        consistency = room_data.measurement_consistency(room_data.load_frame_sets())
    except room_data.ResultsUnavailable as error:
        st.error(f"Room measurement results are unavailable. {error}")
        return
    rows = room_data.comparison_rows(results, wall_b)                 # width, length, height
    estimates = {r["dimension"]: f"{r['estimate_cm']:.2f} cm" for r in rows}

    st.markdown("##### 5.1 Estimated Room Dimensions")
    with st.container(key="m7_room_estimates"):
        for column, (name, value) in zip(st.columns(len(estimates)), estimates.items()):
            column.metric(f"Room {name}", value, border=True)
    room_diagram(room_figures.room_result_svg(estimates["Width"], estimates["Length"], estimates["Height"]))
    st.caption("Schematic of the estimated room dimensions, not to scale.", text_alignment="center")

    st.markdown("##### 5.2 Measurement Consistency")
    table = []
    for r in rows:
        c = consistency[r["dimension"].lower()]
        table.append([r["dimension"], f"{c['sd_mm'] / 10:.2f} cm", f"{c['used']} of {c['selected']}"])
    kv_table("Dimension", table, ["Standard deviation", "Frame sets used"])
    st.caption(ROOM_SD_NOTE)

    st.markdown("##### 5.3 Measurement Validation")
    st.write("The estimated dimensions were compared with physical measurements of the room, which were not used to obtain the estimates.")
    kv_table("Dimension", [[r["dimension"], f"{r['estimate_cm']:.2f}", f"{r['reference_cm']:.2f}", f"{r['abs_error_cm']:.2f}",
                            f"{r['abs_percent']:.2f}"] for r in rows],
             ["Estimated (cm)", "Actual (cm)", "Absolute Error (cm)", "Absolute Percentage Error (%)"])

    length = next(r for r in rows if r["dimension"] == "Length")
    with st.container(key="m7_room_conclusion"):
        st.markdown("##### 5.4 Conclusion")
        st.markdown("The experiment successfully estimated the room dimensions using calibrated stereo videos and geometric reconstruction. "
                    f"Width and height had percentage errors below 1%, while length had an error of {length['abs_percent']:.2f}%.")
        st.markdown("The results demonstrate how classical stereo vision can be used to estimate real-world room dimensions from "
                    "overlapping video recordings. Accuracy depends on camera calibration, feature matching and boundary selection.")


def room_results():
    st.html(room_page_css())
    with st.container(key="m7_room_head"):
        with st.container(key="m7_room_title"):
            st.title("My Experiment & Results", anchor=False)
        st.header(Q3_BUTTON, anchor=False)
    with st.container(key="m7_room_body"):
        try:
            results = room_data.load_results()
        except room_data.ResultsUnavailable as error:
            st.error(f"Room measurement results are unavailable. {error} The saved results are read from "
                     "Modules/Module_7/room_measurement_question_3/outputs/room_measurement/.")
            return
        wall_b_data = None
        try:
            wall_b_data = room_data.load_wall_b()
        except room_data.ResultsUnavailable:
            pass
        with st.container(key="m7_room_objective"):
            st.markdown("##### Objective")
            st.write(ROOM_OBJECTIVE)
        with st.container(key="m7_room_sec_1"):
            st.header(f"Step 1: {STEP_TITLES[1]}", anchor=False)
            _room_calibration()
        with st.container(key="m7_room_sec_2"):
            st.header("Step 2: Room Video Acquisition", anchor=False)
            _room_acquisition(results)
        with st.container(key="m7_room_sec_3"):
            st.header("Step 3: Frame Selection and Boundary Annotation", anchor=False)
            _width_height_boundaries()
            _length_boundaries(wall_b_data)
        with st.container(key="m7_room_sec_4"):
            st.header("Step 4: Dimension Estimation", anchor=False)
            _dimension_estimation(results)

        with st.container(key="m7_room_sec_5"):
            st.header("Step 5: Room Measurement Results", anchor=False)
            _room_measurement_results(results)


# ---------------------------------------------------------------- page

BLUE, BLUE_DARK = "#1D5FD1", "#174DA8"   # white text on these is above 6:1
HOME_TITLE = "Module 7"
HOME_SUBTITLE = "Stereo Vision"
Q1_TITLE = "Calibrated Stereo Object Measurement"
Q3_BUTTON = "Room Measurement Using Stereo Videos"
HOME_BUTTON_KEYS = ("m7_open_results", "m7_open_run", "m7_res_q1", "m7_res_q3", "m7_run_q1", "m7_run_q3")


def _buttons(suffix=""):
    return ", ".join(f".st-key-{key}{suffix}" for key in HOME_BUTTON_KEYS)


HOME_CSS = f"""
<style>
.st-key-m7_home_layout {{ gap: 0; padding-top: 0; }}  /* the nav row above already supplies the top space */
.st-key-m7_home_title, .st-key-m7_home_subtitle {{ gap: 0; flex-shrink: 0; }}
.st-key-m7_home_nav {{ flex-shrink: 0; }}
.st-key-m7_home_title [data-testid="stMarkdownContainer"],
.st-key-m7_home_subtitle [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
.st-key-m7_home_subtitle {{ padding-top: 44px; }}
.st-key-m7_home_nav {{ padding-top: 64px; }}
.st-key-m7_home_title h1 {{
    font-size: clamp(2.5rem, 13vw, 80px); font-weight: 800; color: inherit; line-height: 1.1; text-align: center;
    padding: 0; margin: 0; overflow-wrap: anywhere;
}}
.st-key-m7_home_subtitle h2 {{
    font-size: clamp(1.1rem, 4.6vw, 32px); font-weight: 600; color: inherit; opacity: 0.85; line-height: 1.2;
    text-align: center; padding: 0; margin: 0;
}}
@media (min-width: 801px) {{ .st-key-m7_home_subtitle h2 {{ white-space: nowrap; }} }}
.st-key-m7_home_nav {{ flex-direction: row; flex-wrap: wrap; gap: 24px; }}
{_buttons()} {{ flex: 1 1 280px; width: auto; min-width: 0; max-width: 100%; }}
{_buttons(" button")} {{
    width: 100%; height: 110px; min-height: 110px; padding: 0.75rem 1.25rem; border-radius: 12px;
    background-color: {ACCENT}; border: 2px solid {ACCENT}; color: #FFFFFF;
    display: flex; align-items: center; justify-content: center; text-align: center;
}}
{_buttons(" button p")} {{
    font-size: 21px; font-weight: 700; color: #FFFFFF; line-height: 1.3; text-align: center; text-wrap: balance;
}}
{_buttons(" button:hover")} {{ background-color: #A62A31; border-color: #A62A31; color: #FFFFFF; }}
{_buttons(" button:focus-visible")} {{
    outline: 3px solid #FFFFFF; outline-offset: 2px; box-shadow: 0 0 0 6px {ACCENT};
}}
{_buttons(" button:active")} {{ background-color: #8E2229; border-color: #8E2229; }}
@media (prefers-color-scheme: light) {{
    :root:not([data-theme="dark"]) .st-key-m7_home_subtitle h2 {{ color: {LIGHT_TEXT}; opacity: 1; }}
}}
@media (max-width: 640px) {{
    .st-key-m7_home_nav {{ flex-direction: column; flex-wrap: nowrap; gap: 16px; }}
    {_buttons()} {{ flex: 0 0 auto; width: 100%; }}
}}
</style>
"""


# Module 7 homepage and its two selection pages: buttons stacked vertically; the selection buttons have a strong title block, and the
# results buttons a smaller "(Question N)" second line and the first homepage button is blue. Scoped to the m7_home_nav container.
M7_STACK_CSS = f"""
<style>
.st-key-m7_home_nav {{ flex-direction: column; flex-wrap: nowrap; gap: 24px; max-width: 560px; width: 100%; margin: 0 auto; }}
{_buttons()} {{ flex: 0 0 auto; width: 100%; }}
{_buttons(" button p")} {{ font-size: 0.95rem; font-weight: 500; }}
{_buttons(" button p strong")} {{ display: block; font-size: 21px; font-weight: 700; line-height: 1.3; color: #FFFFFF; }}
{_buttons(" button p br")} {{ display: none; }}
.st-key-m7_open_results button p, .st-key-m7_open_run button p {{ font-size: 18px; }}   /* the two homepage buttons only */
.st-key-m7_open_results button {{ background-color: {BLUE}; border-color: {BLUE}; }}
.st-key-m7_open_results button:hover {{ background-color: {BLUE_DARK}; border-color: {BLUE_DARK}; }}
.st-key-m7_open_results button:active {{ background-color: #123F8F; border-color: #123F8F; }}
.st-key-m7_open_results button:focus-visible {{ box-shadow: 0 0 0 6px {BLUE}; }}
@media (max-width: 640px) {{ .st-key-m7_home_nav {{ gap: 16px; }} }}
</style>
"""


# The two selection pages only: the small module label above a smaller title, with Module 6's values (RESULTS_TITLE_CSS and the
# light-theme text color in Pages/app_module6.py).
SELECTION_TITLE_CSS = """
<style>
.st-key-m7_home_label { padding-bottom: 24px; }
.st-key-m7_home_label [data-testid="stMarkdownContainer"] { margin: 0; }
.st-key-m7_home_label p {
    margin: 0; text-align: center; font-size: 0.78rem; font-weight: 600; letter-spacing: 0.18em; opacity: 0.55;
}
.st-key-m7_home_title h1 { font-size: clamp(1.75rem, 7vw, 48px); }
@media (min-width: 801px) { .st-key-m7_home_title h1 { white-space: nowrap; } }
@media (prefers-color-scheme: light) {
    :root:not([data-theme="dark"]) :is(.st-key-m7_home_label p, .st-key-m7_home_title h1) { color: #31333F; opacity: 1; }
}
</style>
"""


# Room Measurement page only: spacing between the heading and the placeholder box (same gap as the landing buttons)
Q3_BODY_CSS = """
<style>
.st-key-m7_q3_body { padding-top: 64px; }
</style>
"""


def landing(title, subtitle, buttons):
    """Centered title, subtitle and stacked navigation buttons, shared by the homepage and the two selection pages.  Without a
    subtitle (the selection pages) the module label is shown above a smaller title."""
    st.markdown(HOME_CSS + M7_STACK_CSS, unsafe_allow_html=True)
    if subtitle is None:
        st.markdown(SELECTION_TITLE_CSS, unsafe_allow_html=True)
    with st.container(key="m7_home_layout"):
        if subtitle is None:
            with st.container(key="m7_home_label"):
                st.markdown("MODULE 7")
        with st.container(key="m7_home_title"):
            st.title(title, anchor=False)
        if subtitle is not None:
            with st.container(key="m7_home_subtitle"):
                st.header(subtitle, anchor=False)
        with st.container(key="m7_home_nav"):
            for target, key, label in buttons:
                st.button(label, key=key, on_click=select_part, args=(target,), width="stretch")


# breadcrumb levels below Home for every view: (label, view); the last is the current page, the one before it is the Back target
_M7, _RESULTS, _RUN = ("Module 7", "home"), ("My Experiments & Results", "my_results"), ("Run Your Own Experiment", "run_own")
_Q1_NAME, _Q3_NAME = "Calibrated Stereo Object Measurement", "Room Measurement Using Stereo Videos"
CRUMBS = {"home": (_M7,),
          "my_results": (_M7, _RESULTS), "run_own": (_M7, _RUN),
          "experiment": (_M7, _RESULTS, (_Q1_NAME, "experiment")),
          "3_results": (_M7, _RESULTS, (_Q3_NAME, "3_results")),
          "1": (_M7, _RUN, (_Q1_NAME, "1")),
          "3_visitor": (_M7, _RUN, (_Q3_NAME, "3_visitor")),
          SETUP_VIEW: (_M7, _RUN, (_Q3_NAME, "3_visitor"), (SETUP_BUTTON, SETUP_VIEW))}


def title_label(title):
    """Button label: the title as a bold block, which carries the title styling in M7_STACK_CSS."""
    return f"**{title}**"


def question_label(title, number):
    """Button label: the title (bold block) and a smaller "(Question N)" line, both inside the one clickable button."""
    return f"{title_label(title)}  \n(Question {number})"


init_state()
view = st.session_state["module7_part"]
if view not in CRUMBS:
    select_part("home")
    view = "home"
nav_row(CRUMBS[view], select_part, view=f"m7:{view}")
if view == "home":
    landing(HOME_TITLE, HOME_SUBTITLE, (("my_results", "m7_open_results", "View My Experiments & Results"),
                                        ("run_own", "m7_open_run", "Run Your Own Experiment")))
elif view == "my_results":
    landing("My Experiments & Results", None, (("experiment", "m7_res_q1", question_label(Q1_TITLE, 1)),
                                               ("3_results", "m7_res_q3", question_label(Q3_BUTTON, 3))))
elif view == "run_own":
    landing("Run Your Own Experiment", None, (("1", "m7_run_q1", title_label(Q1_TITLE)),
                                              ("3_visitor", "m7_run_q3", title_label(Q3_BUTTON))))
elif view == "1":
    part_one()
elif view == "experiment":
    restore_inputs(experiment=True, measurement=False)
    show_experiment()
elif view == "3_visitor":
    room_visitor_choice()
elif view == SETUP_VIEW:
    room_setup_instructions()
elif view == "3_results":
    room_results()
save_inputs()
