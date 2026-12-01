"""Module 7: essential application checks and integrity of the saved experimental results.

* The website pages load and show the saved room dimensions.
* The saved results, display images, playback videos and historical annotations are present and consistent with each other.
* The standalone room application starts, offers two or three viewpoints for both measurements and has its worker programs.

Only committed files are read, so the tests run from a fresh clone.  Nothing is recalibrated or reconstructed.

    python -m pytest tests/test_module7_application.py
"""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "Modules" / "Module_7" / "room_measurement_question_3"
VISITOR = MODULE / "visitor_workflow"
sys.path.insert(0, str(MODULE)); sys.path.insert(0, str(MODULE.parent))      # MODULE.parent: shared stereo_measure

from room_measurement import display_data as rd, three_view_wall_b as T  # noqa: E402

PAGE = ROOT / "Pages" / "app_module7.py"
ANNOTATIONS = MODULE / "room_measurement" / "config" / "wall_b_three_viewpoint_annotations.json"
ACCEPTED = rd.RESULTS_DIR / "wall_b_accepted_results.json"


def page(view=None):
    at = AppTest.from_file(str(PAGE), default_timeout=120)
    if view:
        at.session_state["module7_part"] = view
    return at.run()


# ------------------------------------------------------------------ website
@pytest.mark.parametrize("view", [None, "my_results", "run_own", "experiment", "1", "3_results", "3_visitor", "3_setup"])
def test_every_module7_page_loads(view):
    at = page(view)
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]


def test_room_results_page_shows_the_saved_dimensions():
    values = [m.value for m in page("3_results").metric]
    for card in ("287.96 cm", "380.23 cm", "238.02 cm"):          # width, length, height
        assert card in values


# ------------------------------------------------------------------ saved results and experimental evidence
def test_saved_room_results_and_their_comparison_with_the_tape_measurements():
    rows = rd.comparison_rows(rd.load_results(), rd.load_wall_b())
    got = {r["dimension"]: (round(r["estimate_cm"], 2), r["reference_cm"], round(r["abs_percent"], 2)) for r in rows}
    assert got == {"Width": (287.96, 290.0, 0.70), "Length": (380.23, 393.7, 3.42), "Height": (238.02, 240.0, 0.82)}


def test_accepted_length_values_and_calibration_identity():
    data = json.loads(ACCEPTED.read_text())
    assert [(r["frame"], r["length_mm"]) for r in data["accepted_results"]["per_frame_set"]] == [(60, 3790.889), (150, 3811.971), (240, 3803.973)]
    assert data["accepted_results"]["mean_length_mm"] == 3802.278
    assert hashlib.sha256(rd.CALIBRATION_FILE.read_bytes()).hexdigest() == data["calibration"]["sha256"]
    for key in (data["method"]["code"], data["calibration"]["file"]):
        assert (ROOT / key).is_file(), key


def test_historical_length_annotations_are_complete_and_separate_per_frame_set():
    document = json.loads(ANNOTATIONS.read_text())
    T.parse_annotations(document, (2160, 3840))                                     # the reconstruction accepts the document
    lines = document["annotations"]
    assert len(lines) == 21 and all(a["status"] == "done" and len(a["points"]) == 2 for a in lines)
    by_frame = {f: {(a["viewpoint"], a["camera"], a["boundary"]): a["points"] for a in lines if a["frame_index"] == f} for f in (60, 150, 240)}
    assert all(len(v) == 7 for v in by_frame.values()) and by_frame[60].keys() == by_frame[150].keys() == by_frame[240].keys()
    assert all(by_frame[60][k] != by_frame[150][k] != by_frame[240][k] for k in by_frame[60])         # marked separately, not copied


def test_length_boundary_images_show_the_saved_annotations():
    lines = {(int(a["viewpoint"][1]), a["frame_index"], a["camera"]): a["points"]
             for a in json.loads(ANNOTATIONS.read_text())["annotations"] if a["orientation"] == "vertical"}
    assert len(lines) == len(rd.length_boundary_keys())
    for frame, viewpoint, side in rd.length_boundary_keys():
        image = cv2.imread(str(rd.DISPLAY_DIR / rd.length_boundary_name(frame, viewpoint, side))).astype(int)
        a, b = (np.array([(v + 0.5) * 480 / 2160 - 0.5 for v in p]) for p in lines[(viewpoint, frame, side)])
        for t in (0.25, 0.5, 0.75):
            x, y = (a + t * (b - a)).round().astype(int)
            patch = image[y - 1:y + 2, x - 1:x + 2].reshape(-1, 3)
            assert any(r > 180 and r - g > 80 and r - blue > 80 for blue, g, r in patch), (frame, viewpoint, side, t)


def test_display_images_exist_and_match_their_manifest():
    manifest = json.loads((rd.DISPLAY_DIR / "display_manifest.json").read_text())
    for name, size in manifest["bytes"].items():
        assert (rd.DISPLAY_DIR / name).stat().st_size == size and cv2.imread(str(rd.DISPLAY_DIR / name)) is not None, name
    names = list(rd.CALIBRATION_IMAGES.values()) + [rd.length_boundary_name(*k) for k in rd.length_boundary_keys()]
    for name in names:
        assert cv2.imread(str(rd.DISPLAY_DIR / name)) is not None, name
    for side in ("left", "right"):
        assert (MODULE.parent / "object_measurement_question_1" / "display" / f"calibration_sample_{side}_pair_8.jpg").is_file()
        for pair in (1, 2, 3):
            assert (MODULE.parent / "object_measurement_question_1" / "display" / f"pair_{pair}_{side}.jpg").is_file()


def test_all_playback_videos_open_in_portrait():
    videos = [p for p, *_ in rd.video_status()] + [p for p, *_ in rd.wall_b_video_status()]
    assert len(videos) == 10
    for path in videos:
        capture = cv2.VideoCapture(str(path))
        ok, frame = capture.read()
        capture.release()
        assert ok and frame.shape[:2] == (1280, 720), path.name


# ------------------------------------------------------------------ standalone room application
def test_room_application_first_page_offers_both_calibration_paths():
    at = AppTest.from_file(str(VISITOR / "app_f8_integrated.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    labels = " ".join(b.label for b in at.button)
    assert "Calibrate My Cameras" in labels and "Upload Saved Calibration" in labels


def test_two_or_three_viewpoints_for_both_measurements_and_workers_present():
    sys.path.insert(0, str(VISITOR))
    import f8_viewpoints as V
    import f8_visitor_service as S
    assert all(V.allowed(wall, n) for wall in ("A", "B") for n in (2, 3))
    assert V.WALL_DEFAULT_COUNTS == {"A": 2, "B": 3}
    assert S.WALL_A_PROCESSING_ENABLED and S.WALL_B_PROCESSING_ENABLED
    for worker in (VISITOR / "frame_worker.py", VISITOR / "reconstruction_worker.py", VISITOR / "three_view_worker.py",
                   MODULE / "f8_chunk_poc" / "calibration_worker.py", MODULE / "f8_chunk_poc" / "frontend" / "index.html"):
        assert worker.is_file(), worker.name
