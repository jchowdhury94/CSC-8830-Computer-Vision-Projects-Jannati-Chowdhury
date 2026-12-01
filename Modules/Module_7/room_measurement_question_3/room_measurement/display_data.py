"""Read-only loader for the saved room measurement results shown on the Module 7 website.

Inputs: the saved JSON results (estimation_result.json, validation.json, wall_b_accepted_results.json), the room-video calibration file and
the committed display images and playback videos.  Output: plain dictionaries and file lists for Pages/app_module7.py.  It performs no
estimation: it imports neither the estimator, OpenCV nor ``validation`` (the one module that holds the physical dimensions), and it never
needs the original recordings.
"""
import json
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = MODULE_DIR / "outputs" / "room_measurement"
DISPLAY_DIR = RESULTS_DIR / "display"
ESTIMATION_FILE, VALIDATION_FILE = "estimation_result.json", "validation.json"
SCHEMA = "csc8830.module7.room_measurement_result.v1"

# (file name, tab, caption) -- the committed images, in display order
IMAGES = (
    ("view1_boundaries_corners.jpg", "corners", "Viewpoint 1: observed edge points, fitted boundary lines and inferred corners."),
    ("view2_boundaries_corners.jpg", "corners", "Viewpoint 2: observed edge points, fitted boundary lines and inferred corners."),
    ("overlapping_views.jpg", "overlap", "The two left-camera views overlap on the floor; green lines are a sample of the matched "
                                         "features used to register Viewpoint 1 into Viewpoint 2."),
)


VIDEO_DIR = RESULTS_DIR / "videos"
CALIBRATION_FILE = MODULE_DIR / "calibration" / "room_video" / "room_video_recipe_a_calibration.json"
# The checkerboard used for the room-video calibration is not stored in the calibration JSON; these are the capture-setup values
# (inner corners cols x rows, square size), the same board settings documented in the Module 7 README.
CHECKERBOARD_INNER_CORNERS = (8, 6)
CHECKERBOARD_SQUARE_MM = 20.0

# (group, file, label): H.264 display copies of the four wall recordings, in display order
VIDEOS = (
    ("view1", "left_air_wall_left.mp4", "iPhone Air (Left Camera)"),
    ("view1", "right_pro_wall_left.mp4", "iPhone 17 Pro Max (Right Camera)"),
    ("view2", "left_air_wall_right.mp4", "iPhone Air (Left Camera)"),
    ("view2", "right_pro_wall_right.mp4", "iPhone 17 Pro Max (Right Camera)"),
)
VIDEO_GROUPS = {"view1": "View 1 \u2014 Left Side of Wall", "view2": "View 2 \u2014 Right Side of Wall"}

# Wall B (room length, three viewpoints).  Playback copies are looked up in the same videos folder; a copy that is not committed is
# simply reported as unavailable.  Viewpoint n shows the left (Air) and right (Pro) recording of viewpoint n.
WALL_B_FILE = "wall_b_accepted_results.json"
WALL_B_SCHEMA = "csc8830.module7.wall_b_accepted_results.v1"
WALL_B_VIDEOS = tuple((n, f"wall_b_viewpoint{n}_{side}.mp4", label) for n in (1, 2, 3)
                      for side, label in (("left_air", "iPhone Air (Left Camera)"), ("right_pro", "iPhone 17 Pro Max (Right Camera)")))
WALL_B_GROUPS = {n: f"Viewpoint {n}" for n in (1, 2, 3)}

# Display images built by tools/make_calibration_and_boundary_images.py (their sources are listed in the manifest).
ASSET_MANIFEST_FILE = "calibration_and_boundary_manifest.json"
CALIBRATION_IMAGES = {side: f"calibration_checkerboard_{side}.jpg" for side in ("left", "right")}
LENGTH_BOUNDARY_FRAMES = (60, 150, 240)         # the three length frame sets
LENGTH_BOUNDARY_VIEWPOINTS = (1, 3)             # the two end viewpoints, whose vertical corner lines give the length


class ResultsUnavailable(Exception):
    """The committed results are missing or unusable; the message is shown to the visitor."""


def _read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ResultsUnavailable(f"Required results file not found: {Path(path).name}") from None
    except (OSError, ValueError) as error:
        raise ResultsUnavailable(f"Results file {Path(path).name} could not be read ({error}).") from None


def load_results(results_dir=RESULTS_DIR):
    """Return the numbers for the page, taken from the two committed JSON files.  Raises ResultsUnavailable otherwise."""
    results_dir = Path(results_dir)
    estimation, validation = _read(results_dir / ESTIMATION_FILE), _read(results_dir / VALIDATION_FILE)
    try:
        if estimation["schema"] != SCHEMA:
            raise ResultsUnavailable(f"{ESTIMATION_FILE} has an unexpected schema ({estimation['schema']!r}).")
        if estimation["ground_truth_used"] is not False:
            raise ResultsUnavailable(f"{ESTIMATION_FILE} does not certify that the estimate was made without ground truth.")
        total = estimation["uncertainty"]["total"]
        dims = {}
        for key in ("width", "height"):
            v = validation[f"{key}_mm"]
            est = estimation["summary"][f"{key}_mm"]
            if abs(v["estimate_mm"] - est) > 1e-6 or abs(total[key]["estimate_mm"] - est) > 1e-6:
                raise ResultsUnavailable(f"{VALIDATION_FILE} and {ESTIMATION_FILE} disagree about the {key} estimate.")
            dims[key] = dict(estimate_mm=est, actual_mm=v["ground_truth_mm"])
        return dict(
            width=dims["width"], height=dims["height"],
            image_size_wh=tuple(estimation["inputs"]["calibration"]["image_size"]),
            pose=dict(baseline_mm=estimation["pose"]["baseline_mm"]),
            n_sets_ok=estimation["summary"]["n_sets_ok"],
            lens_height_check=validation.get("lens_height_check"))
    except KeyError as missing:
        raise ResultsUnavailable(f"Results files are incomplete (missing field {missing}).") from None


def load_wall_b(results_dir=RESULTS_DIR):
    """The accepted Wall B (room length) numbers, read from the tracked ``wall_b_accepted_results.json``.  Consistency of the file
    is checked (mean, tape difference); raises ResultsUnavailable otherwise."""
    data = _read(Path(results_dir) / WALL_B_FILE)
    try:
        if data["schema"] != WALL_B_SCHEMA:
            raise ResultsUnavailable(f"{WALL_B_FILE} has an unexpected schema ({data['schema']!r}).")
        sets = [dict(frame=int(r["frame"]), length_mm=float(r["length_mm"])) for r in data["accepted_results"]["per_frame_set"]]
        mean = float(data["accepted_results"]["mean_length_mm"])
        tape = data["comparison_with_tape_measurement"]
        tape_mm, diff_mm, diff_pct = float(tape["tape_measured_length_mm"]), float(tape["mean_difference_mm"]), float(tape["mean_difference_percent"])
        if len(sets) != 3 or abs(sum(r["length_mm"] for r in sets) / 3 - mean) > 0.01:
            raise ResultsUnavailable(f"{WALL_B_FILE}: the mean does not match the three frame-set lengths.")
        if abs(mean - tape_mm - diff_mm) > 0.01 or abs(diff_mm / tape_mm * 100 - diff_pct) > 0.01:
            raise ResultsUnavailable(f"{WALL_B_FILE}: the tape comparison is inconsistent.")
        return dict(per_frame=sets, mean_mm=mean, tape_mm=tape_mm)
    except (KeyError, ValueError, TypeError) as missing:
        raise ResultsUnavailable(f"{WALL_B_FILE} is incomplete or malformed ({missing}).") from None


def comparison_rows(results, wall_b):
    """Estimate and physical measurement of the three room dimensions (width, length, height), computed from the full-precision saved
    values (``load_results`` for width and height, ``load_wall_b`` for the length).  Lengths in centimetres, percentages in %."""
    sources = (("Width", results["width"]["estimate_mm"], results["width"]["actual_mm"]),
               ("Length", wall_b["mean_mm"], wall_b["tape_mm"]),
               ("Height", results["height"]["estimate_mm"], results["height"]["actual_mm"]))
    return [dict(dimension=name, estimate_cm=estimate / 10, reference_cm=reference / 10, abs_error_cm=abs(estimate - reference) / 10,
                 abs_percent=abs(estimate - reference) / reference * 100) for name, estimate, reference in sources]


def width_height_frame_sets(results_dir=RESULTS_DIR):
    """The saved width and height of every frame set: set number (from 1), frame index of each recording, width and height in
    millimetres (full precision)."""
    estimation = _read(Path(results_dir) / ESTIMATION_FILE)
    try:
        indices, rows = estimation["inputs"]["frame_indices"], estimation["per_set"]
        if len(indices) != len(rows):
            raise ResultsUnavailable(f"{ESTIMATION_FILE}: the frame indices and the per-set results differ in number.")
        return [dict(set=r["frame_set"] + 1, frames=dict(indices[r["frame_set"]]), ok=r["ok"], width_mm=r["width_mm"],
                     height_mm=r["height_mm"]) for r in rows]
    except (KeyError, IndexError, TypeError) as missing:
        raise ResultsUnavailable(f"{ESTIMATION_FILE} is incomplete or malformed ({missing}).") from None


def repeated_frames(width_height):
    """[(recording, frame index, [set numbers])] for every frame used by more than one width/height frame set."""
    uses = {}
    for r in width_height:
        for key, index in r["frames"].items():
            uses.setdefault((key, index), []).append(r["set"])
    return sorted((key, index, sets) for (key, index), sets in uses.items() if len(sets) > 1)


def load_frame_sets(results_dir=RESULTS_DIR):
    """The saved measurement of every frame set: ``width_height`` (see ``width_height_frame_sets``) and ``length`` (frame index,
    length in millimetres)."""
    return dict(width_height=width_height_frame_sets(results_dir), length=load_wall_b(results_dir)["per_frame"])


def _sample_sd(values):
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5


def measurement_consistency(frame_sets):
    """Descriptive consistency of each dimension over its saved frame sets: the sample standard deviation (mm) and the number of
    sets used.  It is not an uncertainty or an accuracy.  ``repeated_frames`` lists the (recording, frame) pairs shared by more
    than one width/height set, which are therefore not independent.  The length value is derived here; it is not a saved number."""
    width_height, length = frame_sets["width_height"], frame_sets["length"]
    used = [r for r in width_height if r["ok"]]
    rows = {name: dict(sd_mm=_sample_sd([r[f"{name}_mm"] for r in used]), used=len(used), selected=len(width_height))
            for name in ("width", "height")}
    rows["length"] = dict(sd_mm=_sample_sd([r["length_mm"] for r in length]), used=len(length), selected=len(length))
    return dict(rows, repeated_frames=[(key, index) for key, index, _ in repeated_frames(width_height)])


def length_boundary_keys():
    """(frame, viewpoint, camera) of every length boundary image, in display order."""
    return [(f, v, side) for f in LENGTH_BOUNDARY_FRAMES for v in LENGTH_BOUNDARY_VIEWPOINTS for side in ("left", "right")]


def length_boundary_name(frame, viewpoint, side):
    return f"length_boundaries_frame{frame}_viewpoint{viewpoint}_{side}.jpg"


def wall_b_video_status(video_dir=VIDEO_DIR):
    """[(path, viewpoint, label, exists)] for the Wall B playback copies (none are required)."""
    video_dir = Path(video_dir)
    return [(video_dir / name, n, label, (video_dir / name).is_file()) for n, name, label in WALL_B_VIDEOS]


def image_status(display_dir=DISPLAY_DIR):
    """[(path, tab, caption, exists)] for the committed display images."""
    display_dir = Path(display_dir)
    return [(display_dir / name, tab, caption, (display_dir / name).is_file()) for name, tab, caption in IMAGES]


def video_status(video_dir=VIDEO_DIR):
    """[(path, group, label, exists)] for the committed display videos."""
    video_dir = Path(video_dir)
    return [(video_dir / name, group, label, (video_dir / name).is_file()) for group, name, label in VIDEOS]


def load_calibration(path=CALIBRATION_FILE):
    """Intrinsics, distortion, fit quality and rig facts from the room-video calibration JSON.  Of the separate stereo calibration
    pass only the reprojection error and the estimated baseline are returned; its rotation and translation are not, because they are
    not the pose used for the wall videos.  ``baseline_mm`` is the physical baseline used for reconstruction."""
    data = _read(path)
    try:
        side = {}
        for key in ("left", "right"):
            block = data[key]
            k1, k2, p1, p2, k3 = block["distortion_k1_k2_p1_p2_k3"]
            side[key] = dict(camera=block["camera"], K=block["K"], distortion=dict(k1=k1, k2=k2, p1=p1, p2=p2, k3=k3))
        width, height = data["image_size_wh"]
        quality, sets = data["provenance"]["fit_quality_px"], data["provenance"]["pooled_corner_sets"]
        return dict(left=side["left"], right=side["right"], width=width, height=height, baseline_mm=data["physical_baseline_mm"],
                    estimated_baseline_mm=data["legacy_extrinsics_NOT_USED"]["calibrated_baseline_mm"],
                    rms_px=dict(left=quality["rms_left"], right=quality["rms_right"], stereo=quality["rms_stereo"]),
                    corner_sets=dict(left=sets["mono_left"], right=sets["mono_right"], stereo=sets["stereo_pairs"]),
                    pattern=CHECKERBOARD_INNER_CORNERS, square_mm=CHECKERBOARD_SQUARE_MM, name=data["name"])
    except (KeyError, ValueError, TypeError) as missing:
        raise ResultsUnavailable(f"Calibration file {Path(path).name} is incomplete ({missing}).") from None
