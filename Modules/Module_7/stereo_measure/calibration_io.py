"""Save and reload a Question 1 stereo calibration as a small, validated NPZ file.

    export_calibration(cal, ...)  -> bytes   calibration dict -> NPZ file contents (nothing is written to disk here)
    load_calibration(data)        -> dict    NPZ bytes -> the same model structure calibrate_stereo() returns, or CalibrationFileError

The loader never unpickles anything (``allow_pickle=False``), inspects the zip container before reading it, accepts only known
fields, requires each to have the expected dtype kind, shape and range, and checks the geometry for self-consistency: the stored
baseline must equal |T|, and the stored E and F must agree with K, R and T. Passing validation proves the file is well-formed and
self-consistent, NOT that it is authentic or that the calibration is accurate: the loaded dict is marked
``authenticity_verified=False``.

Standard layout (the Model B file layout, see calibration.standard_fields; scalars are 0-d arrays; lengths in mm):
    K_left, K_right       f8 (3,3) intrinsic matrices (pixels)
    D_left, D_right       f8 (1,5) k1, k2, p1, p2, k3
    R                     f8 (3,3) right-from-left rotation (X_R = R X_L + T)
    T                     f8 (3,1) right-from-left translation (mm)
    E, F                  f8 (3,3) essential and fundamental matrices
    rms, rms_left, rms_right       f8 stereo and single-camera reprojection RMS (pixels)
    baseline_mm           f8       |T|
    image_size            i8 (2,)  (width, height) of the left camera, and of the right unless image_size_right is present
    flags                 i8       OpenCV single-camera flags = distortion model of the left camera, and of the right unless
                                   flags_right is present (136 radial2: k1, k2; 8 radial3: adds k3; 0 full)
    pairs                 i8 (n,)  numbers of the stereo pairs used

Optional fields, written only when the information exists (and, for the first two, only when the cameras differ):
    image_size_right, flags_right
    pattern i8 (2,) and square_mm f8       checkerboard inner corners (columns, rows) and square size
    pairs_uploaded        int
    epipolar_px, rectification_px, board_square_scale  f8 (3,) mean, median, max
    board_distance_mm     f8 (2,)  nearest and farthest board distance seen during calibration
    cv_models str (k,), cv_rms_left/right f8 (k,)      held-out RMS per distortion model (-1 = failed)
    warnings_json, camera_json, created_utc, software  str

Files downloaded from earlier versions of the app (marked by ``format_version`` = 1 and ``kind``) can still be loaded; they are
translated to the layout above and pass through the same checks. They are never written any more.
"""
import io
import json
import zipfile
from datetime import datetime

import numpy as np

from .calibration import standard_fields
from .user_calibration import DISTORTION_MODELS, MIN_VALID_PAIRS

SOFTWARE = "csc8830-module7-stereo-calibration/2"
MAX_FILE_BYTES = 1_000_000
MAX_MEMBER_BYTES = 256 * 1024
MAX_UNCOMPRESSED_BYTES = 2 * 1024 * 1024
MAX_MEMBERS = 64
MAX_IMAGE_SIDE = 20_000
MAX_JSON_CHARS = 20_000
MAX_WARNINGS = 50
ROT_TOL = 1e-6
EPIPOLAR_TOL = 1e-6              # stored E and F against K, R, T (both normalised to unit length)
UNAVAILABLE = -1.0
MODEL_FOR_FLAGS = {int(flags): name for name, flags in DISTORTION_MODELS.items()}
# field -> (dtype kinds allowed, required shape; None = one-dimensional list)
SPEC = {
    "K_left": ("f", (3, 3)), "D_left": ("f", (1, 5)), "K_right": ("f", (3, 3)), "D_right": ("f", (1, 5)), "R": ("f", (3, 3)),
    "T": ("f", (3, 1)), "E": ("f", (3, 3)), "F": ("f", (3, 3)), "rms": ("f", ()), "baseline_mm": ("f", ()), "rms_left": ("f", ()),
    "rms_right": ("f", ()), "image_size": ("iu", (2,)), "flags": ("iu", ()), "pairs": ("iu", None),
}
OPTIONAL_SPEC = {
    "image_size_right": ("iu", (2,)), "flags_right": ("iu", ()), "pattern": ("iu", (2,)), "square_mm": ("f", ()),
    "pairs_uploaded": ("iu", ()), "epipolar_px": ("f", (3,)), "rectification_px": ("f", (3,)), "board_square_scale": ("f", (3,)),
    "board_distance_mm": ("f", (2,)), "cv_models": ("U", None), "cv_rms_left": ("f", None), "cv_rms_right": ("f", None),
    "warnings_json": ("U", ()), "camera_json": ("U", ()), "created_utc": ("U", ()), "software": ("U", ()),
}
OPTIONAL_GROUPS = (("pattern", "square_mm"), ("cv_models", "cv_rms_left", "cv_rms_right"))   # all present or all absent
# Earlier app downloads (format version 1, load only): every field required.
FORMAT_VERSION = 1
KIND = "stereo_calibration"
LEGACY_SPEC = {
    "format_version": ("iu", ()), "kind": ("U", ()), "K_left": ("f", (3, 3)), "K_right": ("f", (3, 3)),
    "D_left": ("f", (5,)), "D_right": ("f", (5,)), "R": ("f", (3, 3)), "T": ("f", (3,)),
    "image_size_left": ("iu", (2,)), "image_size_right": ("iu", (2,)), "pattern": ("iu", (2,)), "square_mm": ("f", ()),
    "pairs_uploaded": ("iu", ()), "pairs_valid": ("iu", ()), "pair_ids": ("iu", None),
    "rms_left": ("f", ()), "rms_right": ("f", ()), "rms_stereo": ("f", ()), "baseline_mm": ("f", ()),
    "epipolar_px": ("f", (3,)), "rectification_px": ("f", (3,)), "board_square_scale": ("f", (3,)),
    "board_distance_mm": ("f", (2,)),
    "distortion_model_left": ("U", ()), "distortion_model_right": ("U", ()),
    "cv_models": ("U", None), "cv_rms_left": ("f", None), "cv_rms_right": ("f", None),
    "warnings_json": ("U", ()), "camera_json": ("U", ()), "created_utc": ("U", ()), "software": ("U", ()),
}


class CalibrationFileError(ValueError):
    """The calibration file is malformed, unsupported, inconsistent or unsafe to load."""


def _fail(message):
    raise CalibrationFileError(message)


# ---------------------------------------------------------------- validation (shared by export and import)

def _scalar(f, key):
    return f[key].item()


def _string(f, key, limit):
    s = _scalar(f, key)
    if len(s) > limit:
        _fail(f"Field '{key}' is too long ({len(s)} characters; limit {limit}).")
    return s


def _finite(f, key):
    a = f[key]
    if a.dtype.kind == "f" and not np.isfinite(a).all():
        _fail(f"Field '{key}' contains NaN or infinite values.")
    return a


def _stats(a):
    a = np.asarray(a, np.float64)
    return None if a[0] == UNAVAILABLE else dict(mean=float(a[0]), median=float(a[1]), max=float(a[2]))


def _parse_json(text, what):
    if len(text) > MAX_JSON_CHARS:
        _fail(f"'{what}' is too large.")
    try:
        return json.loads(text)
    except ValueError as error:
        _fail(f"'{what}' is not valid JSON ({error}).")


def _check_fields(f, required, optional=None):
    """Structure: known field names, required fields, dtype kinds, shapes, finiteness. `f` maps field -> ndarray."""
    spec = {**required, **(optional or {})}
    unknown = sorted(set(f) - set(spec))
    if unknown:
        _fail(f"Unknown field(s) in calibration file: {', '.join(unknown[:5])}.")
    missing = sorted(set(required) - set(f))
    if missing:
        _fail(f"Calibration file is missing required field(s): {', '.join(missing)}.")
    for key, a in f.items():
        kinds, shape = spec[key]
        if not isinstance(a, np.ndarray) or a.dtype.kind not in kinds:
            _fail(f"Field '{key}' has the wrong data type ({getattr(a, 'dtype', type(a))}).")
        if shape is not None and a.shape != shape:
            _fail(f"Field '{key}' has shape {a.shape}; expected {shape}.")
        if shape is None and a.ndim != 1:
            _fail(f"Field '{key}' must be a one-dimensional list.")
        if a.size > 10_000:
            _fail(f"Field '{key}' is unreasonably large.")
        _finite(f, key)


def _from_legacy(f):
    """Check a format-version-1 file and translate it to the standard fields (E and F, which it never stored, are derived)."""
    if "format_version" in f and f["format_version"].shape == () and f["format_version"].dtype.kind in "iu" \
            and _scalar(f, "format_version") != FORMAT_VERSION:
        _fail(f"Unsupported calibration format version {_scalar(f, 'format_version')}.")
    _check_fields(f, LEGACY_SPEC)
    if _scalar(f, "kind") != KIND:
        _fail(f"This is not a stereo calibration file (type '{_string(f, 'kind', 60)}').")
    flags = {}
    for tag in ("left", "right"):
        name = _string(f, f"distortion_model_{tag}", 20)
        if name not in DISTORTION_MODELS:
            _fail(f"Unsupported {tag} distortion model '{name}' (supported: {', '.join(DISTORTION_MODELS)}).")
        flags[tag] = int(DISTORTION_MODELS[name])
    ids = f["pair_ids"]
    if int(f["pairs_valid"]) != len(ids):
        _fail("The pair counts are inconsistent (the number of valid pairs does not match the pair list).")
    K1, K2 = f["K_left"].astype(np.float64), f["K_right"].astype(np.float64)
    R, T = f["R"].astype(np.float64), f["T"].astype(np.float64)
    E = _skew(T) @ R
    try:
        F = np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)
    except np.linalg.LinAlgError:
        _fail("An intrinsic matrix is singular (zero focal length).")
    norm = np.linalg.norm(F)
    out = {k: f[k] for k in set(f) & (set(SPEC) | set(OPTIONAL_SPEC))}
    out.update(D_left=f["D_left"].reshape(1, 5), D_right=f["D_right"].reshape(1, 5), T=f["T"].reshape(3, 1), E=E,
               F=F / norm if norm > 0 else F, rms=f["rms_stereo"], image_size=f["image_size_left"], pairs=ids,
               flags=np.array(flags["left"]), flags_right=np.array(flags["right"]))
    return out


def _skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def _same_up_to_scale(a, b, signed):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if not (na > 0 and nb > 0):
        return False
    a, b = a / na, b / nb
    difference = np.abs(a - b).max()
    if not signed:
        difference = min(difference, np.abs(a + b).max())
    return bool(difference <= EPIPOLAR_TOL)


def validate_fields(f):
    """Validate a dict of arrays and build the model. Returns (model, load_warnings). Raises CalibrationFileError."""
    if "format_version" in f or "kind" in f:
        f = _from_legacy(f)
    _check_fields(f, SPEC, OPTIONAL_SPEC)
    for group in OPTIONAL_GROUPS:
        present = [key for key in group if key in f]
        if present and len(present) != len(group):
            _fail(f"Calibration file is missing required field(s): {', '.join(k for k in group if k not in f)}.")
    load_warnings = []

    sizes = {}
    for tag, key in (("left", "image_size"), ("right", "image_size_right" if "image_size_right" in f else "image_size")):
        w, h = (int(v) for v in f[key])
        if not (16 <= w <= MAX_IMAGE_SIDE and 16 <= h <= MAX_IMAGE_SIDE):
            _fail(f"The {tag} image size {w} x {h} is outside the supported range (16 to {MAX_IMAGE_SIDE} px per side).")
        sizes[tag] = (w, h)

    Ks, Ds, names, flags = {}, {}, {}, {}
    for tag, key in (("left", "flags"), ("right", "flags_right" if "flags_right" in f else "flags")):
        K, D = f[f"K_{tag}"].astype(np.float64), f[f"D_{tag}"].astype(np.float64)
        if not (K[0, 0] > 0 and K[1, 1] > 0):
            _fail(f"The {tag} camera has a non-positive focal length.")
        if np.abs([K[1, 0], K[2, 0], K[2, 1]]).max() != 0 or abs(K[2, 2] - 1) > 1e-9:
            _fail(f"The {tag} intrinsic matrix is not of the form [[fx, s, cx], [0, fy, cy], [0, 0, 1]].")
        if abs(K[0, 1]) > 0.05 * K[0, 0]:
            _fail(f"The {tag} intrinsic matrix has an implausible skew ({K[0, 1]:.3g}).")
        if np.abs(D).max() > 100:
            _fail(f"The {tag} distortion coefficients are implausibly large.")
        flags[tag] = int(f[key])
        if flags[tag] not in MODEL_FOR_FLAGS:
            _fail(f"Unsupported {tag} distortion flags {flags[tag]} (supported: "
                  f"{', '.join(f'{v} = {n}' for v, n in MODEL_FOR_FLAGS.items())}).")
        names[tag] = MODEL_FOR_FLAGS[flags[tag]]
        k1, k2, p1, p2, k3 = D.ravel()
        if (names[tag] == "radial2" and (k3 != 0 or p1 != 0 or p2 != 0)) or (names[tag] == "radial3" and (p1 != 0 or p2 != 0)):
            _fail(f"The {tag} distortion coefficients do not match the declared '{names[tag]}' model.")
        w, h = sizes[tag]
        if not (0 <= K[0, 2] <= w and 0 <= K[1, 2] <= h):
            load_warnings.append(f"The {tag} principal point ({K[0, 2]:.0f}, {K[1, 2]:.0f}) lies outside the {w} x {h} image.")
        Ks[tag], Ds[tag] = K, D

    R, T = f["R"].astype(np.float64), f["T"].astype(np.float64)
    if not np.allclose(R @ R.T, np.eye(3), atol=ROT_TOL):
        _fail("The stereo rotation matrix R is not orthogonal.")
    if abs(np.linalg.det(R) - 1) > ROT_TOL:
        _fail(f"The stereo rotation matrix R has determinant {np.linalg.det(R):.6f}; a rotation needs +1.")
    norm_t = float(np.linalg.norm(T))
    if not 1e-6 < norm_t <= 1e6:
        _fail("The stereo translation T is zero or implausibly large, so the baseline is invalid.")
    baseline = float(f["baseline_mm"])
    if abs(baseline - norm_t) > 1e-6 * max(1.0, norm_t):
        _fail(f"The stored baseline ({baseline:.6f} mm) disagrees with the translation vector ({norm_t:.6f} mm).")

    E, F = f["E"].astype(np.float64), f["F"].astype(np.float64)
    expected_E = _skew(T.ravel()) @ R
    if not _same_up_to_scale(E, expected_E, signed=True) or abs(np.linalg.norm(E) / np.linalg.norm(expected_E) - 1) > EPIPOLAR_TOL:
        _fail("The essential matrix E disagrees with the stored rotation and translation.")
    # F is defined up to scale; in normalised camera coordinates (K_right^T F K_left) it must be proportional to E
    if not _same_up_to_scale(Ks["right"].T @ F @ Ks["left"], expected_E, signed=False):
        _fail("The fundamental matrix F disagrees with the camera matrices, rotation and translation.")

    pattern = square = None
    if "pattern" in f:
        cols, rows = (int(v) for v in f["pattern"])
        if not (3 <= cols <= 100 and 3 <= rows <= 100):
            _fail(f"The checkerboard size {cols} x {rows} is outside the supported range (3 to 100 inner corners).")
        square = float(f["square_mm"])
        if not 0 < square <= 10_000:
            _fail("The checkerboard square size must be positive (and at most 10 m).")
        pattern = (cols, rows)

    ids = f["pairs"].astype(np.int64)
    valid = len(ids)
    uploaded = int(f["pairs_uploaded"]) if "pairs_uploaded" in f else None
    if not 1 <= valid <= 1000 or len(set(ids.tolist())) != valid or (ids < 1).any() \
            or (uploaded is not None and not valid <= uploaded <= 1000):
        _fail("The pair counts are inconsistent (valid pairs must be 1 or more, distinct, and no more than the uploaded pairs).")
    if valid < MIN_VALID_PAIRS:
        load_warnings.append(f"This calibration used only {valid} valid pairs (fewer than the recommended minimum of {MIN_VALID_PAIRS}).")

    for key in ("rms_left", "rms_right", "rms"):
        if not 0 <= float(f[key]) < 1000:
            _fail(f"Field '{key}' must be a reprojection error between 0 and 1000 pixels.")
    stats = {}
    for key in ("epipolar_px", "rectification_px", "board_square_scale"):
        a = f[key].astype(np.float64) if key in f else np.full(3, UNAVAILABLE)
        if not (a[0] == UNAVAILABLE and (a == UNAVAILABLE).all()) and not ((a >= 0).all() and a[2] >= a[1] >= 0):
            _fail(f"Field '{key}' must hold non-negative mean/median/max values (or -1 if unavailable).")
        stats[key] = _stats(a)
    board = {}
    if "board_distance_mm" in f:
        dist = f["board_distance_mm"].astype(np.float64)
        if not (0 < dist[0] <= dist[1] <= 1e7):
            _fail("The board distance range is invalid.")
        board = dict(distance_mm=dict(min=float(dist[0]), max=float(dist[1])))

    cv_table = dict(left=[], right=[])
    if "cv_models" in f:
        cv_models = [str(m) for m in f["cv_models"]]
        k = len(cv_models)
        if k not in (0, len(DISTORTION_MODELS)) or any(m not in DISTORTION_MODELS for m in cv_models) or len(set(cv_models)) != k:
            _fail("The distortion-model cross-validation table is malformed.")
        for key in ("cv_rms_left", "cv_rms_right"):
            a = f[key]
            if len(a) != k or ((a < 0) & (a != UNAVAILABLE)).any():
                _fail(f"Field '{key}' is malformed.")
        if k and any(names[t] not in cv_models for t in names):
            _fail("The selected distortion model is missing from the cross-validation table.")
        cv_table = {tag: [dict(model=m, cv_rms=float("inf") if v == UNAVAILABLE else float(v), chosen=m == names[tag])
                          for m, v in zip(cv_models, f[f"cv_rms_{tag}"])] for tag in ("left", "right")}

    extra = {}          # only what the file really records; nothing is filled in for absent information
    warns = None
    if "warnings_json" in f:
        warns = _parse_json(_string(f, "warnings_json", MAX_JSON_CHARS), "warnings_json")
        if not isinstance(warns, list) or len(warns) > MAX_WARNINGS or not all(
                isinstance(w, dict) and set(w) == {"code", "message", "heuristic"} and isinstance(w["code"], str) and len(w["code"]) <= 60
                and isinstance(w["message"], str) and len(w["message"]) <= 1000 and isinstance(w["heuristic"], bool) for w in warns):
            _fail("The stored calibration warnings are malformed.")
    camera = {}
    if "camera_json" in f:
        camera = _parse_json(_string(f, "camera_json", MAX_JSON_CHARS), "camera_json")
        ok_value = lambda v: v is None or isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) or isinstance(v, str) and len(v) <= 200
        if not (isinstance(camera, dict) and set(camera) <= {"left", "right"} and all(
                isinstance(c, dict) and len(c) <= 20 and all(isinstance(key, str) and len(key) <= 60 and ok_value(v) for key, v in c.items())
                for c in camera.values())):
            _fail("The stored camera information is malformed.")
    if "created_utc" in f:
        extra["created_utc"] = _string(f, "created_utc", 40)
        try:
            datetime.fromisoformat(extra["created_utc"])
        except ValueError:
            _fail("The creation timestamp is not a valid ISO 8601 date.")
    if "software" in f:
        extra["software"] = _string(f, "software", 100)
    if pattern is not None:
        extra.update(pattern=pattern, square_mm=square)
    if uploaded is not None:
        extra["pairs_uploaded"] = uploaded

    model = dict(
        K1=Ks["left"], D1=Ds["left"], K2=Ks["right"], D2=Ds["right"], R=R, T=T, E=E, F=F,
        stereo_rms=float(f["rms"]), rms_left=float(f["rms_left"]), rms_right=float(f["rms_right"]), baseline_mm=baseline,
        image_size=sizes["left"], flags=flags["left"], pairs=[int(v) for v in ids],
        valid=True, errors=[], warnings=None if warns is None else [dict(w) for w in warns], load_warnings=load_warnings,
        metrics=dict(rms_left=float(f["rms_left"]), rms_right=float(f["rms_right"]), rms_stereo=float(f["rms"]),
                     baseline_mm=baseline, baseline_direction=(T.ravel() / norm_t).tolist(), epipolar_px=stats["epipolar_px"],
                     rectification_vertical_px=stats["rectification_px"], board_square_scale=stats["board_square_scale"]),
        per_pair=[], distortion_left=names["left"], distortion_right=names["right"], distortion_cv=cv_table, board=board,
        image_size_left=sizes["left"], image_size_right=sizes["right"], pairs_valid=valid, camera=camera,
        source="loaded_file", authenticity_verified=False, **extra)
    return model, load_warnings


# ---------------------------------------------------------------- export

def _metric_array(stats):
    return np.array([UNAVAILABLE] * 3) if stats is None else np.array([stats["mean"], stats["median"], stats["max"]], np.float64)


def _clean_info(info):
    out = {}
    for tag in ("left", "right"):
        d = (info or {}).get(tag)
        if isinstance(d, dict):
            out[tag] = {str(k)[:60]: (v if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) else
                                      str(v)[:200] if isinstance(v, str) else None) for k, v in list(d.items())[:20]}
    return out


def calibration_fields(cal, pairs_uploaded=None, camera_info=None, created=None):
    """The dict of arrays that export_calibration writes (validated by the same rules the loader applies)."""
    if not cal.get("valid", False):
        raise ValueError("Only a valid calibration can be exported.")
    try:
        left, right = cal.get("distortion_left"), cal.get("distortion_right")
        f = standard_fields(dict(cal, image_size=cal.get("image_size_left", cal.get("image_size"))),
                            cal["flags"] if left is None else DISTORTION_MODELS[left])
        # extra fields: only where the standard ones cannot hold the information ...
        size_right = cal.get("image_size_right")
        if size_right is not None and tuple(size_right) != tuple(f["image_size"].tolist()):
            f["image_size_right"] = np.array(size_right, np.int64)
        if right is not None and right != left:
            f["flags_right"] = np.array(int(DISTORTION_MODELS[right]), np.int64)
        # ... and optional information, only when this calibration actually has it
        if cal.get("pattern") is not None:
            f.update(pattern=np.array(cal["pattern"], np.int64), square_mm=np.array(float(cal["square_mm"])))
        uploaded = cal.get("pairs_uploaded") if pairs_uploaded is None else pairs_uploaded
        if uploaded is not None:
            f["pairs_uploaded"] = np.array(int(uploaded))
        metrics = cal.get("metrics") or {}
        for key, name in (("epipolar_px", "epipolar_px"), ("rectification_px", "rectification_vertical_px"),
                          ("board_square_scale", "board_square_scale")):
            if metrics.get(name) is not None:
                f[key] = _metric_array(metrics[name])
        distance = (cal.get("board") or {}).get("distance_mm")
        if distance:
            f["board_distance_mm"] = np.array([distance["min"], distance["max"]], np.float64)
        table = cal.get("distortion_cv") or {}
        if table.get("left"):
            f["cv_models"] = np.array([t["model"] for t in table["left"]], dtype="U20")
            for tag in ("left", "right"):
                f[f"cv_rms_{tag}"] = np.array([t["cv_rms"] if np.isfinite(t["cv_rms"]) else UNAVAILABLE for t in table[tag]],
                                              np.float64)
        if cal.get("warnings") is not None:
            f["warnings_json"] = np.array(json.dumps([dict(code=w["code"], message=w["message"], heuristic=bool(w["heuristic"]))
                                                      for w in cal["warnings"]]))
        camera = _clean_info(camera_info)
        if camera:
            f["camera_json"] = np.array(json.dumps(camera))
        created = created or cal.get("created_utc")
        if created:
            f.update(created_utc=np.array(created), software=np.array(cal.get("software", SOFTWARE)))
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"The calibration is missing information required for export ({error!r}).") from error
    validate_fields(f)                                         # never write a file this loader would reject
    return f


def export_calibration(cal, pairs_uploaded=None, camera_info=None, created=None):
    """calibrate_stereo() (or load_calibration()) result -> NPZ file contents as bytes. float64 values are stored exactly.

    pairs_uploaded: how many pairs the user uploaded (optional). camera_info: optional {"left": {...}, "right": {...}} of
    EXIF-style strings/numbers. Information the calibration does not have is left out. No photographs or thumbnails are included.
    """
    fields = calibration_fields(cal, pairs_uploaded, camera_info, created)
    buf = io.BytesIO()
    np.savez(buf, **fields)
    data = buf.getvalue()
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("The calibration file would exceed the size limit.")
    return data


# ---------------------------------------------------------------- import

def _read_archive(data):
    if not isinstance(data, (bytes, bytearray)):
        data = data.read() if hasattr(data, "read") else bytes(data)
    if not data:
        _fail("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        _fail(f"The file is {len(data) / 1e6:.1f} MB; calibration files are under {MAX_FILE_BYTES / 1e6:.0f} MB.")
    if not zipfile.is_zipfile(io.BytesIO(data)):
        _fail("This is not an NPZ calibration file (not a valid archive).")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            infos = z.infolist()
            if not infos or len(infos) > MAX_MEMBERS:
                _fail("The archive has an unexpected number of entries.")
            total = 0
            for info in infos:
                name = info.filename
                if not name.endswith(".npy") or "/" in name or "\\" in name or ".." in name or name.startswith("."):
                    _fail(f"The archive contains an unexpected entry ('{name[:40]}'); only plain .npy arrays are allowed.")
                if info.file_size > MAX_MEMBER_BYTES:
                    _fail(f"Archive entry '{name[:40]}' is too large when unpacked.")
                total += info.file_size
            if total > MAX_UNCOMPRESSED_BYTES:
                _fail("The archive is too large when unpacked.")
            if z.testzip() is not None:
                _fail("The archive is corrupted.")
    except zipfile.BadZipFile as error:
        raise CalibrationFileError("The archive is corrupted.") from error
    fields = {}
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            for key in npz.files:
                fields[key] = npz[key]
    except CalibrationFileError:
        raise
    except Exception as error:                      # object arrays, truncated members, bad headers, ...
        raise CalibrationFileError(f"The calibration arrays could not be read safely ({type(error).__name__}).") from error
    return fields


def load_calibration(data):
    """NPZ bytes (or a file-like object) -> calibration model dict. Raises CalibrationFileError for anything unsafe or invalid.

    The result has the structure of calibrate_stereo() plus source='loaded_file', authenticity_verified=False and
    load_warnings, and can be passed straight to stereo_measure.live.measure_points().
    """
    try:
        model, _ = validate_fields(_read_archive(data))
    except CalibrationFileError:
        raise
    except Exception as error:                      # defensive: never let a malformed file surface as a crash
        raise CalibrationFileError(f"The calibration file could not be validated ({type(error).__name__}: {error}).") from error
    return model
