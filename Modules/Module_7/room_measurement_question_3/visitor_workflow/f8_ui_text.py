"""visitor-facing wording, labels and icons for the integrated visitor app (DATA + pure functions: no Streamlit import, no mathematics).

Everything here is presentation.  Internal identifiers (``AL_corner`` ...), schema fields and backend codes are never changed; this module only maps them to words.
"""
from __future__ import annotations

import re

# ------------------------------------------------------------------ icons (Material symbols; they take the text colour of the theme, unlike colour emoji)
ICON = {"ok": ":green[:material/check_circle:]", "warn": ":orange[:material/warning:]", "bad": ":red[:material/cancel:]", "todo": ":gray[:material/radio_button_unchecked:]",
        "wait": ":blue[:material/hourglass_top:]", "edit": ":orange[:material/edit:]", "check": ":blue[:material/search:]"}


def line(kind: str, text: str) -> str:
    return f"{ICON[kind]} {text}"


# ------------------------------------------------------------------ boundary labels (M2)
_VIEW = {"AL": (1, "left"), "PL": (1, "right"), "AR": (2, "left"), "PR": (2, "right")}      # = room_frames.VIEW_KEY inverted; kept here so this module has no imports
_LINE_KIND = {"corner": "Wall corner", "ceilF": "Ceiling boundary"}
LINE_HELP = {"corner": "Wall corner: the tall vertical edge where two walls meet.", "ceilF": "Ceiling boundary: the edge where the front wall meets the ceiling."}


# The instruction shown immediately above the image, chosen by the ACTIVE boundary (data only; orientation is explained, never enforced -- no snapping)
BOUNDARY_GUIDE = {
    "corner": dict(orientation="vertical", heading="Select the VERTICAL wall corner",
                   body="Click two points along the same wall corner: one near the top and one near the bottom.", note=None),
    "ceilF": dict(orientation="horizontal", heading="Select the HORIZONTAL ceiling boundary",
                  body="Click two points along the edge where the wall meets the ceiling: one toward the left and one toward the right.",
                  note="The ceiling edge may look slightly slanted because of perspective. Follow the actual visible boundary instead of forcing a perfectly horizontal line."),
}


def boundary_guide(name: str) -> dict:
    """'PL_ceilF' (or just 'ceilF') -> the guide of its type.  Raises KeyError for an unknown boundary type."""
    kind = name.split("_", 1)[1] if "_" in name else name
    return BOUNDARY_GUIDE[kind]


def boundary_parts(name: str) -> tuple:
    """'PL_ceilF' -> (viewpoint 1|2, 'left'|'right', 'ceilF')."""
    vk, kind = name.split("_", 1)
    vp, cam = _VIEW[vk]
    return vp, cam, kind


def boundary_label(name: str) -> str:
    """'PL_ceilF' -> 'Viewpoint 1 · Right camera · Ceiling boundary' (the internal identifier is not shown)."""
    vp, cam, kind = boundary_parts(name)
    return f"Viewpoint {vp} · {cam.title()} camera · {_LINE_KIND[kind]}"


def boundary_row_label(name: str) -> str:
    """The same, shorter, for a grid row."""
    vp, cam, kind = boundary_parts(name)
    return f"Viewpoint {vp} · {cam.title()} · {_LINE_KIND[kind]}"


# ------------------------------------------------------------------ calibration file kinds (L6)
KIND_TEXT = {"f8_job": "New calibration from your videos", "f8_recovered": "Saved result found with your recovery code", "f8_file": "Calibration result you saved earlier",
             "contract_file": "Calibration numbers you saved earlier", "phase1_file": "Loaded saved stereo calibration"}

# ------------------------------------------------------------------ baseline provenance (M7)
BASELINE_TEXT = {"measured": "measured by you", "calibrated": "estimated from the calibration", "file": "stored in the calibration file", "entered": "entered by you"}


def baseline_phrase(source) -> str:
    return BASELINE_TEXT.get(source, "source not recorded")


def baseline_line(mm, source) -> str:
    """'Baseline 226 mm (estimated from the calibration)'.  Only 'measured' is called measured; an estimate is never labelled as a physical measurement."""
    return f"Baseline {mm:g} mm ({baseline_phrase(source)})"


# ------------------------------------------------------------------ retention (M4): derived from the real limits so the text cannot drift from the backend
def _minutes(seconds) -> str:
    m = max(1, round(float(seconds) / 60.0))
    return f"{m} minute" + ("" if m == 1 else "s")


def _hours_or_minutes(seconds) -> str:
    s = float(seconds)
    if s >= 5400:
        h = round(s / 3600.0)
        return f"{h} hour" + ("" if h == 1 else "s")
    return _minutes(s)


def retention_lines(limits) -> tuple:
    """What really happens to an uploaded video (``chunk_store.Limits``: idle_timeout_s, complete_retention_s, job_max_s).  No permanence and no instant deletion is claimed."""
    return (
        "Your videos are linked to **this browser session only**; nobody else using the app can see or use them.",
        f"They are stored **temporarily** on the server. A finished upload is removed after about **{_minutes(limits.complete_retention_s)}** without activity in this session, "
        f"and in any case after at most about {_hours_or_minutes(limits.job_max_s)}. An unfinished upload is dropped after about {_minutes(limits.idle_timeout_s)} without progress.",
        "If a video has expired you will be asked to upload it again; your other work is kept where it still applies.",
        "**Start over** and **Lock this session** delete your uploads straight away. Closing the page does not delete them at once: they expire as described above.",
    )


def retention_short(limits) -> str:
    return (f"Uploads are temporary and tied to this session: a finished upload expires after about {_minutes(limits.complete_retention_s)} without activity "
            f"(an unfinished one after about {_minutes(limits.idle_timeout_s)} without progress).")


# ------------------------------------------------------------------ physical baseline (saved-calibration page)
IMPORT_INTRO = "Upload an existing stereo video calibration file to begin room measurement."
BASELINE_FIELD_LABEL = "Physical Stereo Baseline (mm) — Optional"
BASELINE_FIELD_GUIDANCE = "Leave at 0 to use the baseline stored in the calibration file. Enter a measured baseline if supported by your calibration file."


def calibration_file_limits(max_mb) -> str:
    return f"Supported format: JSON · Maximum file size: {max_mb:g} MB"


def result_baseline_phrase(kind, source, entered=False) -> str:
    """Where the baseline on the results page really comes from.  ``entered``: typed on the upload page for this review."""
    if (source == "measured" and kind == "f8_file" and not entered) or (source == "file" and kind == "phase1_file"):
        return "stored measured baseline"
    return baseline_phrase(source)


def calibration_requirements(*, min_s: float, max_s: float, max_frames: int, fps_difference: float) -> tuple:
    """(parameter, requirement) rows of the checks enforced on the two calibration recordings (pure: every number is passed in from the object that enforces it)."""
    return (("Recordings", "One left and one right video"), ("Duration", f"{min_s:g}\u2013{max_s:g} seconds per video"), ("Maximum frames", f"{max_frames:,} per video"),
            ("Resolution", "Matching left and right resolution"), ("Frame rate difference", f"Within {fps_difference:g} fps"))


# ------------------------------------------------------------------ section 1.5: before, during and after a calibration
CALIBRATE_INTRO = "Review your settings and start stereo calibration to estimate the intrinsic and extrinsic parameters of your cameras."
CALIBRATE_ACKNOWLEDGE = ("I understand calibration can take a long time. The application's temporary copies of both videos are deleted after the result is saved; "
                         "my original files are not changed.")
CALIBRATE_PROCESSING = "Processing your calibration videos to estimate the intrinsic and extrinsic camera parameters."
CALIBRATE_KEEP_OPEN = "Calibration may take time for high-resolution videos. Keep this page open while processing."
CALIBRATE_DONE = "Stereo calibration completed successfully."
RECOVERY_CODE_NOTE = "Copy and keep this recovery code private. If the page reloads or disconnects, use it under Recover Previous Calibration."


def progress_text(fraction: float) -> str:
    """The worker's own stage-weighted fraction as text (not a prediction of the remaining time)."""
    return f"**Calibration progress: {int(fraction * 100)}%**"
# the stages the runner and its worker really report (``CalibrationJobRunner.status()['stage']``)
CALIBRATION_STAGES = {"validate": "Checking the two videos", "start": "Starting the calibration process", "import": "Loading the calibration software",
                      "verify": "Verifying the uploaded videos", "detect_left": "Detecting checkerboard corners in the left video",
                      "detect_right": "Detecting checkerboard corners in the right video",
                      "solve": "Pairing checkerboard views and estimating the camera parameters", "assess": "Checking the calibration quality",
                      "done": "Preparing the results", "finish": "Preparing the results"}
_BEFORE_PROGRESS = ("validate", "start", "import", "verify")          # no measured fraction yet


def calibration_time_notice(timeout_s: float) -> str:
    return ("Calibration can take a considerable amount of time, depending on recording length, resolution and available system resources. "
            f"Processing is stopped if it runs longer than {_hours_or_minutes(timeout_s)}. This is the maximum permitted time, not an estimate of how long it will take.")


def elapsed_clock(seconds: float) -> str:
    s = int(max(seconds, 0))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


def calibration_progress(status: dict, cancelling: bool = False) -> tuple:
    """-> (title, stage text, fraction or None) from ``CalibrationJobRunner.status()``.  A fraction is returned only once the worker reports measured progress."""
    state, stage = status.get("state"), str(status.get("stage"))
    if cancelling:
        return "Cancelling calibration...", "Waiting for the calibration process to stop.", None
    if state == "cleaning":
        return "Finishing calibration...", "Saving the result", None
    if state in ("idle", "starting", "validating") or stage in ("validate", "start"):
        return "Starting calibration...", CALIBRATION_STAGES.get(stage, "Preparing the calibration"), None
    fraction = None if stage in _BEFORE_PROGRESS else min(max(float(status.get("fraction") or 0.0), 0.0), 0.99)
    return "Calibration in progress", CALIBRATION_STAGES.get(stage, "Processing"), fraction


_OUTCOMES = {
    "cancelled": ("Calibration cancelled.", "Start the calibration again when you are ready."),
    "timeout": ("The calibration reached its time limit and was stopped.", "Close other demanding programs, or record shorter calibration videos, then try again."),
    "memory_limit": ("The calibration reached its memory limit and was stopped.",
                     "Close other large programs and try again. The limit can be raised by starting the application with "
                     "`python run_local.py --calibration-memory-mb <MB>` if the computer has enough free memory."),
    "rejected": ("The calibration was not started.", "Resolve the problem described below, then try again."),
    "worker_crashed": ("The calibration process stopped unexpectedly.", "Close other large programs and try again. If it stops again, check that both videos play correctly."),
    "lease_expired": ("The calibration lost access to the uploaded videos and was stopped.", "Try again; upload the videos again if you are asked to."),
}


def calibration_outcome(outcome):
    """-> (headline, what to do) for a job that ended without computing a calibration; None for 'completed' / 'failed', which have their own quality report."""
    return _OUTCOMES.get(outcome)


def uploads_after_calibration(stored: bool, retention_s: float) -> str:
    if stored:
        return f"Both uploaded videos are still stored for up to about {_minutes(retention_s)}, so you can retry without uploading them again."
    return "The uploaded copies are no longer stored. Upload both videos again before the next attempt. Your original files are not changed."


def calibration_upload_limits(*, per_file_mb: float, total_mb: float) -> str:
    return (f"**Supported formats:** {CALIBRATION_FORMATS}  \n**Upload limits:** up to {per_file_mb:,.0f} MB per file \u00b7 {total_mb:,.0f} MB total calibration upload storage")


def calibration_upload_error(ack: dict, limits) -> str:
    """The visitor's message for a refused calibration upload (``ack``: the server's answer).  Storage refusals say what was actually detected; every other
    refusal keeps the server's own message."""
    code, reason = ack.get("error"), ack.get("reason")
    if code in ("insufficient_disk", "disk_full"):
        return "There is not enough available disk space for these videos. Free some disk space and try again."
    if code == "disk_limit" and reason == "active_job":
        return ("Another calibration is currently using temporary video storage. Finish or cancel that calibration before uploading additional videos. "
                "To check or cancel it here, enter its recovery code under “Recover Previous Calibration”, then press Retry.")
    if code == "disk_limit" and reason == "other_uploads":
        return ("Temporary calibration storage is currently full. Reset an unfinished calibration or allow previous uploads to expire before trying again. "
                f"Unused uploads expire after about {_minutes(limits.complete_retention_s)} without activity (about {_minutes(limits.retry_retention_s)} after a failed or "
                "cancelled calibration).")
    if code == "disk_limit" and reason == "too_large":
        return (f"These two videos do not fit in the {limits.max_disk_bytes / (1024 * 1024):,.0f} MB of temporary calibration storage. Choose shorter recordings, "
                "or use Reset Calibration to remove videos already uploaded here.")
    return str(ack.get("message") or code)


def calibration_retention(limits) -> tuple:
    """-> (note, further details) for the two calibration videos, from the real limits (``chunk_store.Limits``)."""
    return (f"Uploaded videos are temporary and may expire after approximately {_minutes(limits.complete_retention_s)} of inactivity.",
            f"An unfinished upload is dropped after about {_minutes(limits.idle_timeout_s)} without progress. A finished upload that no calibration is using is kept for at most "
            f"about {_hours_or_minutes(limits.job_max_s)}. An expired video must be uploaded again.")


# ------------------------------------------------------------------ accepted video containers
# The containers ``video_check.sniff_container`` accepts (by file CONTENT, never by extension), listed by their usual file types.  A test pins this wording to that function.
CALIBRATION_FORMATS = "MP4, M4V, MOV, MKV, WebM, AVI"


# ------------------------------------------------------------------ room video acquisition (sections 2.2 and 2.3): numbers are passed in from the objects that enforce them
ROOM_READY = "All room videos are ready."
ROOM_RETENTION_NOTE = "Uploaded videos are stored temporarily and may expire after inactivity."


def accepted_calibration_line(baseline_mm: float, image_wh) -> str:
    return f"Calibration accepted \u00b7 Baseline: {round(float(baseline_mm), 2):g} mm \u00b7 Resolution: {image_wh[0]} \u00d7 {image_wh[1]} px"


def calibration_advisory(level, concerns) -> str | None:
    """A concise advisory for an accepted calibration that carries concerns or is only questionable; None otherwise (a file without a recorded assessment raises none by itself)."""
    notes = []
    for c in concerns:
        known = next((text for key, text, _ in _CONCERNS if key in str(c).lower()), None)
        note = known or concern_evidence(c)
        if note not in notes:
            notes.append(note)
    if not notes and level != "QUESTIONABLE":
        return None
    return " ".join(["**Calibration advisory:**", *(notes or ["The calibration is usable, with limitations."]), AFFECTS])


def room_requirements(*, n_viewpoints: int, min_s: float, max_s: float, min_fps: float, max_fps: float, image_wh) -> tuple:
    """(parameter, requirement) rows of the room recordings."""
    w, h = image_wh
    shape = "portrait" if h > w else "landscape" if w > h else "square"
    return (("Stereo video pairs", f"{n_viewpoints}"), ("Total videos", f"{2 * n_viewpoints}"), ("Duration", f"{min_s:g}\u2013{max_s:g} seconds per video"),
            ("Frame rate", f"{min_fps:g}\u2013{max_fps:g} fps"), ("Resolution and orientation", f"Match the accepted calibration: {w} \u00d7 {h} px, {shape}"))


def room_upload_limits(*, per_file_mb: float, total_mb: float) -> str:
    return (f"**Supported formats:** {CALIBRATION_FORMATS}  \n**Upload limits:** up to {per_file_mb:,.0f} MB per video \u00b7 "
            f"{total_mb:,.0f} MB shared room-video upload storage")


def room_upload_error(ack: dict) -> str:
    """The server's own message for a refused room upload, with a next step when temporary storage is the reason."""
    message = str(ack.get("message") or ack.get("error"))
    if ack.get("error") in ("disk_limit", "disk_full", "insufficient_disk"):
        message += " To free space, remove a room video you no longer need, or wait for unused uploads to expire."
    return message


# ------------------------------------------------------------------ calibration results (section 1.6 and the review pages)
NOT_AVAILABLE = "Not available"
RMS_NOTE = "RMS represents the calibration reprojection error in pixels."
ACKNOWLEDGE_LIMITATIONS = "I understand the calibration limitations."
ACKNOWLEDGE_REVIEWED = "I have reviewed the calibration results."
VALIDATED_HEADING = "Saved Calibration Validated"
VALIDATED_EXPLANATION = "The calibration parameters passed the required compatibility checks. A separate quality assessment was not recorded in this file."
ORIGINAL_BASELINE_NOTE = "The original estimated baseline is shown for reference. Room measurement uses the baseline indicated above."
POSE_NOTE = "The relative camera rotation and translation are estimated from corresponding features in the stereo room imagery. The stereo baseline provides the metric scale."


def pose_note(*, shown: bool, retained: bool) -> str:
    """How room measurement obtains R and T.  ``shown``: stored values are listed above.  ``retained``: the file keeps original-fit values that are not listed."""
    if shown:
        return "The stored rotation and translation values are shown for reference; room measurement does not use them. " + POSE_NOTE
    if retained:
        return POSE_NOTE + " The original rotation and translation retained in this file are not used."
    return POSE_NOTE


ACCEPT_LABEL = "Accept Calibration & Continue"
DOWNLOAD_LABEL = "Download Calibration (JSON)"
GENERAL_ADVICE = "Improved checkerboard visibility, stable camera positioning and synchronized recordings may improve calibration quality."
QUALITY_HEADING = {"GOOD": "Calibration Passed the Quality Checks", "QUESTIONABLE": "Usable Calibration with Limitations", "NOT_ASSESSED": "Calibration Quality Not Assessed",
                   "FAILED": "Calibration Cannot Be Used", "INVALID": "Calibration Cannot Be Used"}
GOOD_EXPLANATION = "The existing quality checks raised no concerns. This does not guarantee measurement accuracy."
NOT_ASSESSED_EXPLANATION = "This file has no quality information, so how good the calibration is could not be judged. Only its numbers were checked, and they are valid."
AFFECTS = "This may affect the accuracy of subsequent room measurements."
# (substring of a concern the calibration checks emit, short explanation, advisory recommendation or None).  The checks and their thresholds live in the calibration code.
_CONCERNS = (
    ("single-camera reprojection rms", "A camera's reprojection error exceeds the recommended guideline.", "Sharp footage of a flat, rigid checkerboard in varied positions may reduce reprojection error."),
    ("fits much worse", "Some checkerboard observations fit noticeably worse than the others.", "Holding the checkerboard still and fully visible during each pose may reduce poorly fitting observations."),
    ("did not appear in enough regions", "The checkerboard covered only part of the image.", "Moving the checkerboard through the center, edges and corners of both views may improve coverage."),
    ("tilted by", "Few views show the checkerboard tilted.", "Including poses tilted toward and away from the cameras may help."),
    ("same distance", "The checkerboard stayed at about the same distance.", "Including near and far checkerboard poses may help."),
    ("valid pairs were used", "Only a small number of checkerboard poses could be used.", "A recording with more still, fully visible checkerboard poses may help."),
    ("board poses were discarded", "Many checkerboard poses could not be matched between the two cameras.", "Keeping the whole checkerboard clearly visible to both cameras at once may help."),
    ("timing could not be verified", "The timing between the two videos could not be verified.", "Starting both recordings together and holding each pose still may help synchronization."),
    ("baseline you measured", "The measured baseline differs from the estimated baseline; the measured value is used.", "Checking the distance between the two lens centers may help."),
    ("of the board distance", "The baseline is small compared with the checkerboard distance.", None),
    ("principal point", "A camera's estimated image center is unusual.", "Calibrating with the same camera settings used for the room videos may help."),
    ("fx/fy", "A camera's estimated pixel shape is unusual.", "Calibrating with the same camera settings used for the room videos may help."),
)
_ERROR_KEYS = (("stereo reprojection rms", "stereo reprojection"), ("median epipolar distance", "epipolar"))
_OUTLIER = re.compile(r"^Pair (\S+) fits much worse than the others \(stereo error ([\d.]+) px vs median ([\d.]+) px\)")


def quality_explanation(concerns) -> str:
    """One short paragraph naming the detected concerns ('' when there are none).  Poorly fitting observations are left to the recommendations when the overall errors are already named."""
    low = [str(c).lower() for c in concerns]
    errors = [words for key, words in _ERROR_KEYS if any(key in c for c in low)]
    out = []
    if len(errors) == 2:
        out.append("The stereo reprojection and epipolar errors exceed the recommended guidelines.")
    elif errors:
        out.append(f"The {errors[0]} error exceeds the recommended guideline.")
    unknown = False
    for c in low:
        if any(key in c for key, _ in _ERROR_KEYS):
            continue
        known = next(((key, text) for key, text, _ in _CONCERNS if key in c), None)
        if known is None:
            unknown = True
        elif not (errors and known[0] == "fits much worse") and known[1] not in out:
            out.append(known[1])
    if unknown:
        out.append("The calibration checks reported further notes, listed in the recommendations below.")
    return " ".join([*out, AFFECTS]) if out else ""


def concern_evidence(concern: str) -> str:
    """A concern as listed with the recommendations: the same numbers, without wording about photographs (these recordings are videos)."""
    m = _OUTLIER.match(str(concern))
    if m:
        return f"Checkerboard observation {m[1]} fits much worse than the others (stereo error {m[2]} px, median {m[3]} px)."
    return str(concern)


def recommendations(concerns) -> tuple:
    out = []
    for c in concerns:
        low = str(c).lower()
        advice = next((a for key, _, a in _CONCERNS if key in low), None)
        if advice and advice not in out:
            out.append(advice)
    return (*out, GENERAL_ADVICE)


def synchronization_note(facts: dict):
    """A cautious note when the stored timing offset sits at the edge of the stored search range; None otherwise, or when the result lacks any of these values."""
    offset, fps, search = facts.get("offset_frames"), facts.get("fps"), facts.get("offset_search_s")
    if offset is None or not fps or not search or fps[0] <= 0 or abs(offset) < round(search * fps[0]):
        return None
    return (f"The estimated timing offset between the two videos ({abs(offset):g} frames, about {abs(offset) / fps[0]:.1f} s) is at the limit of the \u00b1{search:g} s search range. "
            "The actual offset may lie outside that range. This is a possible source of uncertainty, not a confirmed cause of any error.")


def distortion_note(facts: dict):
    """Which distortion coefficients were estimated, only as far as the stored values show it."""
    words = {"radial2": "k1 and k2 were estimated; p1, p2 and k3 were fixed at zero", "radial3": "k1, k2 and k3 were estimated; p1 and p2 were fixed at zero",
             "full": "all five coefficients were estimated"}
    left, right = words.get(facts.get("model_left")), words.get(facts.get("model_right"))
    if left and right:
        return f"The coefficients {left}." if left == right else f"Left camera: {left}. Right camera: {right}."
    d = (facts.get("D1"), facts.get("D2"))
    if all(d) and all(v[2] == 0 and v[3] == 0 for v in d):
        return "p1 and p2 are zero in this file."
    return None


# ------------------------------------------------------------------ progress (L5)
def progress_for(step: str, base: dict, *, measurement_complete: bool = False) -> tuple:
    """-> (fraction, label).  100 % is reached only once a measurement was actually accepted; reaching the measurement page is not completion."""
    frac, label = base[step]
    if step == "measure":
        return (1.0, "Measurement complete") if measurement_complete else (min(frac, 0.95), label)
    return min(frac, 0.95), label


# ------------------------------------------------------------------ failure recovery (H3): typed codes -> workflow steps, never the displayed text
STEP_LABEL = {"home": "Go to the calibration", "room": "Go to the room videos", "frames": "Go to frame selection and boundaries"}
# Codes whose advice involves NEW recordings.  The primary action is the room-video step; frame selection is offered when the advice also allows choosing other frames.
_RE_RECORD = {"FEATURE_MATCHING_FAILED": ("room",), "FRAME_SIZE_MISMATCH": ("room",), "CALIBRATION_VIDEO_SIZE_MISMATCH": ("room",), "JOB_TOO_LARGE": ("room",),
              "UPLOAD_EXPIRED": ("room",), "VIDEO_HASH_MISMATCH": ("room",),
              "POSE_JOINT_NOT_CONVERGED": ("frames", "room"), "NO_USABLE_FRAME_SETS": ("frames", "room"), "POSE_JOINT_SCALE_ABOVE_LIMIT": ("room", "home"),
              "INPUT_IMAGE_SIZE_MISMATCH": ("home", "frames"), "INPUT_INVALID_CALIBRATION": ("home", "frames"), "LINE_RETARGET_FAILED": ("home", "frames"),
              "BASELINE_CHANGED_UNLABELLED": ("home", "frames")}

_RE_RECORD.update({c: ("frames", "room") for c in ("THREE_VIEW_INSUFFICIENT_EVIDENCE", "THREE_VIEW_HEIGHT_UNAVAILABLE","REG_FEW_INLIERS", "REG_INLIER_FRACTION", "REG_RMS", "REG_COLLINEAR", "REG_PAIRS", "FLOOR_ANGLE")})      # three-viewpoint Wall B

# Frames are selected automatically, so wherever the advice is to record again the room videos are offered as well as the boundaries.
for _c in ("TOO_FEW_USABLE_SETS", "INPUT_MALFORMED_FRAME_SET", "POSE_DEGENERATE_UNRECOVERABLE", "DATASET_BUILD_FAILED", "POSE_SOLVER_EXCEPTION", "POSE_NON_FINITE", "TRIANGULATION_FAILED",
           "FLOOR_PLANE_FAILED", "REGISTRATION_FAILED", "WALL_RECONSTRUCTION_FAILED", "GEOMETRY_FAILED", "WIDTH_UNAVAILABLE", "HEIGHT_UNAVAILABLE", "width_not_finite", "width_not_positive",
           "height_not_finite", "height_not_positive", "POSE_DEGENERATE", "POSE_RESIDUAL", "POSE_INLIERS", "POSE_DEPTH", "POSE_FEW_MATCHES", "RECONSTRUCTION_FAILED"):
    _RE_RECORD.setdefault(_c, ("frames", "room"))


def recovery_steps(code, primary) -> list:
    """The ordered workflow steps offered for a failure code.  ``primary`` is the existing typed routing (f8_result_view.step_for_code) used when the code has no explicit entry."""
    code = str(code)
    if code in _RE_RECORD:
        return list(_RE_RECORD[code])
    return [primary] if primary else []


# Elements of the previous run that are not drawn again are marked stale by Streamlit and would stay dimmed until the run ends.
HIDE_STALE_CSS = """<style>
.stMainBlockContainer [data-testid="stElementContainer"][data-stale="true"] { display: none; }
.stMainBlockContainer [data-testid="stLayoutWrapper"]:has([data-stale="true"]):not(:has([data-stale="false"])) { display: none; }
</style>"""
