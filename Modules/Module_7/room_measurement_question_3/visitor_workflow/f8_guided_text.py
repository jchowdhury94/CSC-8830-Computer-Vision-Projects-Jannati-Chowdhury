"""The visitor-facing instruction text of the six guided calibration sections (plain language; no developer terms)."""
from __future__ import annotations

BASELINE_EXPLANATION = "The stereo baseline is the distance between the optical centers of the two cameras. Measure this distance if possible."
BASELINE_LABEL = "Physical stereo baseline (mm) \u2014 Optional"
BASELINE_NOTE = "Leave at 0 to estimate the baseline during calibration."
CHECKERBOARD_CAPTION = "Example: 9 \u00d7 7 squares produce 8 \u00d7 6 inner corners."
SLOT_NOTE = "Camera assignments are determined by the upload box, not the filename."

# Sections 1.1 to 1.4 show their text directly in the section (1.5 has its own short text in f8_ui_text; 1.6 shows the results themselves).
INSTRUCTIONS = {
    1: (
        "- Mount two cameras side by side on a stable setup with overlapping views.\n"
        "- Keep the left and right camera assignments consistent throughout the experiment.\n"
        "- Maintain the relative positions of the cameras during calibration and room recording. If they change significantly, calibrate again.\n"
        "- Use matching resolutions and orientations. Keep each camera's lens and zoom settings consistent."
    ),
    2: (
        "- Use a flat, rigid, high-contrast checkerboard.\n"
        "- Count the inner corners, not the printed squares.\n"
        "- Measure the side length of one square in millimetres."
    ),
    3: (
        "- Record both cameras simultaneously while keeping the stereo setup stationary.\n"
        "- Move the checkerboard through different positions, angles and distances.\n"
        "- Hold each checkerboard pose still for approximately two seconds.\n"
        "- Keep the whole checkerboard visible in both cameras, including positions near the center and edges of the images.\n"
        "- Avoid motion blur and glare.\n"
        "- Use the same camera settings that will be used for room measurement."
    ),
    4: "Upload the calibration video from each camera into its corresponding upload box.",
}

# ------------------------------------------------------------------ room video acquisition: sections 2.1 to 2.3 (shown directly in each section)
ROOM_PREPARE = (
    "- Use the same left and right cameras used for calibration.\n"
    "- Maintain consistent camera settings and stereo baseline.\n"
    "- Ensure the wall boundaries and floor texture are visible.\n"
    "- Keep the relative camera configuration as consistent as possible.\n"
    "- Keep the room stationary during recording."
)
WALL_CHOICE_GUIDANCE = {
    "A": "Choose a wall to estimate the room's width and height. Use two or three stereo viewpoints depending on how much of the wall can be captured.",
    "B": "Choose an adjacent wall to estimate the room's length. Use two or three stereo viewpoints depending on how much of the wall can be captured.",
}
METHOD_LIMITATION = ("Limitation: Overall room dimensions are estimated for square or rectangular rooms with a uniform ceiling height. Visible wall boundaries, sufficient floor texture, "
                     "and overlapping viewpoints are required.")
HEIGHT_LIMITATION = "Height estimation requires visible upper wall corners in the right-camera recordings at both ends of the wall."
RESULTS_LIMITATION = "Measurements are approximate and may be affected by camera positioning, feature matching, and boundary visibility."
ROOM_DIMENSIONS_CAPTION = "Room width and height are estimated from the first wall, and room length is estimated from an adjacent wall."
_PAIRS = {2: "Record two stereo video pairs (four videos in total).", 3: "Record three stereo video pairs (six videos in total)."}
DIAGRAM_CAPTIONS = {n: f"Rotate the stereo setup at the same location to capture {word} overlapping viewing orientations." for n, word in ((2, "two"), (3, "three"))}
_STILL = "- Keep the cameras stationary during each recording."


def recording_intro(n_viewpoints: int) -> str:
    return _PAIRS[n_viewpoints]


def recording_instructions(n_viewpoints: int, height: bool = False) -> str:
    """The recording bullets of the ACTIVE configuration.  Two viewpoints (either wall) need the wall edge in both cameras and the ceiling edge in the right camera, because the
    two-viewpoint annotation marks those boundaries.  Three viewpoints need the end edges at Viewpoints 1 and 3; with ``height`` (the width and height measurement) also the upper
    corner and ceiling edge in the right camera at those viewpoints."""
    if n_viewpoints == 2:
        return "\n".join((
            "- Viewpoint 1: capture the left end of the wall.",
            "- Viewpoint 2: capture the right end of the wall.",
            "- Maintain overlapping floor features between viewpoints.",
            "- At each viewpoint, capture the corresponding vertical wall edge in both cameras and its upper corner, with the adjoining ceiling edge, in the right camera.",
            _STILL,
            "- Exact video synchronization is not required because frames are selected individually from a stationary scene."))
    return "\n".join((
        "- Viewpoint 1: capture the left end of the wall.",
        "- Viewpoint 2: capture the central portion of the wall.",
        "- Viewpoint 3: capture the right end of the wall.",
        "- Maintain overlapping floor features between Viewpoints 1 and 2, and between Viewpoints 2 and 3.",
        "- At Viewpoints 1 and 3, capture the corresponding vertical wall edge in both cameras."
        + (" In the right camera, also capture the upper wall corner and the adjoining ceiling edge." if height else ""),
        _STILL,
        "- Exact video synchronization is not required because the scene is stationary."))


ROOM_UPLOAD_INSTRUCTION = "Upload each video into its corresponding viewing orientation and camera upload box."
