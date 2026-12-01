"""Per-wall viewpoint count (2 or 3 stereo viewpoints) -- rules and wording (NO Streamlit import).

* Both measurements may use two or three viewpoints; the count follows wall coverage.  Defaults: two for the room width and height (Wall A), three for the room length (Wall B), as in the
  original experiment.
* Three viewpoints use the three-viewpoint reconstruction.  For the width and height it also reconstructs the height at the two wall ends (right-camera ceiling lines are then required).
"""
from __future__ import annotations

import room_videos as RV

DEFAULT_COUNT = 2                               # Wall A
WALL_DEFAULT_COUNTS = {"A": 2, "B": 3}
VALID_COUNTS = (2, 3)
THREE_VIEW_WALLS = ("A", "B")                  # walls that may use three viewpoints
OPTION_LABEL = {2: "2 viewpoints (4 videos)", 3: "3 viewpoints (6 videos)"}
MEASUREMENT_NAME = {"A": "room width and height measurement", "B": "room length measurement"}      # visitor wording of the internal wall identifiers
VIEWPOINT_GUIDANCE = ("Choose the number of viewpoints based on wall coverage. Use two when overlapping views can capture both ends of the wall. "
                      "Use three when an additional central view is needed to connect them.")
CHANGE_WARNING = ("Changing the number of viewpoints discards the uploaded videos, frame selections, boundaries and result of this measurement. "
                  "The other measurement and the calibration are kept.")
ROLE = {1: "left end", 2: "middle", 3: "right end"}
_HEADINGS = {2: ("Left End of Wall", "Right End of Wall"), 3: ("Left End of Wall", "Center of Wall", "Right End of Wall")}


def upload_heading(viewpoint: int, n_viewpoints: int) -> str:
    return f"Viewpoint {viewpoint} — {_HEADINGS[n_viewpoints][viewpoint - 1]}"


def allowed(wall: str, n: int) -> bool:
    return n == 2 or (n == 3 and wall in THREE_VIEW_WALLS)


def refusal(wall: str, n: int) -> str | None:
    """None when ``n`` viewpoints may be used on ``wall``; otherwise the visitor-safe reason."""
    if n not in VALID_COUNTS:
        return "A wall uses 2 or 3 stereo viewpoints."
    if n == 3 and wall not in THREE_VIEW_WALLS:
        return "Three viewpoints are not available for this measurement."
    return None


def n_videos(n: int) -> int:
    return 2 * n


def count_word(n: int) -> str:
    return RV.COUNT_WORDS[n_videos(n)]
