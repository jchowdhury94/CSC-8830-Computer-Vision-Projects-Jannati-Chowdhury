"""Static schematic figures of the calibration sections (SVG text only: no Streamlit, no files, no measurements).  Each has its own white background, so it reads in any theme."""

import math

ACCENT = "#C9363E"
INK = "#22262E"


def _text(x, y, label, anchor="middle", weight="400", size=14, color=INK):
    return f"<text x='{x}' y='{y}' text-anchor='{anchor}' font-family='sans-serif' font-size='{size}' font-weight='{weight}' fill='{color}'>{label}</text>"


def _camera(x):
    """A camera seen from above, centred on ``x``: body, lens facing the scene and the lens centre that represents the optical centre."""
    return (f"<rect x='{x - 44}' y='140' width='88' height='36' rx='7' fill='{INK}'/>"
            f"<rect x='{x - 10}' y='176' width='20' height='10' fill='#6B7280'/>"
            f"<circle cx='{x}' cy='132' r='15' fill='#4B5563' stroke='{INK}' stroke-width='2'/>")


# Top view of the stereo setup: the double-headed arrow runs from one optical centre (lens centre) to the other.
BASELINE_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='440' height='240' viewBox='0 0 440 240'>"
    "<rect width='440' height='240' rx='10' fill='#FFFFFF'/>"
    + _text(220, 22, "Top view: both cameras face the scene", size=13)
    + f"<polygon points='120,132 40,36 240,36' fill='{ACCENT}' fill-opacity='0.08'/>"
    + f"<polygon points='320,132 200,36 400,36' fill='{ACCENT}' fill-opacity='0.08'/>"
    + _text(220, 52, "overlapping views", size=12, color="#4B5563")
    + "<rect x='52' y='186' width='336' height='12' rx='4' fill='#6B7280'/>"
    + _camera(120) + _camera(320)
    + f"<path d='M126 132H314' stroke='{ACCENT}' stroke-width='2.5' fill='none'/>"
    + f"<path d='M122 132l13 -6v12zM318 132l-13 -6v12z' fill='{ACCENT}'/>"
    + f"<circle cx='120' cy='132' r='3.5' fill='#FFFFFF'/><circle cx='320' cy='132' r='3.5' fill='#FFFFFF'/>"
    + _text(220, 121, "Stereo baseline", weight="700", color=ACCENT)
    + _text(120, 222, "Left camera") + _text(320, 222, "Right camera") + _text(220, 216, "Stable rig", size=12, color="#4B5563")
    + "</svg>")

# The checkerboard example of the Question 1 page, reproduced here (9 x 7 squares, 8 x 6 inner corners) with a 20 mm square dimensioned.
CHECKERBOARD_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='400' height='350' viewBox='0 0 400 350'>"
    "<rect width='400' height='350' rx='10' fill='#FFFFFF'/>"
    + "".join(f"<rect x='{20 + 40 * c}' y='{20 + 40 * r}' width='40' height='40' fill='{INK}'/>"
              for r in range(7) for c in range(9) if (r + c) % 2 == 0)
    + f"<rect x='20' y='20' width='360' height='280' fill='none' stroke='{INK}' stroke-width='1.5'/>"
    + "".join(f"<circle cx='{60 + 40 * c}' cy='{60 + 40 * r}' r='5' fill='{ACCENT}' stroke='#FFFFFF' stroke-width='1.5'/>"
              for r in range(6) for c in range(8))
    + f"<path d='M20 312H60M20 306V318M60 306V318' stroke='{ACCENT}' stroke-width='2' fill='none'/>"
    + _text(72, 317, "20 mm: side of one square", anchor="start")
    + f"<circle cx='25' cy='334' r='5' fill='{ACCENT}'/>"
    + _text(38, 339, "inner corner", anchor="start")
    + "</svg>")


# ------------------------------------------------------------------ room recording: top view of one stereo setup turned toward different portions of a wall
_SETUP_XY = (260, 260)          # the one fixed location (pivot) of the stereo setup
_WALL_Y = 60
_BLUE, _GREEN = "#2563EB", "#2E7D4F"


def _wedge(heading, half, color):
    """The viewing region of one orientation: from the setup to the wall (``heading``: degrees from straight ahead, negative = left) with its dashed viewing direction."""
    x, y = _SETUP_XY
    at = lambda a: x + (y - _WALL_Y) * math.tan(math.radians(a))          # noqa: E731
    return (f"<polygon points='{x},{y} {at(heading - half):.1f},{_WALL_Y} {at(heading + half):.1f},{_WALL_Y}' fill='{color}' fill-opacity='0.13' stroke='{color}' stroke-opacity='0.55'/>"
            f"<path d='M{x} {y}L{at(heading):.1f} {_WALL_Y + 4}' stroke='{color}' stroke-width='1.5' stroke-dasharray='5 4' fill='none'/>")


def _rig(heading, color):
    """The stereo setup turned to ``heading``: one bar carrying the left and right camera, lenses toward the viewing direction."""
    x, y = _SETUP_XY
    cams = "".join(f"<rect x='{cx - 12}' y='{y - 8}' width='24' height='16' rx='3' fill='{color}'/><rect x='{cx - 5}' y='{y - 14}' width='10' height='6' fill='{color}'/>" for cx in (x - 55, x + 55))
    return f"<g transform='rotate({heading} {x} {y})'><path d='M{x - 55} {y}H{x + 55}' stroke='{color}' stroke-width='4' fill='none'/>{cams}</g>"


def _viewpoint_svg(views, half, overlaps, label_radius):
    """``views``: (heading, colour) per viewpoint, left to right.  ``overlaps``: x positions of the shared regions at the wall."""
    x, y = _SETUP_XY
    at = lambda h: (round(x + label_radius * math.sin(math.radians(h))), round(y - label_radius * math.cos(math.radians(h))))          # noqa: E731
    labels = "".join(f"<rect x='{at(h)[0] - 42}' y='{at(h)[1] - 14}' width='84' height='19' rx='4' fill='#FFFFFF'/>" + _text(*at(h), f"Viewpoint {n}", weight="700", size=13, color=c)
                     for n, (h, c) in enumerate(views, 1))
    return ("<svg xmlns='http://www.w3.org/2000/svg' width='520' height='360' viewBox='0 0 520 360'>"
            "<rect width='520' height='360' rx='10' fill='#FFFFFF'/>"
            + _text(260, 24, "Top view", size=13)
            + "".join(_wedge(h, half, c) for h, c in views)
            + f"<path d='M70 {_WALL_Y}H450' stroke='{INK}' stroke-width='6' fill='none'/><path d='M70 {_WALL_Y - 9}V{_WALL_Y + 9}M450 {_WALL_Y - 9}V{_WALL_Y + 9}' stroke='{INK}' stroke-width='3' fill='none'/>"
            + _text(260, 46, "Wall", weight="700") + _text(70, 42, "Left end", size=13) + _text(450, 42, "Right end", size=13)
            + "".join(_text(ox, 82, "overlap", size=11, color="#4B5563") for ox in overlaps)
            + "".join(_rig(h, c) for h, c in views) + labels
            + f"<circle cx='{x}' cy='{y}' r='5' fill='#FFFFFF' stroke='{INK}' stroke-width='2'/>"
            + f"<path d='M228 308Q260 326 292 308' stroke='{INK}' stroke-width='1.8' fill='none'/><path d='M223 305l12 1l-6 9.5zM297 305l-12 1l6 9.5z' fill='{INK}'/>"
            + _text(260, 333, "Rotate in place", size=12, color="#4B5563")
            + _text(260, 352, "One fixed location: two cameras on the same stereo setup", size=13)
            + "</svg>")


def _dim_arrow(x1, y1, x2, y2, color):
    """A dimension line with an arrowhead at both ends (heads drawn as paths, like the baseline figure)."""
    dx, dy = x2 - x1, y2 - y1; n = math.hypot(dx, dy); ux, uy = dx / n, dy / n; px, py = -uy, ux
    head = lambda x, y, s: f"M{x:.1f} {y:.1f}l{s * 11 * ux + 5 * px:.1f} {s * 11 * uy + 5 * py:.1f}l{-10 * px:.1f} {-10 * py:.1f}z"          # noqa: E731
    return (f"<path d='M{x1 + 4 * ux:.1f} {y1 + 4 * uy:.1f}L{x2 - 4 * ux:.1f} {y2 - 4 * uy:.1f}' stroke='{color}' stroke-width='2.5' fill='none'/>"
            f"<path d='{head(x1, y1, 1)}{head(x2, y2, -1)}' fill='{color}'/>")


# ------------------------------------------------------------------ which room dimensions each wall gives (conceptual; no real sizes)
ROOM_DIMENSIONS_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='440' height='290' viewBox='0 0 440 290'>"
    "<rect width='440' height='290' rx='10' fill='#FFFFFF'/>"
    + "<polygon points='90,210 290,210 390,270 190,270' fill='#E5E7EB' stroke='#9CA3AF'/>"                                                   # floor
    + f"<polygon points='90,70 290,70 290,210 90,210' fill='{ACCENT}' fill-opacity='0.14' stroke='{ACCENT}' stroke-width='2'/>"               # first wall
    + f"<polygon points='290,70 390,130 390,270 290,210' fill='{_BLUE}' fill-opacity='0.14' stroke='{_BLUE}' stroke-width='2'/>"              # adjacent wall
    + f"<path d='M290 70V210' stroke='{INK}' stroke-width='3' fill='none'/>"                                                                   # shared corner
    + _text(190, 136, "First wall", weight="700", color=ACCENT) + _text(190, 155, "width and height", size=12, color="#4B5563")
    + _text(340, 168, "Adjacent", weight="700", color=_BLUE) + _text(340, 185, "wall", weight="700", color=_BLUE) + _text(340, 204, "length", size=12, color="#4B5563")
    + _dim_arrow(90, 52, 290, 52, ACCENT) + _text(190, 40, "Width (W)", weight="700", color=ACCENT)
    + _dim_arrow(70, 70, 70, 210, ACCENT) + f"<g transform='rotate(-90 52 140)'>{_text(52, 140, 'Height (H)', weight='700', color=ACCENT)}</g>"
    + _dim_arrow(302, 52, 402, 112, _BLUE) + f"<g transform='rotate(31 372 70)'>{_text(372, 70, 'Length (L)', weight='700', color=_BLUE)}</g>"
    + _text(290, 286, "Floor", size=11, color="#4B5563")
    + "</svg>")


VIEWPOINT_SVG = {2:_viewpoint_svg(((-20, ACCENT), (20, _BLUE)), 28, (260,), 128),
                 3: _viewpoint_svg(((-32, ACCENT), (0, _GREEN), (32, _BLUE)), 20, (202, 318), 135)}


def room_result_svg(width: str, length: str, height: str) -> str:
    """A schematic room (not to scale) labelled with the ESTIMATED dimensions, in the colours of the room-dimension figure above: width and height from the first wall, length from the
    adjacent one.  The three arguments are the already formatted values."""
    edge = "stroke='#9CA3AF'"
    return (
        "<svg xmlns='http://www.w3.org/2000/svg' width='520' height='310' viewBox='0 0 520 310'>"
        "<rect width='520' height='310' rx='10' fill='#FFFFFF'/>"
        + f"<polygon points='130,230 330,230 430,290 230,290' fill='#E5E7EB' {edge}/>"                                                     # floor
        + f"<polygon points='130,80 330,80 330,230 130,230' fill='{ACCENT}' fill-opacity='0.14' stroke='{ACCENT}' stroke-width='2'/>"     # first wall
        + f"<polygon points='330,80 430,140 430,290 330,230' fill='{_BLUE}' fill-opacity='0.14' stroke='{_BLUE}' stroke-width='2'/>"      # adjacent wall
        + f"<path d='M130 80L230 140V290L130 230M230 140H430' {edge} stroke-width='1.5' stroke-dasharray='5 4' fill='none'/>"            # the hidden edges
        + f"<path d='M330 80V230' stroke='{INK}' stroke-width='3' fill='none'/>"
        + _dim_arrow(130, 62, 330, 62, ACCENT) + _text(230, 48, f"Width: {width}", weight="700", size=15, color=ACCENT)
        + _dim_arrow(112, 80, 112, 230, ACCENT) + f"<g transform='rotate(-90 94 155)'>{_text(94, 155, f'Height: {height}', weight='700', size=15, color=ACCENT)}</g>"
        + _dim_arrow(343, 61, 443, 121, _BLUE) + f"<g transform='rotate(31 405 76)'>{_text(405, 76, f'Length: {length}', weight='700', size=15, color=_BLUE)}</g>"
        + "</svg>")
