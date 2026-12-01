"""Compact boundary annotation with a magnified precision-adjustment panel, shared by the two- and three-viewpoint boundary pages.

The interaction follows the Module 6 point selection (the whole image beside a magnified view of the active point) and reuses Question 1's draggable zoom
marker (``stereo_measure.corner_drag``) and its crop window (``stereo_measure.selection.zoom_window``).  Neither component is changed here.

Coordinates.  The ONLY stored point list is the workflow's, in ORIGINAL full-resolution, lens-DISTORTED frame pixels (pixel i centred on i).
- Full image: a crop of that frame scaled by ``annotation_ui.core.View`` (zoom / pan only choose the crop; the aspect ratio is kept and nothing is padded).  A click is
  converted with ``View.click_to_full``, which rescales from the size the browser actually drew.
- Magnified view: a crop of the SAME full-resolution frame (never of the reduced display image).  The marker is reported as a fraction of that crop and converted back with
  ``corner_drag.fraction_to_source``; a point that is not dragged is never converted, so nothing drifts.
Nothing is undistorted here, so a distortion correction can never be applied twice.  This module never changes a point itself: it returns the visitor's action and the page applies
it with the workflow's own validated methods.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

_M7 = Path(__file__).resolve().parents[2]                 # Modules/Module_7: the shared stereo_measure package
if str(_M7) not in sys.path:
    sys.path.insert(0, str(_M7))

import f8_visitor_service as S                             # noqa: E402
from stereo_measure import corner_drag as CD               # noqa: E402
from stereo_measure.selection import zoom_window           # noqa: E402

MAX_WH = (440, 600)          # compact full-image viewport: a portrait frame is shown whole at about 600 px height (narrow screens scale it down)
ZOOM_HALF = 80               # magnified crop: 160 x 160 original pixels (Question 1's value)
ZOOM_WIDTH = 360             # display size of the magnified crop
_OFF = (-1e9, -1e9)          # a point drawn by the drag marker instead (render_view skips points far outside the crop)
HEADING = {"corner": "Select the Vertical Wall Corner", "ceilF": "Select the Ceiling–Wall Boundary"}
_EDGE = {"corner": "visible wall corner", "ceilF": "visible ceiling–wall boundary"}
STEPS = {k: (f"Click the first point on the {v}.", "Drag the yellow marker in the magnified view to refine its position.",
             "Click the second point farther along the same boundary and refine it.", "Click **Accept Points**.") for k, v in _EDGE.items()}
OBSTRUCTED = {"corner": "If furniture obstructs the corner, select two points along the visible portion.",
              "ceilF": "If part of the boundary is obstructed, select two points along the visible portion."}
MESSAGES = {0: ("Select Point 1", "Click the first point on the visible boundary."),
            1: ("Select Point 2", "Fine-tune Point 1, then click the second point farther along the same boundary."),
            2: ("Both Points Selected", "Fine-tune either point, then click Accept Points.")}
FOCUS_KEY = "f8i_pa_focus"
LAST_KEY = "f8i_pa_last"
DRAG_KEY = "f8i_pa_dragged"
CSS = """<style>
.f8i-legend { display: flex; flex-wrap: wrap; justify-content: center; gap: 0.25rem 1.1rem; font-size: 0.85rem; color: #9AA1AC; margin: 0.1rem 0 0.4rem; }
.f8i-legend span.sw { display: inline-block; width: 1.6rem; height: 0; vertical-align: middle; margin-right: 0.35rem; border-top: 3px solid; }
.f8i-pamsg { border-left: 4px solid #C9363E; border-radius: 6px; background: rgba(201, 54, 62, 0.09); padding: 0.6rem 1rem; margin: 0.3rem 0 0.8rem; }
.f8i-pamsg b { display: block; font-size: 1.25rem; line-height: 1.35; }
.f8i-pamsg span { display: block; font-size: 1.05rem; font-weight: 600; line-height: 1.4; }
.f8i-patitle { text-align: center; font-weight: 700; margin: 0 0 0.3rem; }
</style>"""


def image_css(width: int, zoom_width: int = ZOOM_WIDTH) -> str:
    """Centre the full image, its zoom toolbar and the magnified crop in their panels, at their display widths (never wider than the panel)."""
    return (f"<style>.st-key-f8i_pa_full [data-testid='stElementContainer'], .st-key-f8i_pa_zoom [data-testid='stElementContainer'] {{ width: 100%; }}"
            f".st-key-f8i_pa_full iframe, .st-key-f8i_pa_full [data-testid='stImage'], .st-key-f8i_pa_full .st-key-f8i_bd_toolbar "
            f"{{ display: flex; width: {int(width)}px !important; max-width: 100%; margin-left: auto; margin-right: auto; }}"
            f".st-key-f8i_pa_full iframe {{ display: block; }}"
            f".st-key-f8i_pa_zoom iframe {{ display: block; width: {int(zoom_width)}px !important; max-width: 100%; margin: 0 auto; }}</style>")


def message(title: str, text: str):
    """The prominent instruction above the images, for the current selection state."""
    st.html(CSS + f"<div class='f8i-pamsg' role='status'><b>{title}</b><span>{text}</span></div>")


def f1():
    return S.F.f1core                                        # looked up at call time, so a page-level spy on render_view sees every drawing


# ------------------------------------------------------------------ pure geometry (unit tested)
def zoom_view(full_wh, center):
    """(View of the magnified crop around ``center``, crop origin (x0, y0), crop size (w, h)).  The crop stays inside the frame (shifted at the borders)."""
    W, H = (int(v) for v in full_wh)
    half = int(max(4, min(ZOOM_HALF, W // 2, H // 2)))
    x0, y0, w, h = zoom_window(center, half, (W, H))
    shown = (ZOOM_WIDTH, max(1, round(ZOOM_WIDTH * h / w)))
    return f1().View((W, H), float(ZOOM_WIDTH / w), (x0, y0, x0 + w, y0 + h), shown, shown), (x0, y0), (w, h)


def clamp_point(x, y, full_wh):
    """A full-image click at the outermost half pixel is kept on the frame's pixel centres (0 .. size-1), the range every workflow accepts."""
    W, H = full_wh
    return float(np.clip(x, 0, W - 1)), float(np.clip(y, 0, H - 1))


def focus_of(ss, ctx, n_points):
    """The endpoint shown in the magnified view: the one the visitor chose, else the last one placed.  None without points."""
    if n_points <= 0:
        return None
    k = ss.setdefault(FOCUS_KEY, {}).get(ctx)
    return n_points - 1 if k is None or not 0 <= k < n_points else int(k)


def set_focus(ss, ctx, k):
    ss.setdefault(FOCUS_KEY, {})[ctx] = int(k)


def legend(amber=False, red=False, green=False):
    """The compact legend under the viewport: only the overlays that can appear in the current state."""
    c = f1().COLORS
    rgb = lambda k: "rgb({},{},{})".format(*c[k])                                       # noqa: E731
    items = ([f"<span><span class='sw' style='border-top: 3px dashed {rgb('clicked')}'></span>Automatic suggestion</span>"] if amber else []) + \
            ([f"<span><span class='sw' style='border-color: {rgb('manual')}'></span>Selected boundary</span>"] if red else []) + \
            ([f"<span><span class='sw' style='border-color: {rgb('refined')}'></span>Refined boundary</span>"] if green else [])
    if items:
        st.markdown("<div class='f8i-legend'>" + "".join(items) + "</div>", unsafe_allow_html=True)


# ------------------------------------------------------------------ the two panels
def _focus_changed(ss, ctx, key):
    v = ss.get(key)
    if v is not None:
        set_focus(ss, ctx, v)


def panel(ctx, name, gray, full_wh, vs, points, revision, *, editable, sug_poly=None, ref_poly=None, manual=False, toolbar=None):
    """Full image (left) and, for an editable line with a point, the magnified precision view of the active endpoint (right; below it on narrow screens).

    ``ctx`` identifies the annotation (hashable), ``name`` is a widget-key fragment unique to it, ``revision`` changes whenever its points change.
    Returns the visitor's action: None, ``('add', x, y)`` or ``('move', k, x, y)`` in original pixels."""
    ss = st.session_state
    F1 = f1(); W, H = (int(v) for v in full_wh)
    pts = [[float(p[0]), float(p[1])] for p in points]
    focus = focus_of(ss, ctx, len(pts)) if editable else None
    manual_pts = pts if manual and len(pts) == 2 else None
    zoom = None
    if focus is not None:                                    # the magnified view is drawn FIRST, so the full image is always the last drawing of a run
        zv, origin, size = zoom_view((W, H), pts[focus])
        shown = [_OFF if k == focus else p for k, p in enumerate(pts)]
        zoom = (F1.render_view(gray, zv, shown, sug_poly, ref_poly, None, manual_pts=manual_pts), origin, size)
    view = F1.make_view((W, H), vs, max_wh=MAX_WH)
    img = F1.render_view(gray, view, pts, sug_poly, ref_poly, focus, manual_pts=manual_pts)
    st.html(CSS + image_css(view.shown_wh[0]))
    action = None
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="f8i_pa_full"):
        if toolbar is not None:
            toolbar()
        if editable:
            click = streamlit_image_coordinates(Image.fromarray(img), key=f"f8i_pa_img_{name}_{revision}_{vs.zoom}_{vs.cx}_{vs.cy}", width="content", cursor="crosshair",
                                                png_compression_level=1)
            last = ss.setdefault(LAST_KEY, {})
            if click and last.get(ctx) != click.get("unix_time"):          # one action per click, also when that action is refused
                last[ctx] = click.get("unix_time")
                x, y = clamp_point(*view.click_to_full(click), (W, H))
                if len(pts) < 2:
                    action = ("add", x, y); set_focus(ss, ctx, len(pts))
                else:
                    action = ("move", focus, x, y)
        else:
            st.image(img, width=view.shown_wh[0])
    with right:
        if zoom is not None:
            zimg, origin, size = zoom
            st.markdown(f"<div class='f8i-patitle'>Precision Adjustment · Point {focus + 1}</div>", unsafe_allow_html=True)
            if len(pts) == 2:
                key = f"f8i_pa_pt_{name}"
                ss[key] = focus                              # the stored focus is the single source of truth (set before the widget exists)
                with st.container(horizontal_alignment="center"):
                    st.segmented_control("Point to adjust", [0, 1], key=key, format_func=lambda k: f"Point {k + 1}", required=True, on_change=_focus_changed,
                                         args=(ss, ctx, key), label_visibility="collapsed")
            token = f"{name}-{revision}-{focus}-{origin[0]}-{origin[1]}"
            with st.container(key="f8i_pa_zoom"):
                value = CD.corner_drag(zimg, CD.source_to_fraction(pts[focus], origin, size), CD.fraction_limits(origin, size, (W, H)), token, f"f8i_pa_drag_{name}")
            moved = CD.refined_point(value, token, origin, size, (W, H))
            if action is None and moved is not None and np.hypot(moved[0] - pts[focus][0], moved[1] - pts[focus][1]) > 1e-9:
                release = (token, value.get("seq"), value.get("fx"), value.get("fy"))
                done = ss.setdefault(DRAG_KEY, {})
                if done.get(ctx) != release:                 # one action per release, also when that move is refused
                    done[ctx] = release
                    action = ("move", focus, moved[0], moved[1])
        elif editable:
            st.caption("A magnified view of the selected point opens here.")
    return action
