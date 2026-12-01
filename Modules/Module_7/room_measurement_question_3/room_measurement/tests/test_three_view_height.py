"""Height at the two wall ends of the three-viewpoint reconstruction (synthetic geometry with a known height; no videos).  The cameras have lens distortion, so an exact
answer also checks that the ceiling and corner lines are used in undistorted pixels, as ``geometry.top_point_on_vertical`` expects."""
import copy

import numpy as np
import pytest

from room_measurement import geometry as G, three_view_wall_b as T
from room_measurement.tests import synthetic_three_view as S

HEIGHT = 2450.0


def _with_ceiling(doc, cal, height=HEIGHT, length=4000.0, ends=(1, 3), frame=60):
    """Add the right-camera ceiling / wall line (two points along the wall at the ceiling) at the given end viewpoints."""
    doc = copy.deepcopy(doc)
    for v in ends:
        x, s = (-length / 2, 1.0) if v == 1 else (length / 2, -1.0)
        P = np.array([[x + s * 200.0, S.FLOOR_Y - height, S.WALL_Z], [x + s * 1300.0, S.FLOOR_Y - height, S.WALL_Z]])
        px, ok = S.project(cal, S.to_left(v, P), "right", 300.0); assert ok.all()
        doc["annotations"].append(dict(viewpoint=f"V{v}", camera="right", frame_index=frame, boundary="ceiling", orientation="horizontal", points=px.tolist()))
    return doc


@pytest.fixture(scope="module")
def scene():
    return S.build()


def _frame(cal, ms, doc, frame=60):
    return T.reconstruct_frame(cal, ms, T.parse_annotations(doc, cal.image_size), frame)


def test_known_height_is_recovered_at_both_ends(scene):
    cal, ms, doc, L = scene
    r = _frame(cal, ms, _with_ceiling(doc, cal))
    assert np.any(cal.D_left != 0) and np.any(cal.D_right != 0)                     # lens distortion is present
    h = r["height"]
    assert h["status"] == "available" and h["ends_used"] == [1, 3] and h["height_mm"] == pytest.approx(HEIGHT, abs=0.05)
    for e in h["per_end"].values():
        assert e["height_mm"] == pytest.approx(HEIGHT, abs=0.05) and e["skew_mm"] < 0.05


def test_the_length_is_numerically_unchanged_by_the_height(scene):
    cal, ms, doc, L = scene
    a = _frame(cal, ms, doc); b = _frame(cal, ms, _with_ceiling(doc, cal))
    assert a["length_mm"] == b["length_mm"] and a["corner_v1_in_v2"] == b["corner_v1_in_v2"] and a["corner_v3_in_v2"] == b["corner_v3_in_v2"] and a["metrics"] == b["metrics"]


def test_height_uses_each_end_views_own_pose_floor_and_corner(scene):
    """The end height equals the two-viewpoint construction applied in that viewpoint's own frame: top point = right vertical x right ceiling (undistorted px)."""
    cal, ms, doc, _ = scene; d = _with_ceiling(doc, cal); ann = T.parse_annotations(d, cal.image_size); r = _frame(cal, ms, d)
    v = 3; p = np.array(r["poses"][v]); fl, _ = T.view_floor(cal, p, ms, v, T.floor_y_min(cal)); B, _ = T.corner(cal, p, fl, ann, v, 60)
    top = np.cross(T._h_line(cal, ann.get(v, 60, "right", "vertical"), "right"), T._h_line(cal, ann.get(v, 60, "right", "horizontal"), "right"))
    R_, T_ = G.pose_from_params(p, cal.baseline_mm)
    H, _ = G.top_point_on_vertical(cal, R_, T_, top[:2] / top[2], B, fl[0])
    assert r["height"]["per_end"]["3"]["height_mm"] == pytest.approx(H, abs=1e-9)


def test_metric_scale_of_the_height_follows_the_baseline(scene):
    _, ms, doc, _ = scene; cal2 = T.calibration_from_contract(S.contract(600.0))
    cal, ms2, doc2, _ = S.build(cal=cal2)
    r = _frame(cal2, ms2, _with_ceiling(doc2, cal2))
    assert r["height"]["height_mm"] == pytest.approx(2 * HEIGHT, rel=1e-4)


def test_missing_ceiling_lines_are_reported_not_invented(scene):
    cal, ms, doc, _ = scene
    r = _frame(cal, ms, doc)
    assert r["height"]["status"] == "unavailable" and r["height"]["height_mm"] is None and "ceiling line was not marked" in r["height"]["reason"]
    one = _frame(cal, ms, _with_ceiling(doc, cal, ends=(1,)))
    assert one["height"]["ends_used"] == [1] and one["height"]["height_mm"] == pytest.approx(HEIGHT, abs=0.05)
    assert one["height"]["per_end"]["3"]["status"] == "unavailable"


def test_degenerate_ceiling_line_gives_no_height(scene):
    cal, ms, doc, _ = scene; d = copy.deepcopy(doc)
    for v in (1, 3):                                                                   # the "ceiling line" drawn on top of the vertical corner line: no intersection point
        vert = next(a for a in d["annotations"] if a["viewpoint"] == f"V{v}" and a["camera"] == "right" and a["orientation"] == "vertical")
        d["annotations"].append(dict(vert, orientation="horizontal", boundary="ceiling"))
    r = _frame(cal, ms, d)
    assert r["height"]["status"] == "unavailable" and r["length_mm"] == _frame(cal, ms, doc)["length_mm"]


def test_height_is_aggregated_over_usable_frame_sets_with_the_length_minimum(scene):
    cal, ms, doc, _ = scene
    d = _with_ceiling(doc, cal); d2 = copy.deepcopy(d)
    for a in d2["annotations"]: a["frame_index"] = 61
    both = dict(d, annotations=d["annotations"] + d2["annotations"])
    out = T.reconstruct(cal, {60: ms, 61: ms}, T.parse_annotations(both, cal.image_size))
    assert out["height"]["status"] == "available" and out["height_mm"] == pytest.approx(HEIGHT, abs=0.05) and out["height"]["frame_sets"] == [60, 61]
    only_one = dict(d, annotations=d["annotations"] + [a for a in d2["annotations"] if a["orientation"] == "vertical"])
    out = T.reconstruct(cal, {60: ms, 61: ms}, T.parse_annotations(only_one, cal.image_size))
    assert out["length_mm"] is not None and out["height"]["status"] == "unavailable" and out["height_mm"] is None and "at least 2" in out["height"]["reason"]
