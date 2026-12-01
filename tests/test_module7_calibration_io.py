"""Exporting a visitor calibration to NPZ and loading it back safely (stereo_measure/calibration_io.py)."""
import hashlib
import io
import json
import sys
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "Modules" / "Module_7"
sys.path.insert(0, str(MODULE))
sys.path.insert(0, str(ROOT / "tests"))

import test_module7_user_calibration as base  # noqa: E402  (synthetic rigs; only the helpers are used)
from stereo_measure import calibration_io as cio  # noqa: E402
from stereo_measure import load_model_b, measure_pair  # noqa: E402
from stereo_measure import user_calibration as uc  # noqa: E402
from stereo_measure.config import CALIB_PHOTO_DIR, MODEL_B_NPZ, NOTEBOOK_PAIR_IDS, PATTERN, SQUARE_MM  # noqa: E402
from stereo_measure.live import measure_points  # noqa: E402

FIXED_TIME = "2026-10-28T12:00:00+00:00"
STANDARD_FIELDS = {"K_left", "D_left", "K_right", "D_right", "R", "T", "E", "F", "rms", "baseline_mm", "rms_left", "rms_right",
                   "image_size", "flags", "pairs"}
CORNERS = [0, 7, 47, 40]          # TL, TR, BR, BL of an 8 x 6 inner-corner grid (row-major)
EXECUTED = {"flag": False}


def set_flag():
    EXECUTED["flag"] = True


class Evil:
    """Unpickling this would run set_flag(); the loader must never unpickle."""

    def __reduce__(self):
        return (set_flag, ())


def fields_of(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def pack(fields, compressed=False):
    buf = io.BytesIO()
    (np.savez_compressed if compressed else np.savez)(buf, **fields)
    return buf.getvalue()


def legacy_fields(data):
    """A file in the earlier visitor download layout (format version 1), rebuilt from a standard file. The app no longer writes it."""
    f = fields_of(data)
    n = len(f["pairs"])
    names = {tag: cio.MODEL_FOR_FLAGS[int(f.get(key, f["flags"]))] for tag, key in (("left", "flags"), ("right", "flags_right"))}
    out = {k: f[k] for k in ("K_left", "K_right", "R", "baseline_mm", "rms_left", "rms_right")}
    out.update(format_version=np.array(1), kind=np.array("stereo_calibration"), D_left=f["D_left"].ravel(),
               D_right=f["D_right"].ravel(), T=f["T"].ravel(), rms_stereo=f["rms"], pair_ids=f["pairs"], pairs_valid=np.array(n),
               pairs_uploaded=f.get("pairs_uploaded", np.array(n)), image_size_left=f["image_size"],
               image_size_right=f.get("image_size_right", f["image_size"]),
               distortion_model_left=np.array(names["left"]), distortion_model_right=np.array(names["right"]))
    for key in ("pattern", "square_mm", "epipolar_px", "rectification_px", "board_square_scale", "board_distance_mm", "cv_models",
                "cv_rms_left", "cv_rms_right", "warnings_json", "camera_json", "created_utc", "software"):
        out[key] = f[key]
    return out


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rig = base.make_rig()
        cls.left, cls.right, _ = base.sample_views(cls.rig, 14, seed=21)
        cls.cal = uc.calibrate_stereo(cls.left, cls.right, base.PATTERN_T, base.SQ, base.LEFT_SIZE, base.RIGHT_SIZE,
                                      pair_ids=[2 * i + 1 for i in range(14)])
        cls.data = cio.export_calibration(cls.cal, pairs_uploaded=16, created=FIXED_TIME,
                                          camera_info={"left": {"model": "Left cam", "focal_length_mm": 5.96},
                                                       "right": {"model": "Right cam", "focal_length_mm": None}})
        cls.fields = fields_of(cls.data)

    def mutated(self, **changes):
        f = {k: v.copy() for k, v in self.fields.items()}
        for k, v in changes.items():
            if v is None:
                f.pop(k, None)
            else:
                f[k] = np.asarray(v)
        return pack(f)

    def assertRejected(self, data, fragment=None):
        with self.assertRaises(cio.CalibrationFileError) as ctx:
            cio.load_calibration(data)
        if fragment:
            self.assertIn(fragment.lower(), str(ctx.exception).lower())


class RoundTripTests(Base):
    def test_values_are_preserved_exactly(self):
        m = cio.load_calibration(self.data)
        for key in ("K1", "K2", "R"):
            np.testing.assert_array_equal(m[key], self.cal[key])                      # bit-for-bit float64
        np.testing.assert_array_equal(m["D1"].ravel(), self.cal["D1"].ravel())
        np.testing.assert_array_equal(m["D2"].ravel(), self.cal["D2"].ravel())
        np.testing.assert_array_equal(m["T"].ravel(), self.cal["T"].ravel())
        for key in ("stereo_rms", "rms_left", "rms_right", "baseline_mm"):
            self.assertEqual(m[key], self.cal[key])
        self.assertEqual((m["image_size_left"], m["image_size_right"]), (base.LEFT_SIZE, base.RIGHT_SIZE))
        self.assertEqual(m["image_size"], base.LEFT_SIZE)
        self.assertEqual((m["pattern"], m["square_mm"]), (base.PATTERN_T, base.SQ))
        self.assertEqual((m["pairs_uploaded"], m["pairs_valid"], m["pairs"]), (16, 14, self.cal["pairs"]))
        self.assertEqual((m["distortion_left"], m["distortion_right"]), (self.cal["distortion_left"], self.cal["distortion_right"]))
        for tag in ("left", "right"):
            self.assertEqual([(t["model"], t["cv_rms"], t["chosen"]) for t in m["distortion_cv"][tag]],
                             [(t["model"], t["cv_rms"], t["chosen"]) for t in self.cal["distortion_cv"][tag]])
        self.assertEqual(m["warnings"], [dict(code=w["code"], message=w["message"], heuristic=w["heuristic"]) for w in self.cal["warnings"]])
        for key in ("epipolar_px", "rectification_vertical_px", "board_square_scale"):
            self.assertEqual(m["metrics"][key], self.cal["metrics"][key])
        self.assertEqual(m["board"]["distance_mm"], self.cal["board"]["distance_mm"])
        self.assertEqual(m["created_utc"], FIXED_TIME)
        self.assertEqual(m["camera"], {"left": {"model": "Left cam", "focal_length_mm": 5.96}, "right": {"model": "Right cam", "focal_length_mm": None}})
        self.assertEqual((m["source"], m["authenticity_verified"], m["valid"], m["errors"]), ("loaded_file", False, True, []))

    def test_full_float64_precision_survives(self):
        """Awkward last-digit values (not 'nice' numbers) come back identical."""
        cal = dict(self.cal)
        cal["K1"] = self.cal["K1"] * (1 + 1e-13)
        cal["K1"][2] = [0, 0, 1]
        cal["T"] = self.cal["T"] * (1 + 1e-12)
        cal["baseline_mm"] = float(np.linalg.norm(cal["T"]))
        m = cio.load_calibration(cio.export_calibration(cal, created=FIXED_TIME))
        np.testing.assert_array_equal(m["K1"], cal["K1"])
        np.testing.assert_array_equal(m["T"], cal["T"])
        self.assertEqual(m["baseline_mm"], cal["baseline_mm"])

    def test_equal_and_different_resolutions(self):
        self.assertNotEqual(base.LEFT_SIZE, base.RIGHT_SIZE)
        m = cio.load_calibration(self.data)
        self.assertNotEqual(m["image_size_left"], m["image_size_right"])
        rig = base.make_rig()
        left, right, _ = base.sample_views(rig, 10, seed=22, size_l=(4000, 3000), size_r=(4000, 3000))
        cal = uc.calibrate_stereo(left, right, base.PATTERN_T, base.SQ, (4000, 3000), (4000, 3000))
        same = cio.load_calibration(cio.export_calibration(cal))
        self.assertEqual((same["image_size_left"], same["image_size_right"]), ((4000, 3000), (4000, 3000)))

    def test_each_distortion_model_round_trips(self):
        rig = base.make_rig(k_right=(-0.28, 0.45, 0.002, -0.0015, -0.30))
        left, right, _ = base.sample_views(rig, 14, seed=23)
        seen = set()
        for requested in ("radial2", "radial3", "full", "auto"):
            cal = uc.calibrate_stereo(left, right, base.PATTERN_T, base.SQ, base.LEFT_SIZE, base.RIGHT_SIZE, distortion=requested)
            m = cio.load_calibration(cio.export_calibration(cal))
            self.assertEqual((m["distortion_left"], m["distortion_right"]), (cal["distortion_left"], cal["distortion_right"]))
            np.testing.assert_array_equal(m["D2"].ravel(), cal["D2"].ravel())
            self.assertEqual(len(m["distortion_cv"]["right"]), 0 if requested != "auto" else 3)
            seen.add(m["distortion_right"])
            if m["distortion_right"] == "radial2":
                self.assertTrue((m["D2"].ravel()[2:] == 0).all())
        self.assertEqual(seen & {"radial2", "radial3", "full"}, {"radial2", "radial3", "full"})

    def test_failed_cv_entry_round_trips_as_infinity(self):
        cal = dict(self.cal)
        cal["distortion_cv"] = {"left": [dict(t) for t in self.cal["distortion_cv"]["left"]],
                                "right": [dict(t) for t in self.cal["distortion_cv"]["right"]]}
        cal["distortion_cv"]["left"][2]["cv_rms"] = float("inf")
        m = cio.load_calibration(cio.export_calibration(cal))
        self.assertEqual(m["distortion_cv"]["left"][2]["cv_rms"], float("inf"))

    def test_reexporting_a_loaded_calibration_is_stable(self):
        once = cio.load_calibration(self.data)
        twice = cio.load_calibration(cio.export_calibration(once, pairs_uploaded=once["pairs_uploaded"], created=once["created_utc"],
                                                           camera_info=once["camera"]))
        for key in ("K1", "K2", "D1", "D2", "R", "T", "E", "F"):
            np.testing.assert_array_equal(once[key], twice[key])
        self.assertEqual((once["pairs"], once["warnings"], once["camera"], once["created_utc"]), (twice["pairs"], twice["warnings"], twice["camera"], twice["created_utc"]))

    def test_file_contents(self):
        self.assertLess(len(self.data), 20_000)
        self.assertEqual(set(cio.SPEC), STANDARD_FIELDS)
        self.assertLessEqual(STANDARD_FIELDS, set(self.fields))
        self.assertLessEqual(set(self.fields) - STANDARD_FIELDS, set(cio.OPTIONAL_SPEC))
        with zipfile.ZipFile(io.BytesIO(self.data)) as z:
            self.assertTrue(all(n.endswith(".npy") for n in z.namelist()))
        self.assertFalse({"thumbnail", "image", "photo"} & set(self.fields))                  # photos are never stored
        self.assertTrue(all(v.dtype.kind in "fiuU" for v in self.fields.values()))               # no object arrays
        self.assertFalse({"format_version", "kind"} & set(self.fields))                       # the earlier layout is not written
        self.assertEqual(self.data, cio.export_calibration(self.cal, pairs_uploaded=16, created=FIXED_TIME,
                                                           camera_info={"left": {"model": "Left cam", "focal_length_mm": 5.96},
                                                                        "right": {"model": "Right cam", "focal_length_mm": None}}))

    def test_export_requirements(self):
        bad = dict(self.cal, valid=False, errors=["x"])
        with self.assertRaises(ValueError):
            cio.export_calibration(bad)
        incomplete = {k: v for k, v in self.cal.items() if k != "E"}
        with self.assertRaises(ValueError):
            cio.export_calibration(incomplete)
        broken = dict(self.cal, R=np.eye(3) * 1.5)                                 # exporter refuses what the loader would refuse
        with self.assertRaises(cio.CalibrationFileError):
            cio.export_calibration(broken)

    def test_inputs_other_than_bytes(self):
        self.assertEqual(cio.load_calibration(bytearray(self.data))["baseline_mm"], self.cal["baseline_mm"])
        self.assertEqual(cio.load_calibration(io.BytesIO(self.data))["baseline_mm"], self.cal["baseline_mm"])


class DerivedGeometryTests(Base):
    def test_essential_and_fundamental_are_preserved_and_consistent(self):
        m = cio.load_calibration(self.data)
        np.testing.assert_array_equal(m["E"], self.cal["E"])
        np.testing.assert_array_equal(m["F"], self.cal["F"])
        epi = np.concatenate([uc._epipolar_px(m["F"], m["K1"], m["D1"], m["K2"], m["D2"], l, r) for l, r in zip(self.left, self.right)])
        self.assertLess(np.median(epi), 1.0)

    def test_inconsistent_essential_or_fundamental_is_rejected(self):
        E, F = self.fields["E"], self.fields["F"]
        shift = np.zeros((3, 3))
        shift[0, 0] = 1.0
        for bad in (E * 2, -E, np.zeros((3, 3)), E + shift * np.abs(E).max() * 1e-3, np.eye(3)):
            self.assertRejected(self.mutated(E=bad), "essential matrix")
        for bad in (np.zeros((3, 3)), F.T, np.eye(3), F + shift * 1e-6):
            self.assertRejected(self.mutated(F=bad), "fundamental matrix")
        cio.load_calibration(self.mutated(F=F * 7.0))                                       # F is only defined up to scale

    def test_stored_baseline_cannot_override_translation(self):
        self.assertRejected(self.mutated(baseline_mm=self.fields["baseline_mm"] * 1.5), "disagrees")


class MeasurementCompatibilityTests(Base):
    def _measure(self, model, i):
        return measure_points(model, self.left[i][CORNERS], self.right[i][CORNERS], (210.0, 150.0))

    def test_loaded_model_measures_identically(self):
        loaded = cio.load_calibration(self.data)
        for i in range(len(self.left)):
            a, b = self._measure(self.cal, i), self._measure(loaded, i)
            self.assertEqual(a["errors"], b["errors"])
            for key in ("mean_Z_depth_mm", "top_width", "bottom_width", "left_height", "right_height", "width_mm", "height_mm",
                        "width_err_mm", "height_err_pct"):
                self.assertAlmostEqual(a["summary"][key], b["summary"][key], delta=1e-9, msg=key)
            np.testing.assert_allclose(a["X"], b["X"], rtol=0, atol=1e-9)
            np.testing.assert_allclose(a["epipolar_px"], b["epipolar_px"], rtol=0, atol=1e-9)
        s = self._measure(loaded, 0)["summary"]
        self.assertLess(abs(s["width_mm"] / 210.0 - 1), 0.03)                                # and it measures a real size
        self.assertLess(abs(s["height_mm"] / 150.0 - 1), 0.03)

    def test_loaded_model_has_what_live_module_expects(self):
        loaded = cio.load_calibration(self.data)
        for key in ("K1", "D1", "K2", "D2", "R", "T", "F"):
            self.assertIn(key, loaded)
        self.assertEqual(loaded["T"].shape, (3, 1))
        self.assertEqual(loaded["D1"].shape, (1, 5))
        self.assertEqual(loaded["F"].shape, (3, 3))
        self.assertIsNot(loaded, load_model_b())                                           # nothing is shared with Model B
        self.assertNotEqual(loaded["baseline_mm"], load_model_b()["baseline_mm"])


class OriginalModelBFileTests(unittest.TestCase):
    """The unchanged experimental file is an ordinary standard-format file for the visitor loader."""

    @classmethod
    def setUpClass(cls):
        cls.raw = MODEL_B_NPZ.read_bytes()
        cls.model = cio.load_calibration(cls.raw)
        cls.original = load_model_b()
        cls.ref = json.loads((MODULE / "object_measurement_question_1" / "reference" / "expected_model_b_results.json").read_text())

    def test_every_parameter_is_preserved_exactly(self):
        for key in ("K1", "D1", "K2", "D2", "R", "T", "E", "F"):
            np.testing.assert_array_equal(self.model[key], self.original[key], err_msg=key)
        for key in ("stereo_rms", "rms_left", "rms_right", "baseline_mm", "image_size", "flags", "pairs"):
            self.assertEqual(self.model[key], self.original[key], key)
        self.assertEqual((self.model["image_size_left"], self.model["image_size_right"]), ((4284, 5712), (4284, 5712)))
        self.assertAlmostEqual(self.model["baseline_mm"], 226.09, places=2)
        self.assertEqual((self.model["distortion_left"], self.model["distortion_right"]), ("radial2", "radial2"))
        self.assertEqual(hashlib.sha256(self.raw).hexdigest(), self.ref["model_b_npz_sha256"])

    def test_nothing_unrecorded_is_filled_in(self):
        for key in ("pattern", "square_mm", "pairs_uploaded", "created_utc", "software"):
            self.assertNotIn(key, self.model)
        self.assertIsNone(self.model["warnings"])
        self.assertIsNone(self.model["metrics"]["epipolar_px"])
        self.assertEqual((self.model["camera"], self.model["board"], self.model["load_warnings"]), ({}, {}, []))

    def test_reexport_has_exactly_the_original_fields_and_values(self):
        again, original = fields_of(cio.export_calibration(self.model)), fields_of(self.raw)
        self.assertEqual(set(again), set(original))
        for key, a in original.items():
            self.assertEqual((again[key].dtype, again[key].shape), (a.dtype, a.shape), key)
            np.testing.assert_array_equal(again[key], a, err_msg=key)

    def test_notebook_measurements_reproduce_the_saved_results(self):
        for pair in NOTEBOOK_PAIR_IDS:
            ref = measure_pair(self.original, pair)
            result = measure_points(self.model, ref["left_px"], ref["right_px"])
            saved = self.ref["pairs"][str(pair)]
            self.assertEqual(result["errors"], [])
            for got, want in (("mean_Z_depth_mm", "mean_Z_mm"), ("width_mm", "width_mm"), ("height_mm", "height_mm")):
                self.assertAlmostEqual(result["summary"][got], saved[want], delta=saved["tolerance_mm"], msg=f"pair {pair} {got}")
                self.assertEqual(result["summary"][got], ref["summary"][got])


class StandardLayoutTests(Base):
    def test_matching_cameras_need_no_extra_geometry_fields(self):
        left, right, _ = base.sample_views(base.make_rig(), 10, seed=22, size_l=(4000, 3000), size_r=(4000, 3000))
        cal = uc.calibrate_stereo(left, right, base.PATTERN_T, base.SQ, (4000, 3000), (4000, 3000), distortion="radial2")
        f = fields_of(cio.export_calibration(cal))
        original = fields_of(MODEL_B_NPZ.read_bytes())
        self.assertEqual(set(f) & {"image_size_right", "flags_right"}, set())
        self.assertLessEqual(set(original), set(f))
        for key, a in original.items():
            self.assertEqual(f[key].dtype, a.dtype, key)
            if key != "pairs":                                      # its length is the visitor's own number of pairs
                self.assertEqual(f[key].shape, a.shape, key)
        self.assertEqual(int(f["flags"]), int(original["flags"]))

    def test_different_cameras_add_only_the_needed_field(self):
        self.assertEqual(self.fields["image_size"].tolist(), list(base.LEFT_SIZE))
        self.assertEqual(self.fields["image_size_right"].tolist(), list(base.RIGHT_SIZE))
        left, right, _ = base.sample_views(base.make_rig(), 10, seed=22, size_l=(4000, 3000), size_r=(4000, 3000))
        cal = uc.calibrate_stereo(left, right, base.PATTERN_T, base.SQ, (4000, 3000), (4000, 3000), distortion="radial2")
        mixed = dict(cal, distortion_right="radial3")               # k3 = 0 is a valid radial3 coefficient set
        f = fields_of(cio.export_calibration(mixed))
        self.assertEqual((int(f["flags"]), int(f["flags_right"])), (136, 8))
        self.assertNotIn("image_size_right", f)
        m = cio.load_calibration(pack(f))
        self.assertEqual((m["distortion_left"], m["distortion_right"]), ("radial2", "radial3"))

    def test_the_fifteen_original_fields_are_enough(self):
        left, right, _ = base.sample_views(base.make_rig(), 10, seed=22, size_l=(4000, 3000), size_r=(4000, 3000))
        cal = uc.calibrate_stereo(left, right, base.PATTERN_T, base.SQ, (4000, 3000), (4000, 3000), distortion="full")
        full = fields_of(cio.export_calibration(cal))
        m = cio.load_calibration(pack({k: full[k] for k in STANDARD_FIELDS}))
        for key in ("K1", "D1", "K2", "D2", "R", "T", "E", "F"):
            np.testing.assert_array_equal(m[key], cal[key])


class LegacyFileTests(Base):
    """Files downloaded before the standard layout was adopted."""

    def legacy(self, **changes):
        f = legacy_fields(self.data)
        for k, v in changes.items():
            if v is None:
                f.pop(k, None)
            else:
                f[k] = np.asarray(v)
        return pack(f)

    def test_loads_with_the_same_geometry(self):
        m, now = cio.load_calibration(self.legacy()), cio.load_calibration(self.data)
        for key in ("K1", "D1", "K2", "D2", "R", "T"):
            np.testing.assert_array_equal(m[key], now[key])
        for key in ("E", "F"):
            a, b = m[key] / np.linalg.norm(m[key]), now[key] / np.linalg.norm(now[key])
            self.assertLess(min(np.abs(a - b).max(), np.abs(a + b).max()), 5e-5, key)
        for key in ("baseline_mm", "stereo_rms", "image_size_left", "image_size_right", "pairs", "pairs_uploaded", "pattern",
                    "square_mm", "distortion_left", "distortion_right", "distortion_cv", "metrics", "board", "camera", "warnings"):
            self.assertEqual(m[key], now[key], key)

    def test_reexport_converts_to_the_standard_layout(self):
        m = cio.load_calibration(self.legacy())
        f = fields_of(cio.export_calibration(m, camera_info=m["camera"]))
        self.assertEqual(set(f), set(self.fields))

    def test_every_legacy_field_is_required(self):
        for key in cio.LEGACY_SPEC:
            with self.subTest(key):
                self.assertRejected(self.legacy(**{key: None}), None if key in ("format_version", "kind") else key)

    def test_unknown_field_and_mixed_layouts(self):
        self.assertRejected(self.legacy(extra=np.zeros(2)), "unknown field")
        self.assertRejected(self.legacy(E=self.fields["E"]), "unknown field")
        self.assertRejected(self.mutated(kind=np.array("stereo_calibration")), "unknown field")     # a standard file cannot pose as legacy

    def test_invalid_legacy_values(self):
        for value in (np.array(2), np.array(0), np.array(-1), np.array(99)):
            self.assertRejected(self.legacy(format_version=value), "version")
        self.assertRejected(self.legacy(format_version=np.array(1.0)), "format_version")
        self.assertRejected(self.legacy(kind=np.array("camera_calibration")), "not a stereo calibration")
        self.assertRejected(self.legacy(distortion_model_left=np.array("fisheye")), "unsupported")
        self.assertRejected(self.legacy(pairs_valid=np.array(0)), "pair counts")
        self.assertRejected(self.legacy(pairs_uploaded=np.array(3)), "pair counts")
        self.assertRejected(self.legacy(T=np.zeros(3), baseline_mm=0.0), "baseline")
        self.assertRejected(self.legacy(baseline_mm=np.array(1.0)), "disagrees")
        self.assertRejected(self.legacy(R=np.eye(3) * 2), "rotation")
        self.assertRejected(self.legacy(K_left=np.zeros((3, 3))))
        self.assertRejected(self.legacy(T=np.ones((3, 1))), "'T'")
        self.assertRejected(self.legacy(rms_stereo=np.array(np.nan)), "nan or infinite")


class RejectionTests(Base):
    def test_every_required_field(self):
        for key in cio.SPEC:
            with self.subTest(key):
                self.assertRejected(self.mutated(**{key: None}), key)

    def test_unknown_field(self):
        self.assertRejected(self.mutated(extra=np.zeros(2)), "unknown field")

    def test_wrong_shapes(self):
        cases = dict(K_left=np.eye(3)[:2], K_right=np.eye(2), D_left=np.zeros(5), D_right=np.zeros((1, 4)), R=np.eye(4)[:3],
                     T=np.ones(3), E=np.eye(2), F=np.zeros(9), image_size=np.array([4000, 3000, 1]),
                     image_size_right=np.array([[4000, 3000]]), pattern=np.array([8, 6, 1]), board_distance_mm=np.array([1.0, 2.0, 3.0]),
                     epipolar_px=np.zeros(2), pairs=np.ones((2, 7), np.int64), square_mm=np.array([20.0]), flags=np.array([136]))
        for key, value in cases.items():
            with self.subTest(key):
                self.assertRejected(self.mutated(**{key: value}), key)

    def test_wrong_dtypes(self):
        for key, value in (("K_left", self.fields["K_left"].astype(np.float32).astype(str)), ("R", self.fields["R"].astype(np.int64)),
                           ("image_size", np.array([4000.0, 3000.0])), ("pattern", np.array([8.0, 6.0])),
                           ("flags", np.array(136.0)), ("pairs", np.arange(1.0, 15.0)), ("rms_left", np.array(1))):
            with self.subTest(key):
                self.assertRejected(self.mutated(**{key: value}), key)

    def test_partial_optional_groups(self):
        self.assertRejected(self.mutated(square_mm=None), "square_mm")
        self.assertRejected(self.mutated(cv_rms_left=None), "cv_rms_left")

    def test_nan_and_infinity(self):
        for key in ("K_left", "K_right", "D_left", "D_right", "R", "T", "E", "F", "rms_left", "rms_right", "rms", "baseline_mm",
                    "square_mm", "epipolar_px", "board_distance_mm", "cv_rms_left"):
            for bad in (np.nan, np.inf, -np.inf):
                with self.subTest(key=key, bad=bad):
                    a = self.fields[key].copy().astype(np.float64)
                    a.flat[0] = bad
                    self.assertRejected(self.mutated(**{key: a}), "nan or infinite")

    def test_invalid_rotation_matrices(self):
        R = self.fields["R"]
        for name, bad in (("scaled", R * 1.01), ("shear", R + np.array([[0, 0.01, 0], [0, 0, 0], [0, 0, 0]])),
                          ("reflection", np.diag([1.0, 1.0, -1.0]) @ R), ("zeros", np.zeros((3, 3))), ("identity x2", np.eye(3) * 2)):
            with self.subTest(name):
                self.assertRejected(self.mutated(R=bad), "rotation")

    def test_zero_and_degenerate_baseline(self):
        for x in (0.0, 1e-9, 1e9):
            self.assertRejected(self.mutated(T=np.array([[x], [0], [0]]), baseline_mm=x), "baseline")

    def test_intrinsics(self):
        K = self.fields["K_left"].copy()
        for name, edit in (("zero fx", lambda k: k.__setitem__((0, 0), 0.0)), ("negative fy", lambda k: k.__setitem__((1, 1), -3000.0)),
                           ("lower triangle", lambda k: k.__setitem__((2, 0), 0.5)), ("K22", lambda k: k.__setitem__((2, 2), 2.0)),
                           ("skew", lambda k: k.__setitem__((0, 1), 0.5 * k[0, 0]))):
            with self.subTest(name):
                k = K.copy()
                edit(k)
                self.assertRejected(self.mutated(K_left=k))
        self.assertRejected(self.mutated(D_left=np.array([[1e3, 0, 0, 0, 0]])), "implausibly large")

    def test_principal_point_outside_image_is_a_warning(self):
        k = self.fields["K_left"].copy()
        k[0, 2] = 9000.0
        E = self.fields["E"]
        F = np.linalg.inv(self.fields["K_right"]).T @ E @ np.linalg.inv(k)
        m = cio.load_calibration(self.mutated(K_left=k, F=F))
        self.assertTrue(any("principal point" in w for w in m["load_warnings"]))

    def test_invalid_image_sizes(self):
        for value in ([0, 3000], [-4000, 3000], [4000, 0], [8, 3000], [25000, 3000], [4000, 25000]):
            for key in ("image_size", "image_size_right"):
                with self.subTest(key=key, value=value):
                    self.assertRejected(self.mutated(**{key: np.array(value, np.int64)}), "image size")

    def test_checkerboard_and_pairs(self):
        for value in ([2, 6], [8, 2], [500, 6], [0, 0], [-8, 6]):
            self.assertRejected(self.mutated(pattern=np.array(value, np.int64)), "checkerboard")
        for value in (0.0, -1.0, 1e6):
            self.assertRejected(self.mutated(square_mm=np.array(value)), "square size")
        self.assertRejected(self.mutated(pairs=np.zeros(0, np.int64)), "pair counts")
        self.assertRejected(self.mutated(pairs_uploaded=np.array(13)), "pair counts")           # fewer uploaded than used
        self.assertRejected(self.mutated(pairs=np.array([1, 1] + list(range(3, 15)), np.int64)), "pair counts")
        self.assertRejected(self.mutated(pairs=np.arange(0, 14, dtype=np.int64)), "pair counts")

    def test_few_valid_pairs_is_a_warning_not_an_error(self):
        m = cio.load_calibration(self.mutated(pairs=np.arange(1, 6, dtype=np.int64)))
        self.assertTrue(any("fewer than the recommended" in w for w in m["load_warnings"]))

    def test_distortion_metadata(self):
        for key in ("flags", "flags_right"):
            for value in (1, 256, -1, 128):
                self.assertRejected(self.mutated(**{key: np.array(value)}), "distortion flags")
        d = self.fields["D_left"].copy()
        d[0, 4] = 0.01
        self.assertRejected(self.mutated(flags=np.array(136), D_left=d), "do not match")
        d = np.array([[0.1, -0.1, 0.001, 0, 0]])
        self.assertRejected(self.mutated(flags_right=np.array(8), D_right=d), "do not match")
        self.assertRejected(self.mutated(cv_models=np.array(["radial2", "full"]), cv_rms_left=np.ones(2), cv_rms_right=np.ones(2)), "cross-validation")
        self.assertRejected(self.mutated(cv_models=np.array(["radial2", "radial3", "bogus"])), "cross-validation")
        self.assertRejected(self.mutated(cv_rms_left=np.array([-2.0, 1.0, 1.0])), "cv_rms_left")
        self.assertRejected(self.mutated(cv_rms_right=np.ones(2)), "cv_rms_right")
        empty = dict(cv_models=np.array([], dtype="U20"), cv_rms_left=np.zeros(0), cv_rms_right=np.zeros(0))
        self.assertEqual(cio.load_calibration(self.mutated(**empty))["distortion_cv"], {"left": [], "right": []})

    def test_metrics_and_text_fields(self):
        self.assertRejected(self.mutated(rms_left=np.array(-0.1)), "rms_left")
        self.assertRejected(self.mutated(rms=np.array(5000.0)), "'rms'")
        self.assertRejected(self.mutated(epipolar_px=np.array([1.0, 5.0, 2.0])), "epipolar_px")      # median above max
        self.assertRejected(self.mutated(rectification_px=np.array([-1.0, 2.0, 3.0])), "rectification_px")
        self.assertRejected(self.mutated(board_distance_mm=np.array([900.0, 500.0])), "board distance")
        self.assertRejected(self.mutated(warnings_json=np.array("{not json")), "json")
        self.assertRejected(self.mutated(warnings_json=np.array('{"a": 1}')), "warnings are malformed")
        self.assertRejected(self.mutated(warnings_json=np.array(json.dumps([dict(code="x", message="m", heuristic=True)] * 60))), "malformed")
        self.assertRejected(self.mutated(warnings_json=np.array(json.dumps([dict(code="x", message="m" * 5000, heuristic=True)]))), "malformed")
        self.assertRejected(self.mutated(warnings_json=np.array(json.dumps([dict(code="x", message="m")]))), "malformed")
        self.assertRejected(self.mutated(camera_json=np.array(json.dumps({"middle": {}}))), "camera")
        self.assertRejected(self.mutated(camera_json=np.array(json.dumps({"left": {"model": ["x"]}}))), "camera")
        self.assertRejected(self.mutated(camera_json=np.array("x" * 30000)), "too long")
        self.assertRejected(self.mutated(created_utc=np.array("yesterday")), "timestamp")
        self.assertRejected(self.mutated(software=np.array("s" * 500)), "too long")


class ArchiveSafetyTests(Base):
    def test_oversized_file(self):
        self.assertRejected(self.data + b"\0" * (cio.MAX_FILE_BYTES + 1), "mb")

    def test_malformed_files(self):
        for name, data in (("empty", b""), ("random", np.random.default_rng(0).bytes(5000)), ("text", b"hello world"),
                           ("truncated", self.data[: len(self.data) // 2]), ("header only", self.data[:60]),
                           ("png header", b"\x89PNG\r\n\x1a\n" + b"\0" * 100), ("json", b'{"kind": "stereo_calibration"}')):
            with self.subTest(name):
                self.assertRejected(data)

    def test_bit_flips_never_crash(self):
        rng = np.random.default_rng(3)
        for _ in range(60):
            b = bytearray(self.data)
            for pos in rng.integers(0, len(b), 5):
                b[pos] ^= int(rng.integers(1, 255))
            try:
                cio.load_calibration(bytes(b))
            except cio.CalibrationFileError:
                pass                                       # rejected cleanly; any other exception type fails the test

    def test_non_array_and_hostile_zip_members(self):
        for name in ("evil.py", "../escape.npy", "/abs.npy", "sub/dir.npy", ".hidden.npy", "notes.txt"):
            with self.subTest(name):
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w") as z:
                    for k, v in self.fields.items():
                        b = io.BytesIO()
                        np.save(b, v)
                        z.writestr(k + ".npy", b.getvalue())
                    z.writestr(name, b"payload")
                self.assertRejected(buf.getvalue(), "unexpected entry")

    def test_zip_bomb(self):
        f = {k: v.copy() for k, v in self.fields.items()}
        f["R"] = np.zeros(1_000_000)                        # 8 MB unpacked, a few KB compressed
        data = pack(f, compressed=True)
        self.assertLess(len(data), cio.MAX_FILE_BYTES)
        self.assertRejected(data, "too large when unpacked")

    def test_many_members(self):
        f = {k: v.copy() for k, v in self.fields.items()}
        f.update({f"x{i}": np.zeros(1) for i in range(100)})
        self.assertRejected(pack(f), "number of entries")

    def test_pickled_object_arrays_are_refused_and_never_run(self):
        EXECUTED["flag"] = False
        for payload in (np.array([Evil()], dtype=object), np.array([{"a": 1}], dtype=object), np.array(Evil(), dtype=object)):
            self.assertRejected(self.mutated(K_left=payload), "read safely")
            self.assertRejected(self.mutated(flags=payload), "read safely")
        self.assertRejected(pack({"anything": np.array([Evil()], dtype=object)}))
        self.assertFalse(EXECUTED["flag"], "the loader must never unpickle")

    def test_unrelated_npz_and_npy(self):
        self.assertRejected(pack({"a": np.zeros(3)}), "unknown field")
        buf = io.BytesIO()
        np.save(buf, np.zeros(3))
        self.assertRejected(buf.getvalue(), "not an npz")


@unittest.skipUnless((CALIB_PHOTO_DIR / "left" / "air_1.jpeg").is_file(), "original calibration photographs are not present")
class RealCalibrationRoundTripTests(unittest.TestCase):
    """Calibrate from the author's 30 pairs, export, reload, and measure the notebook with both: results must agree to float precision."""

    @classmethod
    def setUpClass(cls):
        photos = {s: [uc.process_calibration_photo((CALIB_PHOTO_DIR / s / f"{p}_{i}.jpeg").read_bytes(), PATTERN) for i in range(1, 31)]
                  for s, p in (("left", "air"), ("right", "pro"))}
        order = uc.resolve_pair_orderings([(l["corners"], r["corners"]) for l, r in zip(photos["left"], photos["right"])], PATTERN,
                                          max(photos["left"][0]["size"]))
        cls.cal = uc.calibrate_stereo([l["corners"] for l in photos["left"]], [p["right_corners"] for p in order["pairs"]], PATTERN,
                                      SQUARE_MM, photos["left"][0]["size"], photos["right"][0]["size"])
        cls.data = cio.export_calibration(cls.cal, camera_info={"left": photos["left"][0]["exif"], "right": photos["right"][0]["exif"]})
        cls.loaded = cio.load_calibration(cls.data)
        cls.model_b = load_model_b()

    def test_round_trip_differences_are_zero(self):
        worst = max(float(np.abs(self.loaded[k] - self.cal[k]).max()) for k in ("K1", "K2", "R"))
        worst = max(worst, float(np.abs(self.loaded["D1"].ravel() - self.cal["D1"].ravel()).max()),
                    float(np.abs(self.loaded["D2"].ravel() - self.cal["D2"].ravel()).max()),
                    float(np.abs(self.loaded["T"].ravel() - self.cal["T"].ravel()).max()))
        self.assertEqual(worst, 0.0)
        self.assertEqual(self.loaded["camera"]["left"]["model"], "iPhone Air")
        self.assertEqual(self.loaded["camera"]["right"]["model"], "iPhone 17 Pro Max")

    def test_notebook_measurements_reproduce(self):
        for pair in NOTEBOOK_PAIR_IDS:
            ref = measure_pair(self.model_b, pair)
            a = measure_points(self.cal, ref["left_px"], ref["right_px"], (305.0, 215.0))
            b = measure_points(self.loaded, ref["left_px"], ref["right_px"], (305.0, 215.0))
            for key in ("mean_Z_depth_mm", "width_mm", "height_mm", "top_width", "bottom_width", "left_height", "right_height"):
                self.assertAlmostEqual(a["summary"][key], b["summary"][key], delta=1e-9, msg=f"pair {pair} {key}")
            np.testing.assert_allclose(a["X"], b["X"], rtol=0, atol=1e-9)

    def test_model_b_untouched_and_not_used(self):
        ref = json.loads((MODULE / "object_measurement_question_1" / "reference" / "expected_model_b_results.json").read_text())
        sha = hashlib.sha256((MODULE / "object_measurement_question_1" / "calibration" / "model_b" / "stereo_calibration_30pairs.npz").read_bytes()).hexdigest()
        self.assertEqual(sha, ref["model_b_npz_sha256"])
        self.assertNotEqual(self.loaded["baseline_mm"], self.model_b["baseline_mm"])


if __name__ == "__main__":
    unittest.main()
