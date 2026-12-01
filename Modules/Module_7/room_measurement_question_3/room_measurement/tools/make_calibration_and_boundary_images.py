"""Build two small sets of display images for the Room Measurement results page.

    python Modules/Module_7/room_measurement_question_3/room_measurement/tools/make_calibration_and_boundary_images.py [--out DIR] [--overwrite]

1. Representative checkerboard detections: one frame from the left and one from the right calibration recording, with the inner
   corners found by the project's checkerboard detector, cropped to the board.  They are illustrations only: the frames used in the
   original calibration fit were not recorded, the two frames are not claimed to be a synchronised pair, and nothing is calibrated.
2. Length boundary annotations: frames 60, 150 and 240 of viewpoints 1 and 3 (both cameras), with the SAVED vertical corner
   annotation drawn as the segment between its two saved points.  Nothing is refined, inferred or reconstructed.

The recordings and the annotation file are only read.  Annotation coordinates refer to the original, lens-distorted 2160 x 3840
frames, so they are drawn on the uncorrected frames and scaled with the image (pixel centres at integers).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

MODULE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(MODULE_DIR)); sys.path.insert(0, str(MODULE_DIR.parent))   # + the shared stereo_measure package
from room_measurement import display_data as D  # noqa: E402
from stereo_measure.user_calibration import detect_board  # noqa: E402

CALIBRATION_VIDEOS = MODULE_DIR / "data" / "room_measurement" / "calibration_videos"
LENGTH_DATA = MODULE_DIR / "data" / "room_measurement" / "wall_b_three_viewpoints"
ANNOTATIONS = MODULE_DIR / "room_measurement" / "config" / "wall_b_three_viewpoint_annotations.json"
FRAME_SIZE = (2160, 3840)
PATTERN = D.CHECKERBOARD_INNER_CORNERS
CHECKERBOARD_SOURCES = {"left": ("left_air.MOV", 2582), "right": ("right_pro.MOV", 3567)}   # (recording, 0-based frame)
CHECKERBOARD_SIZE = (800, 600)          # output pixels
CHECKERBOARD_CROP_FACTOR = 1.75         # crop width relative to the width of the detected corner grid
LENGTH_VIDEO = {"left": "left_air_2_{}.MOV", "right": "right_pro_2_{}.MOV"}
LENGTH_WIDTH = 480
LINE_BGR, POINT_BGR = (40, 40, 255), (255, 255, 255)        # the visitor application's colours for a saved line and its points
JPEG_QUALITY = 85


def read_frame(path: Path, index: int):
    """One colour frame, with the same decoding calls as the experiment."""
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or (frame.shape[1], frame.shape[0]) != FRAME_SIZE:
        raise SystemExit(f"Frame {index} of {path.name} could not be read at {FRAME_SIZE[0]} x {FRAME_SIZE[1]} px.")
    return frame


def scale_points(points, scale: float, origin=(0, 0)):
    """Full-resolution pixel coordinates (centres at integers) -> coordinates in a copy cropped at ``origin`` and resized by ``scale``."""
    return (np.asarray(points, float) - np.asarray(origin, float) + 0.5) * scale - 0.5


def checkerboard_image(frame):
    """(display image, crop box [x, y, width, height]) with the detected inner corners."""
    found = detect_board(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), PATTERN)
    if found["corners"] is None:
        raise SystemExit(found["message"])
    low, high = found["corners"].min(0), found["corners"].max(0)
    width = int(round(CHECKERBOARD_CROP_FACTOR * (high[0] - low[0])))
    height = int(round(width * CHECKERBOARD_SIZE[1] / CHECKERBOARD_SIZE[0]))
    x, y = (int(round(c - s / 2)) for c, s in zip((low + high) / 2, (width, height)))
    if x < 0 or y < 0 or x + width > FRAME_SIZE[0] or y + height > FRAME_SIZE[1]:
        raise SystemExit("The checkerboard is too close to the frame edge for the display crop.")
    image = cv2.resize(frame[y:y + height, x:x + width], CHECKERBOARD_SIZE, interpolation=cv2.INTER_AREA)
    shown = scale_points(found["corners"], CHECKERBOARD_SIZE[0] / width, (x, y))
    cv2.drawChessboardCorners(image, PATTERN, shown.astype(np.float32).reshape(-1, 1, 2), True)
    return image, [x, y, width, height]


def boundary_image(frame, points):
    scale = LENGTH_WIDTH / FRAME_SIZE[0]
    image = cv2.resize(frame, (LENGTH_WIDTH, round(FRAME_SIZE[1] * scale)), interpolation=cv2.INTER_AREA)
    a, b = (tuple(int(v) for v in np.round(p * 16)) for p in scale_points(points, scale))   # 1/16 px drawing precision
    cv2.line(image, a, b, LINE_BGR, 2, cv2.LINE_AA, shift=4)
    for point in (a, b):
        cv2.circle(image, point, 5 * 16, (0, 0, 0), 3, cv2.LINE_AA, shift=4)
        cv2.circle(image, point, 5 * 16, POINT_BGR, 1, cv2.LINE_AA, shift=4)
    return image


def saved_vertical_lines(path: Path = ANNOTATIONS):
    """{(viewpoint, frame, camera): two points} of the saved vertical corner annotations."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    return {(int(a["viewpoint"].lstrip("V")), a["frame_index"], a["camera"]): a["points"]
            for a in doc["annotations"] if a["orientation"] == "vertical"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(D.DISPLAY_DIR))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    names = list(D.CALIBRATION_IMAGES.values()) + [D.length_boundary_name(*key) for key in D.length_boundary_keys()]
    if not args.overwrite and any((out / n).exists() for n in names + [D.ASSET_MANIFEST_FILE]):
        raise SystemExit(f"Images already exist in {out}; pass --overwrite to replace them.")

    images, checkerboard, length = {}, [], []
    for side, (video, index) in CHECKERBOARD_SOURCES.items():
        name = D.CALIBRATION_IMAGES[side]
        images[name], crop = checkerboard_image(read_frame(CALIBRATION_VIDEOS / video, index))
        checkerboard.append(dict(file=name, camera=side, source_video=video, frame_index=index, crop_xywh=crop,
                                 size_wh=list(CHECKERBOARD_SIZE)))
    lines = saved_vertical_lines()
    for frame_index, viewpoint, side in D.length_boundary_keys():
        name, video = D.length_boundary_name(frame_index, viewpoint, side), LENGTH_VIDEO[side].format(viewpoint)
        images[name] = boundary_image(read_frame(LENGTH_DATA / video, frame_index), lines[(viewpoint, frame_index, side)])
        length.append(dict(file=name, camera=side, viewpoint=viewpoint, frame_index=frame_index, source_video=video,
                           annotation="saved vertical wall-corner line (two points)", scale=LENGTH_WIDTH / FRAME_SIZE[0]))

    out.mkdir(parents=True, exist_ok=True)
    for name, image in images.items():
        if not cv2.imwrite(str(out / name), image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
            raise SystemExit(f"Could not write {name}.")
    manifest = dict(schema="csc8830.module7.room_calibration_and_boundary_images.v1",
                    checkerboard=dict(note="Representative detections from the calibration recordings; not the recorded inputs of the "
                                           "calibration fit and not a synchronised pair.",
                                      inner_corners=list(PATTERN), images=checkerboard),
                    length_boundaries=dict(note="Saved annotations drawn on the original lens-distorted frames; nothing was refined, "
                                                "inferred or reconstructed.",
                                           annotation_file=ANNOTATIONS.name, source_size_wh=list(FRAME_SIZE), images=length),
                    bytes={name: (out / name).stat().st_size for name in images})
    (out / D.ASSET_MANIFEST_FILE).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(images)} images and {D.ASSET_MANIFEST_FILE} to {out} ({sum(manifest['bytes'].values())} bytes).")


if __name__ == "__main__":
    main()
