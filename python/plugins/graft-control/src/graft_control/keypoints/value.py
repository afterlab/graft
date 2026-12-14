"""The keypoint value: OpenPose JSON text in canvas pixels.

One image is an object `{"canvas_width", "canvas_height", "people": [{"pose_keypoints_2d", "face_keypoints_2d",
"hand_left_keypoints_2d", "hand_right_keypoints_2d"}]}`, each list flat `[x, y, confidence, ...]` (body 18 points,
face 70, each hand 21; an empty list = the part is off); a batch is a JSON array of them. Points given in 0..1
(normalised OpenPose JSON) are scaled to the canvas. Confidence 0 = not visible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import graft as g
import numpy as np

from graft_control.preprocess.dwpose.keypoints import Person

BODY, FACE, HAND = 18, 70, 21
DEFAULT_SIZE = (1024, 1024)
PARTS = (("pose_keypoints_2d", "body", BODY), ("face_keypoints_2d", "face", FACE),
         ("hand_left_keypoints_2d", "left_hand", HAND), ("hand_right_keypoints_2d", "right_hand", HAND))
# Body joints that swap under a horizontal mirror (right and left).
BODY_PAIRS = ((2, 5), (3, 6), (4, 7), (8, 11), (9, 12), (10, 13), (14, 15), (16, 17))


def _face_mirror() -> list[int]:
    m = list(range(FACE))
    for i in range(FACE):
        if i <= 16:
            m[i] = 16 - i
        elif i <= 26:
            m[i] = 43 - i
        elif 31 <= i <= 35:
            m[i] = 66 - i
        elif 36 <= i <= 39 or 42 <= i <= 45:
            m[i] = 81 - i
        elif i in (40, 41, 46, 47):
            m[i] = {40: 47, 41: 46, 46: 41, 47: 40}[i]
        elif 48 <= i <= 54:
            m[i] = 102 - i
        elif 55 <= i <= 59:
            m[i] = 114 - i
        elif 60 <= i <= 64:
            m[i] = 124 - i
        elif 65 <= i <= 67:
            m[i] = 132 - i
        elif i in (68, 69):
            m[i] = 137 - i
    return m


FACE_MIRROR = _face_mirror()


@dataclass
class Frame:
    width: int
    height: int
    people: list[Person] = field(default_factory=list)


def _points(flat, n: int, scale: tuple[float, float]) -> np.ndarray:
    a = np.zeros((n, 3), dtype=np.float32)
    if not isinstance(flat, list) or len(flat) < 3:
        return a
    try:
        v = np.asarray(flat[: (len(flat) // 3) * 3], dtype=np.float32).reshape(-1, 3)[:n]
    except (TypeError, ValueError):
        raise g.UserError("keypoints: a point list holds something other than numbers")
    v = np.where(np.isfinite(v), v, 0.0)
    v[v[:, 2] <= 0] = 0.0
    v[:, 0] *= scale[0]
    v[:, 1] *= scale[1]
    a[: len(v)] = v
    return a


def _normalised(people: list) -> bool:
    xy = [c for p in people if isinstance(p, dict) for key, _, _ in PARTS
          for c in (p.get(key) or [])[: (len(p.get(key) or []) // 3) * 3]]
    if not xy:
        return False
    try:
        a = np.asarray(xy, dtype=np.float64).reshape(-1, 3)
    except (TypeError, ValueError):
        return False
    return bool(np.all(a[:, :2] <= 1.0))


def _frame(obj, size: tuple[int, int]) -> Frame:
    if not isinstance(obj, dict):
        raise g.UserError("keypoints: each image must be a JSON object with canvas_width, canvas_height and people")
    def dim(key: str, default: int) -> int:
        v = obj.get(key)
        return int(round(v)) if isinstance(v, (int, float)) and v >= 1 else default
    w, h = dim("canvas_width", size[0]), dim("canvas_height", size[1])
    people_json = obj.get("people") or []
    if not isinstance(people_json, list):
        raise g.UserError("keypoints: people must be a list")
    scale = (float(w), float(h)) if _normalised(people_json) else (1.0, 1.0)
    people = []
    for p in people_json:
        if not isinstance(p, dict):
            continue
        parts = {name: _points(p.get(key), n, scale) for key, name, n in PARTS}
        people.append(Person(**parts))
    return Frame(w, h, people)


def parse(text: str | None, size: tuple[int, int] = DEFAULT_SIZE) -> list[Frame]:
    """Keypoint value text -> frames (one per image). Empty text -> no frames."""
    if text is None or not str(text).strip():
        return []
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise g.UserError(f"keypoints are not JSON: {e}") from None
    items = data if isinstance(data, list) else [data]
    return [_frame(item, size) for item in items]


def _flat(a: np.ndarray) -> list[float]:
    if not np.any(a[:, 2] > 0):
        return []
    return [round(float(v), 3) for v in a.reshape(-1)]


def to_json(frame: Frame) -> dict:
    return {
        "version": 1.3,
        "canvas_width": int(frame.width),
        "canvas_height": int(frame.height),
        "people": [
            {
                "person_id": [-1],
                "pose_keypoints_2d": _flat(p.body),
                "face_keypoints_2d": _flat(p.face),
                "hand_left_keypoints_2d": _flat(p.left_hand),
                "hand_right_keypoints_2d": _flat(p.right_hand),
            }
            for p in frame.people
        ],
    }


def dumps(frames: list[Frame]) -> str:
    """One frame: its JSON object; a batch: a JSON array (the OpenPose (DWPose) node's convention)."""
    docs = [to_json(f) for f in frames]
    return json.dumps(docs[0] if len(docs) == 1 else docs, separators=(",", ":"))


def mirror(frame: Frame, person: int | None = None) -> Frame:
    """Mirror one person about their own centre, or every person about the canvas centre: x flips, right and left
    swap (body joints, hands, face landmarks)."""
    out = Frame(frame.width, frame.height, [])
    for i, p in enumerate(frame.people):
        if person is not None and i != person:
            out.people.append(p)
            continue
        vis = p.body[:, 2] > 0
        axis = float(p.body[vis, 0].mean()) if person is not None and vis.any() else frame.width / 2.0
        def flip(a: np.ndarray) -> np.ndarray:
            a = a.copy()
            on = a[:, 2] > 0
            a[on, 0] = 2.0 * axis - a[on, 0]
            return a
        body = flip(p.body)
        for a, b in BODY_PAIRS:
            body[[a, b]] = body[[b, a]]
        face = flip(p.face)[FACE_MIRROR]
        out.people.append(Person(body=body, face=face, left_hand=flip(p.right_hand), right_hand=flip(p.left_hand)))
    return out
