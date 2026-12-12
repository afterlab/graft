"""Whole-body (133) keypoints regrouped into the OpenPose parts and written in OpenPose JSON.

Whole-body order: 0-16 COCO body, 17-22 feet, 23-90 face (68 points), 91-111 left hand, 112-132 right hand.
OpenPose body-18 order: nose, neck, right shoulder/elbow/wrist, left shoulder/elbow/wrist, right hip/knee/ankle,
left hip/knee/ankle, right eye, left eye, right ear, left ear. The neck is the shoulder midpoint.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

VISIBLE = 0.3
# OpenPose body index -> COCO index (neck is built from 5 and 6)
BODY_FROM_COCO = [0, None, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]


@dataclass
class Person:
    body: np.ndarray  # [18, 3] x, y, confidence (x = y = 0 and confidence 0 when not visible)
    face: np.ndarray  # [70, 3]
    left_hand: np.ndarray  # [21, 3]
    right_hand: np.ndarray  # [21, 3]


def _visible(xy: np.ndarray, score: np.ndarray) -> np.ndarray:
    out = np.concatenate((xy, score[:, None]), axis=1).astype(np.float32)
    out[score <= VISIBLE] = 0.0
    return out


def persons(kps: np.ndarray, scores: np.ndarray) -> list[Person]:
    """`[N, 133, 2]` and `[N, 133]` (image pixels) -> OpenPose-ordered people."""
    people = []
    for kp, sc in zip(kps, scores):
        body = np.zeros((18, 3), dtype=np.float32)
        for op, coco in enumerate(BODY_FROM_COCO):
            if coco is not None:
                body[op] = _visible(kp[coco : coco + 1], sc[coco : coco + 1])[0]
        if sc[5] > VISIBLE and sc[6] > VISIBLE:
            body[1] = (*((kp[5] + kp[6]) / 2), min(sc[5], sc[6]))
        face = np.zeros((70, 3), dtype=np.float32)  # the two pupils are not predicted
        face[:68] = _visible(kp[23:91], sc[23:91])
        people.append(Person(body, face, _visible(kp[91:112], sc[91:112]), _visible(kp[112:133], sc[112:133])))
    return people


def _flat(a: np.ndarray, scale: float) -> list[float]:
    f = a.copy()
    f[:, :2] *= scale
    return [round(float(v), 3) for v in f.reshape(-1)]


def openpose_json(people: list[Person], width: int, height: int, scale: float = 1.0, *, body: bool, hands: bool, face: bool) -> dict:
    """The OpenPose JSON of one image. Coordinates are multiplied by `scale` (analysis size -> image size); the parts
    that were switched off are empty lists, as in OpenPose when a part is disabled."""
    return {
        "version": 1.3,
        "canvas_width": width,
        "canvas_height": height,
        "people": [
            {
                "person_id": [-1],
                "pose_keypoints_2d": _flat(p.body, scale) if body else [],
                "face_keypoints_2d": _flat(p.face, scale) if face else [],
                "hand_left_keypoints_2d": _flat(p.left_hand, scale) if hands else [],
                "hand_right_keypoints_2d": _flat(p.right_hand, scale) if hands else [],
                "pose_keypoints_3d": [],
                "face_keypoints_3d": [],
                "hand_left_keypoints_3d": [],
                "hand_right_keypoints_3d": [],
            }
            for p in people
        ],
    }


def dumps(frames: list[dict]) -> str:
    """One image: its JSON object; a batch: a JSON array of them."""
    return json.dumps(frames[0] if len(frames) == 1 else frames, separators=(",", ":"))
