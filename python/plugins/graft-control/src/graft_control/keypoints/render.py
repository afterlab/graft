"""Keypoints drawn as an OpenPose control map (the colours the OpenPose ControlNets were trained on)."""

from __future__ import annotations

import numpy as np

from graft_control.keypoints.value import Frame
from graft_control.preprocess.dwpose import draw
from graft_control.preprocess.dwpose.keypoints import Person


def _scaled(p: Person, sx: float, sy: float) -> Person:
    def s(a: np.ndarray) -> np.ndarray:
        a = a.copy()
        a[:, 0] *= sx
        a[:, 1] *= sy
        return a
    return Person(body=s(p.body), face=s(p.face), left_hand=s(p.left_hand), right_hand=s(p.right_hand))


def render(frame: Frame, height: int, width: int, *, body: bool = True, hands: bool = True, face: bool = True) -> np.ndarray:
    """A `[height, width, 3]` uint8 RGB pose map; the frame's canvas is scaled to the output size."""
    sx, sy = width / max(1, frame.width), height / max(1, frame.height)
    people = [_scaled(p, sx, sy) for p in frame.people]
    return draw.draw(people, height, width, body=body, hands=hands, face=face)
