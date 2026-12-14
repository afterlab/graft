"""The InstantID keypoint map: the five face keypoints drawn as the release's pipeline draws them (`draw_kps`): four
limbs from the eyes and mouth corners to the nose as filled ellipses (half length x 4 px) at 60 %, then a 10 px disc per
keypoint, colours red, green, blue, yellow, magenta (RGB) by keypoint index, on black."""

from __future__ import annotations

import math

import cv2
import numpy as np

COLORS = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
LIMBS = [(0, 2), (1, 2), (3, 2), (4, 2)]
STICK = 4
RADIUS = 10


def draw(kps: np.ndarray, height: int, width: int) -> np.ndarray:
    """`[5, 2]` keypoints in pixels -> `[height, width, 3]` uint8 RGB map."""
    out = np.zeros((height, width, 3), dtype=np.float64)
    for a, b in LIMBS:
        x, y = kps[[a, b], 0], kps[[a, b], 1]
        length = float(np.hypot(x[0] - x[1], y[0] - y[1]))
        angle = math.degrees(math.atan2(y[0] - y[1], x[0] - x[1]))
        poly = cv2.ellipse2Poly((int(np.mean(x)), int(np.mean(y))), (int(length / 2), STICK), int(angle), 0, 360, 1)
        out = cv2.fillConvexPoly(out.copy(), poly, COLORS[a])
    out = (out * 0.6).astype(np.uint8)
    for i, (x, y) in enumerate(kps):
        out = cv2.circle(out.copy(), (int(x), int(y)), RADIUS, COLORS[i], -1)
    return out
