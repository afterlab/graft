"""OpenPose colour convention: coloured limbs and joints for the body, HSV-coloured bones with blue joints for the
hands, white dots for the face, on a black canvas."""

from __future__ import annotations

import colorsys
import math

import cv2
import numpy as np

from leaxer_control.preprocess.dwpose.keypoints import Person

LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (1, 0),
         (0, 14), (14, 16), (0, 15), (15, 17)]
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85),
          (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255),
          (255, 0, 170), (255, 0, 85)]
HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), (0, 13),
              (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


def _on(p: np.ndarray) -> bool:
    return bool(p[2] > 0)


def _body(canvas: np.ndarray, body: np.ndarray, k: float) -> None:
    layer = np.zeros_like(canvas)
    for (a, b), color in zip(LIMBS, COLORS):
        if not (_on(body[a]) and _on(body[b])):
            continue
        (x0, y0), (x1, y1) = body[a][:2], body[b][:2]
        length = math.hypot(x0 - x1, y0 - y1)
        angle = math.degrees(math.atan2(y0 - y1, x0 - x1))
        poly = cv2.ellipse2Poly((int((x0 + x1) / 2), int((y0 + y1) / 2)), (max(1, int(length / 2)), max(1, round(4 * k))), int(angle), 0, 360, 1)
        cv2.fillConvexPoly(layer, poly, color)
    canvas += (layer * 0.6).astype(np.uint8)
    for p, color in zip(body, COLORS):
        if _on(p):
            cv2.circle(canvas, (int(p[0]), int(p[1])), max(1, round(4 * k)), color, thickness=-1)


def _hand(canvas: np.ndarray, hand: np.ndarray, k: float) -> None:
    for i, (a, b) in enumerate(HAND_BONES):
        if _on(hand[a]) and _on(hand[b]):
            r, g, bl = colorsys.hsv_to_rgb(i / len(HAND_BONES), 1.0, 1.0)
            cv2.line(canvas, (int(hand[a][0]), int(hand[a][1])), (int(hand[b][0]), int(hand[b][1])), (int(r * 255), int(g * 255), int(bl * 255)),
                     thickness=max(1, round(2 * k)))
    for p in hand:
        if _on(p):
            cv2.circle(canvas, (int(p[0]), int(p[1])), max(1, round(4 * k)), (0, 0, 255), thickness=-1)


def _face(canvas: np.ndarray, face: np.ndarray, k: float) -> None:
    for p in face:
        if _on(p):
            cv2.circle(canvas, (int(p[0]), int(p[1])), max(1, round(3 * k)), (255, 255, 255), thickness=-1)


def draw(people: list[Person], height: int, width: int, *, body: bool, hands: bool, face: bool) -> np.ndarray:
    """A `[height, width, 3]` uint8 RGB pose image. Line widths grow with the canvas above 768 px so the drawing keeps its weight."""
    k = min(2.0, max(1.0, min(height, width) / 768.0))
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for p in people:
        if body:
            _body(canvas, p.body, k)
        if hands:
            _hand(canvas, p.left_hand, k)
            _hand(canvas, p.right_hand, k)
        if face:
            _face(canvas, p.face, k)
    return canvas
