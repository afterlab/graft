"""CPU check of the scribble post-processing: soft edges as HED and PiDiNet give them (ridges a few pixels wide, a circle and
two straight lines) become white strokes about three pixels wide, or one pixel with thin; nothing else turns white.

    python -m graft_control_dev.scribble_check
"""

from __future__ import annotations

import sys

import cv2
import numpy as np

from graft_control.preprocess.scribble import STROKE, scribble_from_edge, thin_strokes


def widths(strokes01: np.ndarray) -> np.ndarray:
    """Stroke width along each stroke: 2 * (distance to the background) - 1 on the stroke's centre line."""
    m = (strokes01 > 0.5).astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    return 2 * dist[thin_strokes(m * 255) > 0] - 1


def soft_edges(size: int = 512) -> np.ndarray:
    lines = np.zeros((size, size), np.uint8)
    cv2.circle(lines, (size // 2, size // 2), size // 4, 255, 1, cv2.LINE_AA)
    cv2.line(lines, (40, 60), (size - 40, 90), 255, 1, cv2.LINE_AA)
    cv2.line(lines, (60, size - 40), (90, 40), 255, 1, cv2.LINE_AA)
    ridge = cv2.GaussianBlur(lines.astype(np.float32), (0, 0), 3.0)
    return np.clip(ridge / ridge.max() * 1.2, 0.0, 1.0)


def problems() -> list[str]:
    found = []
    edge = soft_edges()
    for thin, want in ((False, STROKE), (True, 1)):
        out = scribble_from_edge(edge, 0.5, thin)
        w = widths(out)
        if w.size == 0:
            found.append(f"thin={thin}: no strokes")
            continue
        if abs(float(np.median(w)) - want) > 0.6 or float(np.percentile(w, 90)) > want + 1.5:
            found.append(f"thin={thin}: stroke width median {np.median(w):.1f}, p90 {np.percentile(w, 90):.1f} px (want about {want})")
        if bool((out[edge < 0.05] > 0).any()):
            found.append(f"thin={thin}: strokes where there is no edge")
    return found


if __name__ == "__main__":
    bad = problems()
    for line in bad:
        print("FAIL", line)
    print("ok" if not bad else f"{len(bad)} problem(s)")
    sys.exit(1 if bad else 0)
