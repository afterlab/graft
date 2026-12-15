"""CPU check of the normal map: a tilted plane gives one flat colour (no contour lines), from a float depth map and from an 8-bit
one, and the colours follow the convention (controlnet: red = facing left, green = facing up).

    python -m graft_control_dev.normal_check
"""

from __future__ import annotations

import sys

import numpy as np

from graft_control.preprocess.normal import normal_frames

SIZE = 512


def problems() -> list[str]:
    found = []
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / (SIZE - 1)
    for name, depth in (("rises to the right", 0.2 + 0.4 * x), ("rises downward", 0.2 + 0.4 * y)):
        for bits, d in (("float", depth), ("8-bit", np.round(depth * 255.0).astype(np.float32) / 255.0)):
            maps = {k: normal_frames(d[None], 1.0, k, SIZE)[0, 64:-64, 64:-64].astype(np.float32) for k in ("controlnet", "opengl", "directx")}
            spread = float(maps["controlnet"].std(axis=(0, 1)).max())
            if spread > 3.0:
                found.append(f"{name}, {bits}: the plane is not one colour (standard deviation {spread:.1f} levels)")
            r, g, b = (maps["controlnet"] - 127.5).mean(axis=(0, 1))
            side = r if "right" in name else g  # nearer to the right faces left; nearer below faces up
            if side < 20 or b < 60:
                found.append(f"{name}, {bits}: controlnet colour {r:.0f} {g:.0f} {b:.0f} is not left / up")
            for other, flips in (("opengl", (-1, 1)), ("directx", (-1, -1))):
                want = np.array([r * flips[0], g * flips[1], b])
                got = (maps[other] - 127.5).mean(axis=(0, 1))
                if np.abs(want - got).max() > 2.0:
                    found.append(f"{name}, {bits}: {other} is {got.round()} (want {want.round()})")
    return found


if __name__ == "__main__":
    bad = problems()
    for line in bad:
        print("FAIL", line)
    print("ok" if not bad else f"{len(bad)} problem(s)")
    sys.exit(1 if bad else 0)
