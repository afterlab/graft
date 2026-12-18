"""The xatlas run of `unwrap.uv_unwrap`, as a process of its own: `python _xatlas.py <folder>` reads `in.npz`, writes `out.npz`."""

import sys
from pathlib import Path

import numpy as np
import xatlas


def main(folder: Path) -> None:
    with np.load(folder / "in.npz") as given:
        pos, idx, nrm = given["pos"], given["idx"], given["nrm"] if "nrm" in given else None
        max_iterations, max_chart_area, resolution, padding, brute_force = given["options"].tolist()
    atlas = xatlas.Atlas()
    atlas.add_mesh(pos, idx, nrm)
    chart = xatlas.ChartOptions()
    chart.max_iterations = int(max_iterations)
    if max_chart_area > 0:
        chart.max_chart_area = max_chart_area
    pack = xatlas.PackOptions()
    pack.resolution = int(resolution)
    pack.padding = int(padding)
    pack.bilinear = True
    pack.bruteForce = bool(brute_force)
    atlas.generate(chart, pack)
    vmap, uv_idx, uvs = atlas.get_mesh(0)
    utilization = float(np.mean(atlas.utilization)) if np.size(atlas.utilization) else 0.0
    np.savez(folder / "out.npz", vmap=vmap, idx=uv_idx, uvs=np.asarray(uvs, dtype=np.float32), stats=np.array([atlas.chart_count, utilization]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
