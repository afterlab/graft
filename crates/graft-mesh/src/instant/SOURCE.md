# Instant Meshes in graft-mesh: sources

Adapted to Rust from wjakob/instant-meshes (GitHub, commit 7b3160864a2e1025af498c84cfed91cbfb613698), the code of
"Instant Field-Aligned Meshes" (Jakob, Tarini, Panozzo, Sorkine-Hornung, SIGGRAPH Asia 2015). Its licence is copied in
[LICENSE.txt](LICENSE.txt).

| File | Adapted from |
|---|---|
| `surface.rs` | `subdivide.cpp`, `dedge.cpp`, `adjacency.cpp`, `normal.cpp`, `meshstats.cpp` |
| `hierarchy.rs` | `hierarchy.cpp` and the random stream of `ext/pcg32` |
| `field.rs` | `field.cpp` |
| `extract.rs` | `extract.cpp`, `cleanup.cpp`, the smoothing and projection of `batch.cpp` |

Not ported: the window, strokes and the viewer, point clouds, 2-way symmetric directions, frozen solves.

Changes from upstream:
- Quads only: the release's batch mode subdivides after the lattice is made, so it gives about four times the faces asked
  for. Here the lattice is twice as wide first, so the output meets the target.
- The input is cleaned first (`../clean.rs`): vertices are welded, degenerate and repeated faces dropped, edges with more
  than two faces taken apart instead of losing their faces, and each piece is remeshed on its own. A piece too small for the
  lattice is remeshed with a finer one.
- A closed piece has its holes filled whatever their size, and comes out closed; the release fills holes of fewer than seven
  sides. A piece thinner than the lattice, of which the release leaves little or nothing, keeps its own faces.
- On the coarser levels a boundary's offset is taken from the vertex itself, not from its neighbour's position.
- The sine, cosine, exponential and power come from the `libm` crate, so deterministic mode gives the same bits on every
  system and with any number of threads. Without it only the colouring depends on the threads.
