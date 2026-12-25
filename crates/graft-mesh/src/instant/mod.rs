//! Instant Field-Aligned Meshes (Jakob, Tarini, Panozzo, Sorkine-Hornung, SIGGRAPH Asia 2015) for one piece of
//! surface: a smooth field of directions, a smooth field of lattice positions on it, and the faces between them.
//!
//! Adapted from Instant Meshes, Copyright (c) 2015 Wenzel Jakob, Daniele Panozzo, Marco Tarini and Olga
//! Sorkine-Hornung (`LICENSE.txt` and `SOURCE.md` in this folder).

mod extract;
pub mod field;
mod hierarchy;
mod surface;

use crate::bvh::Bvh;
use crate::clean::{NONE, Piece, next};
use crate::remesh::{Polys, Settings, Stop};
use crate::vec::V3;
use field::Lattice;
use hierarchy::{Bound, Hierarchy, Level};

/// The output of one piece.
#[derive(Default)]
pub struct Out {
    pub vertices: Vec<V3>,
    pub faces: Polys,
    pub singularities: usize,
}

/// Remeshes one piece with lattice steps of `scale`; `quads` splits every face into quads at the end (edges of half
/// that length). `tell` hears how much of the work a step did (all steps together 1) and what comes next.
pub fn remesh(
    mut piece: Piece,
    scale: f32,
    lattice: Lattice,
    quads: bool,
    settings: &Settings,
    cancelled: &(dyn Fn() -> bool + Sync),
    tell: &(dyn Fn(f32, &'static str) + Sync),
) -> Result<Out, Stop> {
    let check = || {
        if cancelled() {
            Err(Stop::Cancelled)
        } else {
            Ok(())
        }
    };
    let (mean, most) = surface::edge_lengths(&piece);
    if most * 2.0 > scale || most > mean * 2.0 {
        surface::subdivide(&mut piece, (scale / 2.0).min(mean * 2.0), cancelled);
    }
    check()?;
    let leaving = surface::leaving(&piece);
    let (normals, creased) = surface::normals(&piece, &leaving, settings.crease_angle);
    let bound = settings.align_to_boundaries.then(|| boundary(&piece));
    let finest = Level {
        areas: surface::vertex_areas(&piece, &leaving),
        links: surface::links(&piece, &leaving),
        vertices: piece.vertices.clone(),
        normals,
        bound,
        ..Level::default()
    };
    tell(0.1, "building levels");
    let mut h = Hierarchy::new(
        finest,
        settings.deterministic,
        settings.seed,
        scale,
        lattice,
        &check,
    )?;
    tell(0.1, "directions");
    let all = (h.size() * 6) as f32;
    let mut step = |n: usize| {
        tell(0.3 * n as f32 / all, "directions");
        check()
    };
    field::solve_directions(&mut h, lattice, settings.intrinsic, &mut step)?;
    let singularities = field::singularities(&h, &piece.faces, lattice);
    let mut step = |n: usize| {
        tell(0.3 * n as f32 / all, "positions");
        check()
    };
    field::solve_positions(&mut h, lattice, settings.intrinsic, scale, &mut step)?;
    tell(0.0, "faces");
    let mut g = extract::graph(&h, lattice, scale, &creased, &check)?;
    drop(h);
    let mut faces = extract::faces(&mut g, lattice, piece.closed());
    extract::part_fans(&mut g, &mut faces);
    if quads {
        faces = extract::to_quads(&mut g, &faces);
    }
    tell(0.1, "smoothing");
    check()?;
    if settings.smooth_iterations > 0 {
        let tree = Bvh::new(&piece.vertices, &piece.faces);
        extract::smooth(
            &mut g,
            &faces,
            &tree,
            scale,
            settings.smooth_iterations,
            &mut || check(),
        )?;
    }
    tell(0.1, "smoothing");
    Ok(Out {
        vertices: g.at,
        faces,
        singularities,
    })
}

/// The faces of a piece as they are, for one that is too thin for any lattice; `quads` splits each into three quads.
pub fn as_it_is(piece: &Piece, quads: bool) -> Out {
    let mut faces = Polys::default();
    for f in &piece.faces {
        faces.push(f);
    }
    let mut g = extract::Graph {
        beside: Vec::new(),
        normals: vec![V3::ZERO; piece.vertices.len()],
        fixed: vec![false; piece.vertices.len()],
        at: piece.vertices.clone(),
    };
    if quads {
        faces = extract::to_quads(&mut g, &faces);
    }
    Out {
        vertices: g.at,
        faces,
        singularities: 0,
    }
}

/// The boundary line through every boundary vertex.
fn boundary(p: &Piece) -> Vec<Option<Bound>> {
    let mut out = vec![None; p.vertices.len()];
    for e in (0..p.opposite.len() as u32).filter(|&e| p.opposite[e as usize] == NONE) {
        let [a, b] = [e, next(e)].map(|e| p.faces[(e / 3) as usize][(e % 3) as usize] as usize);
        let edge = p.vertices[b] - p.vertices[a];
        if edge.norm2() > 0.0 {
            let along = edge.unit();
            for i in [a, b] {
                out[i] = Some(Bound {
                    at: p.vertices[i],
                    along,
                });
            }
        }
    }
    out
}
