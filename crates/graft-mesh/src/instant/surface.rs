//! The input surface: edge lengths, splitting of long edges, vertex normals with creases, vertex areas and links.
//!
//! Adapted from Instant Meshes, Copyright (c) 2015 Wenzel Jakob, Daniele Panozzo, Marco Tarini and Olga
//! Sorkine-Hornung (`LICENSE.txt` and `SOURCE.md` in this folder).

use crate::clean::{NONE, Piece, next, prev};
use crate::vec::{TINY, V3};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Which vertices a vertex is linked to, one run per vertex, each with a weight.
#[derive(Default)]
pub struct Links {
    pub starts: Vec<u32>,
    pub to: Vec<(u32, f32)>,
}

impl Links {
    pub fn from_runs(runs: Vec<Vec<(u32, f32)>>) -> Self {
        let mut links = Self::default();
        links.starts.reserve(runs.len() + 1);
        links.starts.push(0);
        links.to.reserve(runs.iter().map(Vec::len).sum());
        for run in runs {
            links.to.extend(run);
            links.starts.push(links.to.len() as u32);
        }
        links
    }

    pub fn of(&self, i: usize) -> &[(u32, f32)] {
        &self.to[self.starts[i] as usize..self.starts[i + 1] as usize]
    }
}

/// The mean and the greatest edge length.
pub fn edge_lengths(p: &Piece) -> (f32, f32) {
    let (mut sum, mut most) = (0.0f64, 0.0f32);
    for f in &p.faces {
        for k in 0..3 {
            let l = (p.vertices[f[k] as usize] - p.vertices[f[(k + 1) % 3] as usize]).norm();
            sum += f64::from(l);
            most = most.max(l);
        }
    }
    ((sum / (p.faces.len().max(1) * 3) as f64) as f32, most)
}

#[derive(PartialEq)]
struct Long(f32, u32);

impl Eq for Long {}
impl PartialOrd for Long {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Long {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0).then(o.1.cmp(&self.1))
    }
}

/// Halves the longest edge until none is longer than `limit`.
pub fn subdivide(p: &mut Piece, limit: f32, cancelled: &dyn Fn() -> bool) {
    let limit = limit * limit;
    let length = |p: &Piece, e: u32| {
        let f = p.faces[(e / 3) as usize];
        let k = (e % 3) as usize;
        (p.vertices[f[k] as usize] - p.vertices[f[(k + 1) % 3] as usize]).norm2()
    };
    let mut queue: BinaryHeap<Long> = (0..p.opposite.len() as u32)
        .filter(|&e| {
            let o = p.opposite[e as usize];
            o == NONE || o > e
        })
        .map(|e| Long(length(p, e), e))
        .filter(|l| l.0 > limit)
        .collect();
    let mut steps = 0u32;
    while let Some(Long(size, e0)) = queue.pop() {
        steps = steps.wrapping_add(1);
        if steps.is_multiple_of(1 << 16) && cancelled() {
            return;
        }
        if length(p, e0) != size {
            continue;
        }
        let e1 = p.opposite[e0 as usize];
        let edge = e1 == NONE;
        let f0 = e0 / 3;
        let at = |e: u32| p.faces[(e / 3) as usize][(e % 3) as usize];
        let (v0, v0p, v1) = (at(e0), at(prev(e0)), at(next(e0)));
        let vn = p.vertices.len() as u32;
        p.vertices
            .push((p.vertices[v0 as usize] + p.vertices[v1 as usize]) * 0.5);
        let (e0p, e0n) = (p.opposite[prev(e0) as usize], p.opposite[next(e0) as usize]);
        let mut touched = vec![f0];
        let join = |opposite: &mut Vec<u32>, a: u32, b: u32| {
            opposite[a as usize] = b;
            if b != NONE {
                opposite[b as usize] = a;
            }
        };
        //      v0            f0: vn, v0p, v0    f1: vn, v0, v1p
        // v1p  vn  v0p       f2: vn, v1p, v1    f3: vn, v1, v0p
        //      v1
        if edge {
            let f3 = p.faces.len() as u32;
            p.faces.push([vn, v1, v0p]);
            p.faces[f0 as usize] = [vn, v0p, v0];
            p.opposite.extend([NONE; 3]);
            let o = &mut p.opposite;
            join(o, 3 * f0, 3 * f3 + 2);
            join(o, 3 * f0 + 1, e0p);
            join(o, 3 * f3 + 1, e0n);
            join(o, 3 * f0 + 2, NONE);
            touched.push(f3);
        } else {
            let f1 = e1 / 3;
            let v1p = at(prev(e1));
            let (e1p, e1n) = (p.opposite[prev(e1) as usize], p.opposite[next(e1) as usize]);
            let f2 = p.faces.len() as u32;
            let f3 = f2 + 1;
            p.faces.push([vn, v1p, v1]);
            p.faces.push([vn, v1, v0p]);
            p.faces[f0 as usize] = [vn, v0p, v0];
            p.faces[f1 as usize] = [vn, v0, v1p];
            p.opposite.extend([NONE; 6]);
            let o = &mut p.opposite;
            join(o, 3 * f0, 3 * f3 + 2);
            join(o, 3 * f0 + 1, e0p);
            join(o, 3 * f3 + 1, e0n);
            join(o, 3 * f0 + 2, 3 * f1);
            join(o, 3 * f1 + 1, e1n);
            join(o, 3 * f1 + 2, 3 * f2);
            join(o, 3 * f2 + 1, e1p);
            join(o, 3 * f2 + 2, 3 * f3);
            touched.extend([f2, f1, f3]);
        }
        for f in touched {
            for e in 3 * f..3 * f + 3 {
                let l = length(p, e);
                if l > limit {
                    queue.push(Long(l, e));
                }
            }
        }
    }
}

/// Per vertex a half-edge that leaves it: on a boundary the first of its fan.
pub fn leaving(p: &Piece) -> Vec<u32> {
    let mut out = vec![NONE; p.vertices.len()];
    for (e, &v) in p.faces.iter().flatten().enumerate() {
        let e = e as u32;
        if out[v as usize] == NONE || p.opposite[prev(e) as usize] == NONE {
            out[v as usize] = e;
        }
    }
    out
}

/// Runs over the half-edges that leave a vertex, face by face around it, from `first`.
fn around(p: &Piece, first: u32) -> impl Iterator<Item = u32> {
    let mut at = first;
    let mut done = first == NONE;
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        let e = at;
        let o = p.opposite[e as usize];
        if o == NONE || next(o) == first {
            done = true;
        } else {
            at = next(o);
        }
        Some(e)
    })
}

/// An arc cosine good to a few thousandths, enough for weights.
fn fast_acos(x: f32) -> f32 {
    let a = x.abs();
    let r = ((-0.018_729_3 * a + 0.074_261_0) * a - 0.212_114_4) * a + 1.570_728_8;
    let r = r * (1.0 - a).max(0.0).sqrt();
    if x < 0.0 { std::f32::consts::PI - r } else { r }
}

/// Vertex normals (face normals weighted by their angle at the vertex) and which vertices lie on a crease: an
/// edge whose faces turn by more than `crease` degrees. A crease vertex takes the normal of one of its sides.
pub fn normals(p: &Piece, leaving: &[u32], crease: Option<f32>) -> (Vec<V3>, Vec<bool>) {
    let of_face: Vec<V3> = p
        .faces
        .par_iter()
        .map(|f| {
            let [a, b, c] = f.map(|i| p.vertices[i as usize]);
            (b - a).cross(c - a).unit()
        })
        .collect();
    let least = crease.map_or(f32::NEG_INFINITY, |a| {
        libm::cosf(a * (std::f32::consts::PI / 180.0))
    });
    let folds = |e: u32| {
        let o = p.opposite[e as usize];
        let (n, m) = (of_face[(e / 3) as usize], |o: u32| {
            of_face[(o / 3) as usize]
        });
        // A face without area has no direction to fold away from.
        o != NONE && n != V3::ZERO && m(o) != V3::ZERO && n.dot(m(o)) < least
    };
    let both: Vec<(V3, bool)> = (0..p.vertices.len())
        .into_par_iter()
        .map(|i| {
            let mut first = leaving[i];
            let mut creased = false;
            if crease.is_some() {
                // Start just after a crease, so the first side is a whole one.
                let after = around(p, first)
                    .filter(|&e| folds(e))
                    .map(|e| next(p.opposite[e as usize]))
                    .max();
                creased = after.is_some();
                let boundary = first != NONE && p.opposite[prev(first) as usize] == NONE;
                if let (Some(e), false) = (after, boundary) {
                    first = e;
                }
            }
            let mut n = V3::ZERO;
            for e in around(p, first) {
                let f = p.faces[(e / 3) as usize];
                let k = (e % 3) as usize;
                let a = p.vertices[f[(k + 1) % 3] as usize] - p.vertices[i];
                let b = p.vertices[f[(k + 2) % 3] as usize] - p.vertices[i];
                let angle = fast_acos((a.dot(b) / (a.norm2() * b.norm2()).sqrt()).clamp(-1.0, 1.0));
                if angle.is_finite() {
                    n += of_face[(e / 3) as usize] * angle;
                }
                if folds(e) {
                    break;
                }
            }
            let l = n.norm();
            (if l > TINY { n / l } else { V3::X }, creased)
        })
        .collect();
    both.into_iter().unzip()
}

/// The part of the surface nearest each vertex.
pub fn vertex_areas(p: &Piece, leaving: &[u32]) -> Vec<f32> {
    leaving
        .par_iter()
        .map(|&first| {
            around(p, first)
                .map(|e| {
                    let at =
                        |e: u32| p.vertices[p.faces[(e / 3) as usize][(e % 3) as usize] as usize];
                    let (v, vn, vp) = (at(e), at(next(e)), at(prev(e)));
                    let centre = (v + vp + vn) * (1.0 / 3.0);
                    let (a, b) = ((v + vp) * 0.5, (v + vn) * 0.5);
                    0.5 * ((v - a).cross(v - centre).norm() + (v - b).cross(v - centre).norm())
                })
                .sum()
        })
        .collect()
}

/// Every vertex with its neighbours, all with weight 1.
pub fn links(p: &Piece, leaving: &[u32]) -> Links {
    let runs = leaving
        .par_iter()
        .map(|&first| {
            let at = |e: u32| p.faces[(e / 3) as usize][(e % 3) as usize];
            let mut run = Vec::with_capacity(7);
            for (n, e) in around(p, first).enumerate() {
                if n == 0 {
                    run.push((at(prev(e)), 1.0));
                }
                let o = p.opposite[e as usize];
                if o == NONE || next(o) != first {
                    run.push((at(next(e)), 1.0));
                }
            }
            run
        })
        .collect();
    Links::from_runs(runs)
}
