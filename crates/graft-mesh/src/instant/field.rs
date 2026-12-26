//! Averaging directions and lattice positions of neighbours under their symmetries, and the solver that smooths both
//! fields from the coarsest level to the finest.
//!
//! Adapted from Instant Meshes, Copyright (c) 2015 Wenzel Jakob, Daniele Panozzo, Marco Tarini and Olga
//! Sorkine-Hornung (`LICENSE.txt` and `SOURCE.md` in this folder).

use super::hierarchy::{Hierarchy, Level};
use crate::remesh::Stop;
use crate::vec::{TINY, V3};
use rayon::prelude::*;

/// Sweeps per level.
const SWEEPS: usize = 6;
const HALF_SQRT3: f32 = 0.866_025_4;

/// The lattice of the output: squares (4-RoSy, 4-PoSy) or triangles (6-RoSy, 6-PoSy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lattice {
    Square,
    Triangle,
}

fn rotate60(d: V3, n: V3) -> V3 {
    n.cross(d) * HALF_SQRT3 + (d + n * n.dot(d)) * 0.5
}

/// `q` turned with the normal it is perpendicular to.
fn into_plane(q: V3, from: V3, to: V3) -> V3 {
    let cos = from.dot(to);
    if cos < 0.9999 {
        let axis = from.cross(to);
        let l = axis.norm2();
        if l > 0.0 {
            return q * cos + axis.cross(q) + axis * (axis.dot(q) * (1.0 - cos) / l);
        }
    }
    q
}

/// The point nearest both `p0` and `p1` that lies in both of their tangent planes.
fn middle(p0: V3, n0: V3, p1: V3, n1: V3) -> V3 {
    let (n0p0, n0p1) = (n0.dot(p0), n0.dot(p1));
    let (n1p0, n1p1) = (n1.dot(p0), n1.dot(p1));
    let n0n1 = n0.dot(n1);
    let denom = 1.0 / (1.0 - n0n1 * n0n1 + 1e-4);
    let l0 = 2.0 * (n0p1 - n0p0 - n0n1 * (n1p0 - n1p1)) * denom;
    let l1 = 2.0 * (n1p0 - n1p1 - n0n1 * (n0p1 - n0p0)) * denom;
    (p0 + p1) * 0.5 - (n0 * l0 + n1 * l1) * 0.25
}

impl Lattice {
    /// The second axis of the lattice beside `q`.
    fn beside(self, q: V3, n: V3) -> V3 {
        match self {
            Self::Square => n.cross(q),
            Self::Triangle => rotate60(q, n),
        }
    }

    /// The directions `q` stands for, without their opposites.
    fn axes(self, q: V3, n: V3) -> ([V3; 3], usize) {
        match self {
            Self::Square => ([q, n.cross(q), V3::ZERO], 2),
            Self::Triangle => ([rotate60(q, -n), q, rotate60(q, n)], 3),
        }
    }

    /// The indices of the axes of two directions that agree best, and whether the second is reversed.
    fn best_axes(self, q0: V3, n0: V3, q1: V3, n1: V3) -> (usize, usize, bool, V3, V3) {
        let (a, n) = self.axes(q0, n0);
        let (b, _) = self.axes(q1, n1);
        let (mut best, mut at) = (f32::NEG_INFINITY, (0, 0));
        for (i, x) in a[..n].iter().enumerate() {
            for (j, y) in b[..n].iter().enumerate() {
                let score = x.dot(*y).abs();
                if score > best {
                    best = score;
                    at = (i, j);
                }
            }
        }
        let (x, y) = (a[at.0], b[at.1]);
        (at.0, at.1, x.dot(y) < 0.0, x, y)
    }

    /// Two directions as their best agreeing representatives, compared in space.
    pub fn directions(self, q0: V3, n0: V3, q1: V3, n1: V3) -> (V3, V3) {
        let (_, _, back, x, y) = self.best_axes(q0, n0, q1, n1);
        (x, if back { -y } else { y })
    }

    /// The same with the second direction first turned into the first one's plane, which leaves the first as it is.
    pub fn directions_intrinsic(self, q0: V3, n0: V3, q1: V3, n1: V3) -> (V3, V3) {
        let (b, n) = self.axes(into_plane(q1, n1, n0), n0);
        let best = (0..n)
            .rev()
            .max_by(|&i, &j| b[i].dot(q0).abs().total_cmp(&b[j].dot(q0).abs()))
            .unwrap_or(0);
        (q0, b[best] * 1f32.copysign(b[best].dot(q0)))
    }

    /// How many sixths or quarters of a turn lie between two directions.
    fn turns(self, q0: V3, n0: V3, q1: V3, n1: V3) -> i32 {
        let (i, j, back, _, _) = self.best_axes(q0, n0, q1, n1);
        let half = match self {
            Self::Square => 2,
            Self::Triangle => 3,
        };
        j as i32 - i as i32 + if back { half } else { 0 }
    }

    /// The lattice cell of `p` in the lattice through `o`.
    fn cell(self, o: V3, q: V3, n: V3, p: V3, inv: f32) -> (f32, f32) {
        let t = self.beside(q, n);
        let d = p - o;
        let (a, b) = (q.dot(d), t.dot(d));
        match self {
            Self::Square => ((a * inv).floor(), (b * inv).floor()),
            Self::Triangle => (
                ((4.0 * a - 2.0 * b) * (1.0 / 3.0) * inv).floor(),
                ((-2.0 * a + 4.0 * b) * (1.0 / 3.0) * inv).floor(),
            ),
        }
    }

    /// The lattice point of the lattice through `o` nearest `p`.
    pub fn round(self, o: V3, q: V3, n: V3, p: V3, scale: f32, inv: f32) -> V3 {
        let t = self.beside(q, n);
        match self {
            Self::Square => {
                let d = p - o;
                o + q * (q.dot(d) * inv).round() * scale + t * (t.dot(d) * inv).round() * scale
            }
            Self::Triangle => {
                let (u, v) = self.cell(o, q, n, p, inv);
                let (mut best, mut at) = (f32::INFINITY, o);
                for i in 0..4u8 {
                    let c = o + (q * (u + f32::from(i & 1)) + t * (v + f32::from(i >> 1))) * scale;
                    let cost = (c - p).norm2();
                    if cost < best {
                        best = cost;
                        at = c;
                    }
                }
                at
            }
        }
    }

    /// The pair of lattice points of two vertices that lie closest together between them: their steps from
    /// `o0` and `o1`, the points themselves and their squared distance.
    pub fn meet(
        self,
        (p0, n0, q0, o0): (V3, V3, V3, V3),
        (p1, n1, q1, o1): (V3, V3, V3, V3),
        scale: f32,
        inv: f32,
    ) -> Meeting {
        let (t0, t1) = (self.beside(q0, n0), self.beside(q1, n1));
        let m = middle(p0, n0, p1, n1);
        let (a, b) = (self.cell(o0, q0, n0, m, inv), self.cell(o1, q1, n1, m, inv));
        let corner = |o: V3, q: V3, t: V3, c: (f32, f32), i: u8| {
            let step = (c.0 + f32::from(i & 1), c.1 + f32::from(i >> 1));
            (step, o + (q * step.0 + t * step.1) * scale)
        };
        let mut best = Meeting {
            step0: (0.0, 0.0),
            step1: (0.0, 0.0),
            at0: o0,
            at1: o1,
            error: f32::INFINITY,
        };
        for i in 0..4 {
            let (step0, at0) = corner(o0, q0, t0, a, i);
            for j in 0..4 {
                let (step1, at1) = corner(o1, q1, t1, b, j);
                let error = (at0 - at1).norm2();
                if error < best.error {
                    best = Meeting {
                        step0,
                        step1,
                        at0,
                        at1,
                        error,
                    };
                }
            }
        }
        best
    }

    /// Two lattice points for the solver, the second lattice first turned into the first one's plane.
    fn meet_intrinsic(
        self,
        (p0, n0, _, o0): (V3, V3, V3, V3),
        (p1, n1, q1, o1): (V3, V3, V3, V3),
        scale: f32,
        inv: f32,
    ) -> (V3, V3) {
        let m = middle(p0, n0, p1, n1);
        let (q, o) = (into_plane(q1, n1, n0), into_plane(o1 - m, n1, n0) + m);
        (o0, self.round(o, q, n0, o0, scale, inv))
    }
}

pub struct Meeting {
    pub step0: (f32, f32),
    pub step1: (f32, f32),
    pub at0: V3,
    pub at1: V3,
    pub error: f32,
}

/// Runs `solve` for every vertex, one colour after the other: vertices of one colour are not neighbours, so the
/// order inside a colour (and the number of threads) does not matter.
fn sweep(level: &Level, field: &mut [V3], solve: impl Fn(&[V3], usize) -> V3 + Sync) {
    for phase in &level.phases {
        let now: &[V3] = field;
        let new: Vec<V3> = phase
            .par_iter()
            .with_min_len(256)
            .map(|&i| solve(now, i as usize))
            .collect();
        for (&i, v) in phase.iter().zip(new) {
            field[i as usize] = v;
        }
    }
}

/// Smooths the direction field; `step` hears after each sweep how many vertices it covered.
pub fn solve_directions(
    h: &mut Hierarchy,
    lattice: Lattice,
    intrinsic: bool,
    step: &mut dyn FnMut(usize) -> Result<(), Stop>,
) -> Result<(), Stop> {
    let agree = |a, b, c, d| {
        if intrinsic {
            lattice.directions_intrinsic(a, b, c, d)
        } else {
            lattice.directions(a, b, c, d)
        }
    };
    for l in (0..h.levels.len()).rev() {
        for _ in 0..SWEEPS {
            let level = &h.levels[l];
            let n = &level.normals;
            sweep(level, &mut h.directions[l], |q, i| {
                let mut sum = q[i];
                let mut weights = 0.0f32;
                for &(j, w) in level.links.of(i) {
                    let j = j as usize;
                    let (a, b) = agree(sum, n[i], q[j], n[j]);
                    sum = (a * weights + b * w).off(n[i]);
                    weights += w;
                    let l = sum.norm();
                    if l > TINY {
                        sum = sum / l;
                    }
                }
                if let Some(c) = level.bound.as_ref().and_then(|c| c[i]) {
                    let (_, b) = agree(sum, n[i], c.along, n[i]);
                    sum = b.off(n[i]).unit();
                }
                if weights > 0.0 { sum } else { q[i] }
            });
            step(level.vertices.len())?;
        }
        if l > 0 {
            let finer = &h.levels[l - 1];
            let (below, here) = h.directions.split_at_mut(l);
            for (coarse, two) in h.levels[l].made_of.iter().enumerate() {
                for &i in two.iter().filter(|&&i| i != u32::MAX) {
                    below[l - 1][i as usize] = here[0][coarse].off(finer.normals[i as usize]);
                }
            }
        }
    }
    // The solution on the finest level, brought back up: the position solver uses it on every level.
    for l in 1..h.levels.len() {
        let finer = &h.levels[l - 1];
        let (below, here) = h.directions.split_at_mut(l);
        let q = &below[l - 1];
        for (i, &[a, b]) in h.levels[l].made_of.iter().enumerate() {
            let (a, b) = (a as usize, b as usize);
            let sum = if b == u32::MAX as usize {
                q[a]
            } else {
                let (x, y) = lattice.directions(q[a], finer.normals[a], q[b], finer.normals[b]);
                x + y
            };
            here[0][i] = sum.off(h.levels[l].normals[i]).unit();
        }
    }
    Ok(())
}

/// Smooths the position field on the solved directions.
pub fn solve_positions(
    h: &mut Hierarchy,
    lattice: Lattice,
    intrinsic: bool,
    scale: f32,
    step: &mut dyn FnMut(usize) -> Result<(), Stop>,
) -> Result<(), Stop> {
    let inv = 1.0 / scale;
    for l in (0..h.levels.len()).rev() {
        for _ in 0..SWEEPS {
            let level = &h.levels[l];
            let (v, n) = (&level.vertices, &level.normals);
            let q = &h.directions[l];
            sweep(level, &mut h.positions[l], |o, i| {
                let q_i = q[i].unit();
                let mut sum = o[i];
                let mut weights = 0.0f32;
                for &(j, w) in level.links.of(i) {
                    let j = j as usize;
                    let one = (v[i], n[i], q_i, sum);
                    let two = (v[j], n[j], q[j].unit(), o[j]);
                    let (a, b) = if intrinsic {
                        lattice.meet_intrinsic(one, two, scale, inv)
                    } else {
                        let m = lattice.meet(one, two, scale, inv);
                        (m.at0, m.at1)
                    };
                    sum = a * weights + b * w;
                    weights += w;
                    if weights > TINY {
                        sum = sum / weights;
                    }
                    sum -= n[i] * n[i].dot(sum - v[i]);
                }
                if let Some(c) = level.bound.as_ref().and_then(|c| c[i]) {
                    sum += (c.at - sum).off(c.along);
                    sum -= n[i] * n[i].dot(sum - v[i]);
                }
                if weights > 0.0 {
                    lattice.round(sum, q_i, n[i], v[i], scale, inv)
                } else {
                    o[i]
                }
            });
            step(level.vertices.len())?;
        }
        if l > 0 {
            let finer = &h.levels[l - 1];
            let (below, here) = h.positions.split_at_mut(l);
            for (coarse, two) in h.levels[l].made_of.iter().enumerate() {
                for &i in two.iter().filter(|&&i| i != u32::MAX) {
                    let i = i as usize;
                    let (o, n) = (here[0][coarse], finer.normals[i]);
                    below[l - 1][i] = o - n * n.dot(o - finer.vertices[i]);
                }
            }
        }
    }
    Ok(())
}

/// How many triangles the direction field turns around in.
pub fn singularities(h: &Hierarchy, faces: &[[u32; 3]], lattice: Lattice) -> usize {
    let (n, q) = (&h.levels[0].normals, &h.directions[0]);
    let all = match lattice {
        Lattice::Square => 4,
        Lattice::Triangle => 6,
    };
    faces
        .par_iter()
        .filter(|f| {
            let turns: i32 = (0..3)
                .map(|k| {
                    let (i, j) = (f[k] as usize, f[(k + 1) % 3] as usize);
                    lattice.turns(q[i], n[i], q[j], n[j])
                })
                .sum();
            matches!(turns.rem_euclid(all), 1) || turns.rem_euclid(all) == all - 1
        })
        .count()
}
