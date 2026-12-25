//! The surface on coarser and coarser levels (neighbours merged two by two), with the vertices of every level
//! coloured so that no two neighbours share a colour, and the random start of both fields.
//!
//! Adapted from Instant Meshes, Copyright (c) 2015 Wenzel Jakob, Daniele Panozzo, Marco Tarini and Olga
//! Sorkine-Hornung (`LICENSE.txt` and `SOURCE.md` in this folder).

use super::field::Lattice;
use super::surface::Links;
use crate::remesh::Stop;
use crate::vec::{TINY, V3};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};

const DEPTH: usize = 25;
const NONE: u32 = u32::MAX;

/// A line a vertex is held to: the boundary it lies on.
#[derive(Clone, Copy, Debug)]
pub struct Bound {
    pub at: V3,
    pub along: V3,
}

#[derive(Default)]
pub struct Level {
    pub vertices: Vec<V3>,
    pub normals: Vec<V3>,
    pub areas: Vec<f32>,
    pub links: Links,
    /// The vertices by colour.
    pub phases: Vec<Vec<u32>>,
    /// The one or two vertices of the finer level each vertex was made of (none on the finest).
    pub made_of: Vec<[u32; 2]>,
    /// Boundary lines, when the output is aligned to boundaries.
    pub bound: Option<Vec<Option<Bound>>>,
}

pub struct Hierarchy {
    pub levels: Vec<Level>,
    pub directions: Vec<Vec<V3>>,
    pub positions: Vec<Vec<V3>>,
}

impl Hierarchy {
    pub fn new(
        mut finest: Level,
        deterministic: bool,
        seed: u64,
        scale: f32,
        lattice: Lattice,
        check: &dyn Fn() -> Result<(), Stop>,
    ) -> Result<Self, Stop> {
        let colour = |links: &Links, n: usize| {
            if deterministic {
                colours_in_order(links, n, seed)
            } else {
                colours_at_once(links, n)
            }
        };
        finest.phases = colour(&finest.links, finest.vertices.len());
        let mut levels = vec![finest];
        for _ in 0..DEPTH {
            check()?;
            let fine = &levels[levels.len() - 1];
            let mut coarse = coarser(fine, scale, lattice);
            if coarse.vertices.len() == fine.vertices.len() {
                break;
            }
            coarse.phases = colour(&coarse.links, coarse.vertices.len());
            let done = coarse.vertices.len() == 1;
            levels.push(coarse);
            if done {
                break;
            }
        }
        let start = |random: fn(&mut Pcg32, V3, V3, V3, f32) -> V3| -> Vec<Vec<V3>> {
            levels
                .iter()
                .map(|l| {
                    let mut rng = Pcg32::new(seed);
                    let pairs = l.vertices.iter().zip(&l.normals);
                    pairs
                        .map(|(&v, &n)| {
                            let (s, t) = tangents(n);
                            random(&mut rng, v, s, t, scale)
                        })
                        .collect()
                })
                .collect()
        };
        let directions = start(|rng, _, s, t, _| {
            let angle = rng.unit() * 2.0 * std::f32::consts::PI;
            s * libm::cosf(angle) + t * libm::sinf(angle)
        });
        let positions = start(|rng, v, s, t, scale| {
            let (x, y) = (rng.unit() * 2.0 - 1.0, rng.unit() * 2.0 - 1.0);
            v + (s * x + t * y) * scale
        });
        Ok(Self {
            levels,
            directions,
            positions,
        })
    }

    pub fn size(&self) -> usize {
        self.levels.iter().map(|l| l.vertices.len()).sum()
    }
}

/// Two unit vectors that span the plane of the unit normal `n`.
pub fn tangents(n: V3) -> (V3, V3) {
    let c = if n.0.abs() > n.1.abs() {
        let inv = 1.0 / (n.0 * n.0 + n.2 * n.2).sqrt();
        V3(n.2 * inv, 0.0, -n.0 * inv)
    } else {
        let inv = 1.0 / (n.1 * n.1 + n.2 * n.2).sqrt();
        V3(0.0, n.2 * inv, -n.1 * inv)
    };
    (c.cross(n), c)
}

/// The next level: linked vertices merged two by two, those with like normals and unlike areas first.
fn coarser(fine: &Level, scale: f32, lattice: Lattice) -> Level {
    let (v, n, a) = (&fine.vertices, &fine.normals, &fine.areas);
    let mut entries: Vec<(f32, u32, u32)> = (0..v.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            fine.links.of(i).iter().map(move |&(j, _)| {
                let k = j as usize;
                let ratio = if a[i] > a[k] {
                    a[i] / a[k]
                } else {
                    a[k] / a[i]
                };
                (n[i].dot(n[k]) * ratio, i as u32, j)
            })
        })
        .collect();
    entries.par_sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut merged = vec![false; v.len()];
    let mut made_of: Vec<[u32; 2]> = Vec::with_capacity(v.len() / 2 + 1);
    for &(_, i, j) in &entries {
        if i != j && !merged[i as usize] && !merged[j as usize] {
            merged[i as usize] = true;
            merged[j as usize] = true;
            made_of.push([i, j]);
        }
    }
    drop(entries);
    made_of.extend(
        (0..v.len() as u32)
            .filter(|&i| !merged[i as usize])
            .map(|i| [i, NONE]),
    );
    let mut into = vec![0u32; v.len()];
    for (c, two) in made_of.iter().enumerate() {
        for &i in two.iter().filter(|&&i| i != NONE) {
            into[i as usize] = c as u32;
        }
    }
    let mut out = Level::default();
    for &[i, j] in &made_of {
        let i = i as usize;
        if j == NONE {
            out.vertices.push(v[i]);
            out.normals.push(n[i]);
            out.areas.push(a[i]);
            continue;
        }
        let j = j as usize;
        let sum = a[i] + a[j];
        out.vertices.push(if sum > TINY {
            (v[i] * a[i] + v[j] * a[j]) / sum
        } else {
            (v[i] + v[j]) * 0.5
        });
        let normal = n[i] * a[i] + n[j] * a[j];
        let l = normal.norm();
        out.normals.push(if l > TINY { normal / l } else { V3::X });
        out.areas.push(sum);
    }
    let runs = made_of
        .par_iter()
        .enumerate()
        .map(|(c, two)| {
            let mut run: Vec<(u32, f32)> = two
                .iter()
                .filter(|&&i| i != NONE)
                .flat_map(|&i| fine.links.of(i as usize))
                .map(|&(j, w)| (into[j as usize], w))
                .filter(|&(j, _)| j != c as u32)
                .collect();
            run.sort_by_key(|&(j, _)| j);
            run.dedup_by(|next, kept| {
                let same = next.0 == kept.0;
                if same {
                    kept.1 += next.1;
                }
                same
            });
            run
        })
        .collect();
    out.links = Links::from_runs(runs);
    out.bound = fine.bound.as_ref().map(|bound| {
        made_of
            .iter()
            .enumerate()
            .map(|(c, &[i, j])| {
                let i = i as usize;
                let other = (j != NONE).then_some(j as usize);
                let mut b = match (bound[i], other.and_then(|j| bound[j])) {
                    (None, b) => b?,
                    (Some(b), None) => b,
                    (Some(x), Some(y)) => {
                        let j = j as usize;
                        let (p, q) = lattice.directions(x.along, n[i], y.along, n[j]);
                        let one = (v[i], n[i], x.along, x.at);
                        let two = (v[j], n[j], y.along, y.at);
                        let m = lattice.meet(one, two, scale, 1.0 / scale);
                        Bound {
                            at: (m.at0 + m.at1) * 0.5,
                            along: p + q,
                        }
                    }
                };
                let normal = out.normals[c];
                b.along = b.along.off(normal).unit();
                b.at -= normal * normal.dot(b.at - out.vertices[c]);
                Some(b)
            })
            .collect()
    });
    out.made_of = made_of;
    out
}

fn by_colour(colour: impl Iterator<Item = u32>) -> Vec<Vec<u32>> {
    let mut phases: Vec<Vec<u32>> = Vec::new();
    for (i, c) in colour.enumerate() {
        if phases.len() <= c as usize {
            phases.resize_with(c as usize + 1, Vec::new);
        }
        phases[c as usize].push(i as u32);
    }
    phases
}

/// The smallest colour no neighbour of `i` has.
fn free_colour(links: &Links, i: usize, of: impl Fn(u32) -> u32, taken: &mut Vec<bool>) -> u32 {
    taken.clear();
    for &(j, _) in links.of(i) {
        let c = of(j);
        if c != NONE && j as usize != i {
            if taken.len() <= c as usize {
                taken.resize(c as usize + 1, false);
            }
            taken[c as usize] = true;
        }
    }
    taken.iter().position(|t| !t).unwrap_or(taken.len()) as u32
}

/// Colours the vertices one after the other in a shuffled order: the same on every run.
fn colours_in_order(links: &Links, n: usize, seed: u64) -> Vec<Vec<u32>> {
    let mut order: Vec<u32> = (0..n as u32).collect();
    let mut rng = Pcg32::new(seed);
    for i in (1..n).rev() {
        order.swap(i, rng.below(i as u32 + 1) as usize);
    }
    let mut colour = vec![NONE; n];
    let mut taken = Vec::new();
    for i in order {
        colour[i as usize] = free_colour(links, i as usize, |j| colour[j as usize], &mut taken);
    }
    by_colour(colour.into_iter())
}

/// Colours all vertices at once and again those that chose the same colour as a neighbour in the same moment:
/// faster on large meshes, and which colours come out depends on the timing of the threads.
fn colours_at_once(links: &Links, n: usize) -> Vec<Vec<u32>> {
    let colour: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(NONE)).collect();
    let of = |j: u32| colour[j as usize].load(Ordering::Relaxed);
    let mut open: Vec<u32> = (0..n as u32).collect();
    while !open.is_empty() {
        open.par_iter()
            .with_min_len(512)
            .for_each_init(Vec::new, |taken, &i| {
                let c = free_colour(links, i as usize, of, taken);
                colour[i as usize].store(c, Ordering::Relaxed);
            });
        // Of two neighbours with one colour, the later chooses again.
        open = open
            .into_par_iter()
            .filter(|&i| {
                links
                    .of(i as usize)
                    .iter()
                    .any(|&(j, _)| j < i && of(j) == of(i))
            })
            .collect();
    }
    by_colour(colour.into_iter().map(AtomicU32::into_inner))
}

/// The PCG32 random numbers (Melissa O'Neill, pcg-random.org); seed 0 is the stream the release uses.
pub struct Pcg32 {
    state: u64,
    stream: u64,
}

impl Pcg32 {
    pub fn new(seed: u64) -> Self {
        let mut rng = Self {
            state: 0x853c_49e6_748f_ea9b,
            stream: 0xda3e_39cb_94b9_5bdb,
        };
        if seed != 0 {
            rng.state = 0;
            rng.next();
            rng.state = rng.state.wrapping_add(seed);
            rng.next();
        }
        rng
    }

    fn next(&mut self) -> u32 {
        let old = self.state;
        self.state = old
            .wrapping_mul(0x5851_f42d_4c95_7f2d)
            .wrapping_add(self.stream);
        let mixed = (((old >> 18) ^ old) >> 27) as u32;
        mixed.rotate_right((old >> 59) as u32)
    }

    /// A number below `n`, each as likely.
    fn below(&mut self, n: u32) -> u32 {
        let threshold = n.wrapping_neg() % n;
        loop {
            let r = self.next();
            if r >= threshold {
                return r % n;
            }
        }
    }

    /// A number from 0 up to 1.
    fn unit(&mut self) -> f32 {
        f32::from_bits((self.next() >> 9) | 0x3f80_0000) - 1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbours_never_share_a_colour() {
        // A ring with chords.
        let n = 5000u32;
        let mut runs = vec![Vec::new(); n as usize];
        for i in 0..n {
            for j in [(i + 1) % n, (i * 7 + 3) % n] {
                if i != j {
                    runs[i as usize].push((j, 1.0));
                    runs[j as usize].push((i, 1.0));
                }
            }
        }
        let links = Links::from_runs(runs);
        for phases in [
            colours_in_order(&links, n as usize, 0),
            colours_at_once(&links, n as usize),
        ] {
            assert_eq!(phases.iter().map(Vec::len).sum::<usize>(), n as usize);
            let mut colour = vec![0; n as usize];
            for (c, phase) in phases.iter().enumerate() {
                for &i in phase {
                    colour[i as usize] = c;
                }
            }
            for i in 0..n as usize {
                assert!(
                    links
                        .of(i)
                        .iter()
                        .all(|&(j, _)| colour[j as usize] != colour[i])
                );
            }
        }
    }

    /// The first numbers of the reference generator's default stream.
    #[test]
    fn the_random_stream_is_pcg32() {
        let mut rng = Pcg32::new(0);
        assert_eq!([rng.next(), rng.next()], [0x152c_a78d, 0x027c_6003]);
        assert_ne!(Pcg32::new(1).next(), Pcg32::new(2).next());
    }
}
