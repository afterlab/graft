//! From the solved fields to faces: vertices that share a lattice point become one, the links between lattice
//! neighbours become edges, the loops of edges become faces, holes are filled, and the result is smoothed and put
//! back on the surface.
//!
//! Adapted from Instant Meshes, Copyright (c) 2015 Wenzel Jakob, Daniele Panozzo, Marco Tarini and Olga
//! Sorkine-Hornung (`LICENSE.txt` and `SOURCE.md` in this folder).

use super::field::Lattice;
use super::hierarchy::{Hierarchy, tangents};
use crate::bvh::Bvh;
use crate::clean::Sets;
use crate::remesh::{Polys, Stop};
use crate::vec::{V3, plane_normal};
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap, HashSet};

/// The output's vertices with their neighbours.
#[derive(Default)]
pub struct Graph {
    pub beside: Vec<Vec<u32>>,
    pub at: Vec<V3>,
    pub normals: Vec<V3>,
    /// Vertices on a crease or an aligned boundary, which smoothing leaves where they are.
    pub fixed: Vec<bool>,
}

/// Merges the input's vertices into the output's and links them.
pub fn graph(
    h: &Hierarchy,
    lattice: Lattice,
    scale: f32,
    creased: &[bool],
    check: &dyn Fn() -> Result<(), Stop>,
) -> Result<Graph, Stop> {
    let level = &h.levels[0];
    let (v, n) = (&level.vertices, &level.normals);
    let (q, o) = (&h.directions[0], &h.positions[0]);
    let inv = 1.0 / scale;
    let size = v.len();
    // Every link: to the same lattice point (with its error) or to a neighbouring one.
    let links: Vec<(u32, u32, Option<f32>)> = (0..size)
        .into_par_iter()
        .flat_map_iter(|i| {
            level.links.of(i).iter().filter_map(move |&(j, _)| {
                let k = j as usize;
                if k <= i {
                    return None;
                }
                let (a, b) = lattice.directions(q[i], n[i], q[k], n[k]);
                let m = lattice.meet((v[i], n[i], a, o[i]), (v[k], n[k], b, o[k]), scale, inv);
                let du = (m.step0.0 - m.step1.0).abs();
                let dv = (m.step0.1 - m.step1.1).abs();
                // Farther points, and the diagonal of a square, are no neighbours.
                if du > 1.0 || dv > 1.0 || (lattice == Lattice::Square && du + dv > 1.0) {
                    return None;
                }
                Some((i as u32, j, (du + dv == 0.0).then_some(m.error)))
            })
        })
        .collect();
    let mut beside: Vec<Vec<u32>> = vec![Vec::new(); size];
    let mut same: Vec<(f32, u32, u32)> = Vec::new();
    for (i, j, error) in links {
        match error {
            Some(e) => same.push((e, i, j)),
            None => {
                beside[i as usize].push(j);
                beside[j as usize].push(i);
            }
        }
    }
    same.par_sort_by(|a, b| a.0.total_cmp(&b.0));
    check()?;

    let mut sets = Sets::new(size);
    let mut merges = vec![0u32; size];
    for (_, i, j) in same {
        let (a, b) = (sets.find(i), sets.find(j));
        if a == b || beside[a as usize].iter().any(|&k| sets.find(k) == b) {
            continue;
        }
        let two = [a, b].map(|x| std::mem::take(&mut beside[x as usize]));
        let all: BTreeSet<u32> = two.iter().flatten().map(|&k| sets.find(k)).collect();
        let to = sets.join(a, b) as usize;
        merges[to] = merges[a as usize] + merges[b as usize] + 1;
        beside[to] = all.into_iter().collect();
    }
    check()?;

    let mut name = vec![u32::MAX; size];
    let mut count = 0u32;
    for (i, run) in beside.iter().enumerate() {
        if !run.is_empty() {
            name[i] = count;
            count += 1;
        }
    }
    let mut g = Graph::default();
    let mut weight = Vec::new();
    for (i, run) in beside.into_iter().enumerate() {
        if run.is_empty() {
            continue;
        }
        let own = name[i];
        let run: BTreeSet<u32> = run
            .into_iter()
            .map(|k| name[sets.find(k) as usize])
            .filter(|&k| k != u32::MAX && k != own)
            .collect();
        g.beside.push(run.into_iter().collect());
        weight.push(merges[i]);
    }
    let count = count as usize;
    // Vertices few of the input's vertices agreed on are noise.
    let mean = weight.iter().map(|&w| f64::from(w)).sum::<f64>() / count.max(1) as f64;
    for i in 0..count {
        if f64::from(weight[i]) > mean / 10.0 {
            continue;
        }
        for j in std::mem::take(&mut g.beside[i]) {
            g.beside[j as usize].retain(|&k| k != i as u32);
        }
    }

    g.at = vec![V3::ZERO; count];
    g.normals = vec![V3::ZERO; count];
    g.fixed = vec![false; count];
    let mut total = vec![0.0f32; count];
    for i in 0..size {
        let to = name[sets.find(i as u32) as usize];
        if to == u32::MAX {
            continue;
        }
        let to = to as usize;
        let w = libm::expf(-(o[i] - v[i]).norm2() * inv * inv * 9.0);
        g.at[to] += o[i] * w;
        g.normals[to] += n[i] * w;
        total[to] += w;
        let bound = level.bound.as_ref().is_some_and(|b| b[i].is_some());
        if creased[i] || bound {
            g.fixed[to] = true;
        }
    }
    for (i, w) in total.into_iter().enumerate() {
        if w > 0.0 {
            g.at[i] = g.at[i] / w;
            g.normals[i] = g.normals[i].unit();
        } else {
            // Nothing to place it by: it takes no part.
            for j in std::mem::take(&mut g.beside[i]) {
                g.beside[j as usize].retain(|&k| k != i as u32);
            }
        }
    }
    snap(&mut g, lattice, scale, check)?;
    order(&mut g);
    Ok(g)
}

/// The height of the triangle over its side `jk`, when that is its longest side.
fn height(i: V3, j: V3, k: V3) -> Option<f32> {
    let (a, b, c) = ((j - k).norm(), (i - j).norm(), (i - k).norm());
    if a <= b.max(c) {
        return None;
    }
    let s = 0.5 * (a + b + c);
    Some(2.0 * (s * (s - a) * (s - b) * (s - c)).sqrt() / a)
}

/// Closes thin triangles: a vertex close to another becomes one with it, a vertex close to an edge is put into
/// that edge. On squares, a diagonal between two triangles goes.
fn snap(
    g: &mut Graph,
    lattice: Lattice,
    scale: f32,
    check: &dyn Fn() -> Result<(), Stop>,
) -> Result<(), Stop> {
    let near = 0.3 * scale;
    for _ in 0..1000 {
        let mut changed = false;
        for _ in 0..1000 {
            check()?;
            let mut thin: Vec<(f32, u32, u32, u32)> = (0..g.beside.len())
                .into_par_iter()
                .flat_map_iter(|i| {
                    let g = &*g;
                    g.beside[i].iter().flat_map(move |&j| {
                        g.beside[j as usize].iter().filter_map(move |&k| {
                            if k as usize == i {
                                return None;
                            }
                            let h = height(g.at[i], g.at[j as usize], g.at[k as usize])?;
                            (h < near).then_some((h, i as u32, j, k))
                        })
                    })
                })
                .collect();
            thin.sort_by(|x, y| x.0.total_cmp(&y.0));
            let mut any = false;
            for (h, i, j, k) in thin {
                let [a, b, c] = [i, j, k].map(|x| x as usize);
                if !g.beside[a].contains(&j) || !g.beside[b].contains(&k) {
                    continue;
                }
                let (p, pj, pk) = (g.at[a], g.at[b], g.at[c]);
                if height(p, pj, pk) != Some(h) {
                    continue;
                }
                any = true;
                if (p - pj).norm() < near || (p - pk).norm() < near {
                    let (m, m_id) = if (p - pj).norm() < near {
                        (b, j)
                    } else {
                        (c, k)
                    };
                    g.at[a] = (p + g.at[m]) * 0.5;
                    g.normals[a] = (g.normals[a] + g.normals[m]).unit();
                    let mut all: BTreeSet<u32> =
                        std::mem::take(&mut g.beside[a]).into_iter().collect();
                    for x in std::mem::take(&mut g.beside[m]) {
                        let run = &mut g.beside[x as usize];
                        run.retain(|&y| y != m_id && y != i);
                        if x != i {
                            run.push(i);
                            all.insert(x);
                        }
                    }
                    all.remove(&i);
                    all.remove(&m_id);
                    g.beside[a] = all.into_iter().collect();
                    if std::mem::take(&mut g.fixed[m]) {
                        g.fixed[a] = true;
                    }
                } else {
                    g.at[a] = (pj + pk) * 0.5;
                    g.normals[a] = (g.normals[b] + g.normals[c]).unit();
                    if g.fixed[b] && g.fixed[c] {
                        g.fixed[a] = true;
                    }
                    g.beside[b].retain(|&x| x != k);
                    g.beside[c].retain(|&x| x != j);
                    if !g.beside[c].contains(&i) {
                        g.beside[a].push(k);
                        g.beside[c].push(i);
                    }
                }
            }
            changed |= any;
            if !any {
                break;
            }
        }
        if lattice == Lattice::Square {
            let shared = |g: &Graph, i: usize, j: usize| {
                let mut both = g.beside[i].clone();
                both.retain(|k| g.beside[j].contains(k));
                both
            };
            let mut diagonals: Vec<(f32, u32, u32)> = Vec::new();
            for i in 0..g.beside.len() {
                for &j in g.beside[i].iter().filter(|&&j| j as usize > i) {
                    let both = shared(g, i, j as usize);
                    if both.len() != 2 {
                        continue;
                    }
                    let (p, r) = (g.at[i], g.at[j as usize]);
                    let round: f32 = both
                        .iter()
                        .map(|&k| (g.at[k as usize] - p).norm() + (g.at[k as usize] - r).norm())
                        .sum();
                    let expected = round / 4.0 * std::f32::consts::SQRT_2;
                    let length = (p - r).norm();
                    let score = ((length - expected) / length.min(expected)).abs();
                    diagonals.push((score, i as u32, j));
                }
            }
            diagonals.sort_by(|x, y| x.0.total_cmp(&y.0));
            for (_, i, j) in diagonals {
                if shared(g, i as usize, j as usize).len() == 2 {
                    g.beside[i as usize].retain(|&x| x != j);
                    g.beside[j as usize].retain(|&x| x != i);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    Ok(())
}

/// Sorts the neighbours of every vertex around its normal.
fn order(g: &mut Graph) {
    let at = &g.at;
    g.beside
        .par_iter_mut()
        .zip(at.par_iter().zip(&g.normals))
        .for_each(|(run, (&p, &n))| {
            let (s, t) = tangents(n);
            let angle = |j: u32| {
                let d = at[j as usize] - p;
                libm::atan2f(t.dot(d), s.dot(d))
            };
            run.sort_by(|&a, &b| angle(b).total_cmp(&angle(a)).then(a.cmp(&b)));
        });
}

/// Cuts a loop of vertices into faces of the lattice. Of squares, a loop of three or five stays one face.
fn fill(mut ring: Vec<u32>, at: &[V3], lattice: Lattice, out: &mut Polys) {
    let (corners, right) = match lattice {
        Lattice::Square => (4, 90.0),
        Lattice::Triangle => (3, 60.0),
    };
    while ring.len() > 2 {
        let n = ring.len();
        if n == corners || (lattice == Lattice::Square && (n == 3 || n == 5)) {
            out.push(&ring);
            return;
        }
        // Cut off the face whose angles are nearest the lattice's.
        let score = |i: usize| -> f32 {
            (0..corners)
                .map(|k| {
                    let [a, b, c] = [0, 1, 2].map(|x| at[ring[(i + k + x) % n] as usize]);
                    let cos = (a - b).unit().dot((c - b).unit()).clamp(-1.0, 1.0);
                    (libm::acosf(cos) * (180.0 / std::f32::consts::PI) - right).abs()
                })
                .sum()
        };
        let best = (0..n)
            .map(|i| (score(i), i))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(0, |b| b.1);
        let face: Vec<u32> = (0..corners).map(|i| ring[(best + i) % n]).collect();
        ring.retain(|v| !face[1..corners - 1].contains(v));
        out.push(&face);
    }
}

fn distinct(ring: &[u32]) -> bool {
    ring.iter().enumerate().all(|(i, v)| !ring[..i].contains(v))
}

/// The faces of the graph: its short loops, then the holes left between them. A surface without a boundary
/// (`closed`) has every hole filled, another one only small holes.
pub fn faces(g: &mut Graph, lattice: Lattice, closed: bool) -> Polys {
    let mut used: Vec<Vec<bool>> = g.beside.iter().map(|b| vec![false; b.len()]).collect();
    let mut out = Polys::default();
    let place = |i: u32, j: u32| g.beside[i as usize].iter().position(|&x| x == j);
    // The loop that leaves vertex `i` by its link `j`, always taking the next link round.
    let walk = |used: &mut Vec<Vec<bool>>, i: u32, j: usize, sides: usize| -> Option<Vec<u32>> {
        let (mut v, mut link) = (i, j);
        let mut path: Vec<(u32, usize)> = Vec::new();
        loop {
            if used[v as usize][link] || (sides > 0 && path.len() == sides) {
                return None;
            }
            path.push((v, link));
            let to = g.beside[v as usize][link];
            let round = g.beside[to as usize].len();
            let back = place(to, v)?;
            if round == 1 {
                return None;
            }
            (v, link) = (to, (back + 1) % round);
            if v == i {
                break;
            }
        }
        let ring: Vec<u32> = path.iter().map(|p| p.0).collect();
        if (sides > 0 && path.len() != sides) || !distinct(&ring) {
            return None;
        }
        for (v, link) in path {
            used[v as usize][link] = true;
        }
        Some(ring)
    };
    for sides in 3..=8 {
        for i in 0..g.beside.len() {
            for j in 0..g.beside[i].len() {
                if let Some(ring) = walk(&mut used, i as u32, j, sides) {
                    fill(ring, &g.at, lattice, &mut out);
                }
            }
        }
    }
    let mut out = manifold(&out);
    // On an open surface a ring may be its own outline.
    let small = 6.min(out.len());
    let rings = holes(&out).into_iter().flat_map(simple);
    let rings: Vec<Vec<u32>> = rings.filter(|r| closed || r.len() <= small).collect();
    let mut edges: HashSet<(u32, u32)> = out.edges().collect();
    for ring in rings {
        let mut cap = Polys::default();
        fill(ring.clone(), &g.at, lattice, &mut cap);
        if cap.edges().any(|e| edges.contains(&e)) {
            // A cut lies on an edge that is there: triangles around a new vertex need no cut.
            let n = ring.len() as f32;
            let centre = g.at.len() as u32;
            g.at.push(list_sum(ring.iter().map(|&i| g.at[i as usize])) / n);
            let normal = list_sum(ring.iter().map(|&i| g.normals[i as usize])).unit();
            g.normals.push(normal);
            g.fixed.push(false);
            g.beside.push(Vec::new());
            cap = Polys::default();
            for (i, &v) in ring.iter().enumerate() {
                cap.push(&[v, ring[(i + 1) % ring.len()], centre]);
            }
        }
        edges.extend(cap.edges());
        for f in cap.iter() {
            out.push(f);
        }
    }
    out
}

/// A ring that meets itself as the rings between the meetings.
fn simple(ring: Vec<u32>) -> Vec<Vec<u32>> {
    let (mut out, mut path) = (Vec::new(), Vec::<u32>::new());
    for v in ring {
        if let Some(at) = path.iter().position(|&x| x == v) {
            out.push(path.split_off(at));
        }
        path.push(v);
    }
    out.push(path);
    out.retain(|r| r.len() > 2);
    out
}

/// The faces without those that run along an edge the same way as an earlier one, or lie on one.
fn manifold(faces: &Polys) -> Polys {
    let mut taken: HashSet<(u32, u32)> = HashSet::new();
    let mut keep = vec![true; faces.len()];
    // Quads first, as the most of the lattice.
    for quads in [true, false] {
        for (f, face) in faces.iter().enumerate() {
            let n = face.len();
            if (n == 4) != quads {
                continue;
            }
            // Corner to corner, all but the one before.
            let ahead = |far: usize| {
                (0..n).flat_map(move |i| (1..=far).map(move |s| (face[i], face[(i + s) % n])))
            };
            let checked = if quads { 2 } else { 1 };
            if ahead(checked).any(|e| taken.contains(&e)) {
                keep[f] = false;
            } else {
                taken.extend(ahead(n - 2));
            }
        }
    }
    let mut out = Polys::default();
    for (face, _) in faces.iter().zip(keep).filter(|(_, k)| *k) {
        out.push(face);
    }
    out
}

/// The open loops of a set of faces, wound as the faces that would close them.
fn holes(faces: &Polys) -> Vec<Vec<u32>> {
    // Each edge with the corner before it: around a vertex, from an open edge to the next.
    let mut before: HashMap<(u32, u32), u32> = HashMap::new();
    for f in faces.iter() {
        let n = f.len();
        for i in 0..n {
            before.insert((f[i], f[(i + 1) % n]), f[(i + n - 1) % n]);
        }
    }
    let mut open: Vec<(u32, u32)> = faces
        .edges()
        .filter(|&(a, b)| !before.contains_key(&(b, a)))
        .map(|(a, b)| (b, a))
        .collect();
    open.sort_unstable();
    let mut done: HashSet<(u32, u32)> = HashSet::new();
    let mut out = Vec::new();
    for start in open {
        let mut at = start;
        let mut ring = Vec::new();
        while done.insert(at) {
            ring.push(at.0);
            // The missing edge runs into `v`; turn around `v` through its faces to the missing edge that leaves it.
            let (from, v) = at;
            let mut to = from;
            while let Some(&w) = before.get(&(v, to)) {
                to = w;
                if to == from {
                    break;
                }
            }
            at = (v, to);
        }
        if at == start && !ring.is_empty() {
            out.push(ring);
        }
    }
    out
}

/// Gives every fan of faces around a vertex a vertex of its own, so two sheets never touch in a point.
pub fn part_fans(g: &mut Graph, faces: &mut Polys) {
    let mut corner: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    let mut sets = Sets::new(faces.corners.len());
    let starts = faces.starts.clone();
    let end = |f: usize| starts[f + 1];
    for f in 0..faces.len() {
        for c in starts[f]..end(f) {
            let n = if c + 1 == end(f) { starts[f] } else { c + 1 };
            corner.insert(
                (faces.corners[c as usize], faces.corners[n as usize]),
                (c, n),
            );
        }
    }
    for (&(a, b), &(c, n)) in &corner {
        if a < b
            && let Some(&(oc, on)) = corner.get(&(b, a))
        {
            sets.join(c, on);
            sets.join(n, oc);
        }
    }
    let mut own: Vec<u32> = vec![u32::MAX; g.at.len()];
    let mut named: HashMap<u32, u32> = HashMap::new();
    for c in 0..faces.corners.len() {
        let fan = sets.find(c as u32);
        let v = faces.corners[c] as usize;
        let id = *named.entry(fan).or_insert_with(|| {
            if own[v] == u32::MAX {
                own[v] = v as u32;
                return v as u32;
            }
            g.at.push(g.at[v]);
            g.normals.push(g.normals[v]);
            g.fixed.push(g.fixed[v]);
            g.at.len() as u32 - 1
        });
        faces.corners[c] = id;
    }
}

/// Splits every face with n corners into n quads around its middle.
pub fn to_quads(g: &mut Graph, faces: &Polys) -> Polys {
    let mut out = Polys::default();
    let mut middles: HashMap<(u32, u32), u32> = HashMap::new();
    for f in faces.iter() {
        let n = f.len();
        let mean = |list: &[V3]| list_sum(f.iter().map(|&i| list[i as usize])) / n as f32;
        let centre = g.at.len() as u32;
        let (p, m) = (mean(&g.at), mean(&g.normals).unit());
        g.at.push(p);
        g.normals.push(m);
        g.fixed.push(f.iter().all(|&i| g.fixed[i as usize]));
        let mids: Vec<u32> = (0..n)
            .map(|i| {
                let (a, b) = (f[i], f[(i + 1) % n]);
                *middles.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    let (a, b) = (a.min(b) as usize, a.max(b) as usize);
                    g.at.push((g.at[a] + g.at[b]) * 0.5);
                    g.normals.push((g.normals[a] + g.normals[b]).unit());
                    g.fixed.push(g.fixed[a] && g.fixed[b]);
                    g.at.len() as u32 - 1
                })
            })
            .collect();
        for i in 0..n {
            let j = (i + 1) % n;
            out.push(&[mids[i], f[j], mids[j], centre]);
        }
    }
    out
}

fn list_sum(items: impl Iterator<Item = V3>) -> V3 {
    items.fold(V3::ZERO, |a, b| a + b)
}

/// Moves every free vertex to the middle of its neighbours and from there along the normal back to the surface,
/// `times` times.
pub fn smooth(
    g: &mut Graph,
    faces: &Polys,
    surface: &Bvh,
    scale: f32,
    times: u32,
    step: &mut dyn FnMut() -> Result<(), Stop>,
) -> Result<(), Stop> {
    let mut beside: Vec<Vec<u32>> = vec![Vec::new(); g.at.len()];
    for (a, b) in faces.edges() {
        beside[a as usize].push(b);
        beside[b as usize].push(a);
    }
    beside.par_iter_mut().for_each(|run| {
        run.sort_unstable();
        run.dedup();
    });
    for _ in 0..times {
        let new: Vec<(V3, V3)> = (0..g.at.len())
            .into_par_iter()
            .map(|i| {
                let run = &beside[i];
                if run.is_empty() || g.fixed[i] {
                    return (g.at[i], g.normals[i]);
                }
                let around: Vec<V3> = run.iter().map(|&j| g.at[j as usize]).collect();
                let mut middle = list_sum(around.iter().copied()) / run.len() as f32;
                let mean = list_sum(run.iter().map(|&j| g.normals[j as usize])) + g.normals[i];
                let n = plane_normal(&around);
                let n = n * 1f32.copysign(mean.dot(n));
                let limit = scale * 0.5;
                let (up, down) = (
                    surface.ray(middle, n, limit),
                    surface.ray(middle, -n, limit),
                );
                match (up, down) {
                    (Some(a), Some(b)) if a < b => middle += n * a,
                    (_, Some(b)) => middle -= n * b,
                    (Some(a), None) => middle += n * a,
                    (None, None) => {}
                }
                (middle, n)
            })
            .collect();
        (g.at, g.normals) = new.into_iter().unzip();
        step()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph_of(at: Vec<V3>) -> Graph {
        Graph {
            normals: vec![V3(0.0, 0.0, 1.0); at.len()],
            fixed: vec![false; at.len()],
            beside: Vec::new(),
            at,
        }
    }

    /// Loops of any length are cut into quads (with a triangle or a pentagon left) or triangles, without a gap.
    #[test]
    fn a_ring_is_cut_without_a_gap() {
        for n in 3..12u32 {
            let at: Vec<V3> = (0..n)
                .map(|i| {
                    let a = i as f32 / n as f32 * std::f32::consts::TAU;
                    V3(a.cos(), a.sin(), 0.0)
                })
                .collect();
            for lattice in [Lattice::Square, Lattice::Triangle] {
                let mut out = Polys::default();
                fill((0..n).collect(), &at, lattice, &mut out);
                let sizes: Vec<usize> = out.iter().map(<[u32]>::len).collect();
                match lattice {
                    Lattice::Square => {
                        assert!(sizes.iter().all(|s| (3..=5).contains(s)), "{n}: {sizes:?}")
                    }
                    Lattice::Triangle => assert_eq!(sizes, vec![3; n as usize - 2]),
                }
                let open = holes(&out);
                assert_eq!(
                    (open.len(), open[0].len()),
                    (1, n as usize),
                    "only the ring itself is open"
                );
            }
        }
    }

    /// Two quads that meet in a corner get a vertex each there; subdivision keeps shared edges shared.
    #[test]
    fn fans_are_parted_and_quads_share_their_middles() {
        let at = [
            (0, 0),
            (1, 0),
            (1, 1),
            (0, 1),
            (2, 1),
            (2, 2),
            (1, 2),
            (2, 0),
        ]
        .map(|(x, y)| V3(x as f32, y as f32, 0.0));
        let mut g = graph_of(at.to_vec());
        let mut faces = Polys::default();
        faces.push(&[0, 1, 2, 3]);
        faces.push(&[2, 4, 5, 6]);
        part_fans(&mut g, &mut faces);
        assert_eq!(g.at.len(), 9);
        faces.push(&[1, 7, 4]);
        let mut g = graph_of(at.to_vec());
        let mut faces = Polys::default();
        faces.push(&[0, 1, 2, 3]);
        faces.push(&[1, 7, 4, 2]);
        part_fans(&mut g, &mut faces);
        assert_eq!(g.at.len(), 8);
        let quads = to_quads(&mut g, &faces);
        assert_eq!(quads.len(), 8);
        assert_eq!(g.at.len(), 8 + 2 + 7);
        assert_eq!(holes(&quads)[0].len(), 12);
    }

    #[test]
    fn a_ring_that_meets_itself_is_taken_apart() {
        assert_eq!(simple(vec![0, 1, 2, 3]), [[0, 1, 2, 3]]);
        let rings = simple(vec![0, 1, 2, 3, 1, 4, 5, 4]);
        assert_eq!(rings, [vec![1, 2, 3], vec![0, 1, 4]]);
    }

    #[test]
    fn a_face_on_another_goes() {
        let mut faces = Polys::default();
        faces.push(&[0, 1, 2, 3]);
        faces.push(&[0, 1, 4]);
        faces.push(&[1, 0, 5, 6]);
        assert_eq!(manifold(&faces).len(), 2);
    }
}
