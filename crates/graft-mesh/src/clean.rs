//! Meshes made by models, made fit for remeshing: vertices at one place become one, faces that collapse or
//! repeat go, neighbours are wound the same way, and where more than two faces share an edge (or two surfaces
//! touch in a vertex) the sheets are taken apart, so every piece is a manifold with or without a boundary.

use crate::vec::V3;
use rayon::prelude::*;
use std::collections::HashMap;

/// "No half-edge": an edge of the boundary.
pub const NONE: u32 = u32::MAX;

/// The half-edge after `e` in its triangle (half-edge `3 f + i` runs from corner `i` of face `f` to the next).
pub fn next(e: u32) -> u32 {
    if e % 3 == 2 { e - 2 } else { e + 1 }
}

/// The half-edge before `e` in its triangle.
pub fn prev(e: u32) -> u32 {
    if e.is_multiple_of(3) { e + 2 } else { e - 1 }
}

/// One connected surface.
#[derive(Clone, Debug, Default)]
pub struct Piece {
    pub vertices: Vec<V3>,
    pub faces: Vec<[u32; 3]>,
    /// Per half-edge the one on the other side, or [`NONE`].
    pub opposite: Vec<u32>,
}

impl Piece {
    pub fn area(&self) -> f64 {
        self.faces.iter().map(|f| area(&self.vertices, f)).sum()
    }

    /// Whether the surface has no boundary.
    pub fn closed(&self) -> bool {
        self.opposite.iter().all(|&o| o != NONE)
    }
}

fn area(vertices: &[V3], f: &[u32; 3]) -> f64 {
    let [a, b, c] = f.map(|i| vertices[i as usize]);
    f64::from((b - a).cross(c - a).norm()) * 0.5
}

/// What clean-up did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Report {
    pub welded: usize,
    pub collapsed: usize,
    pub repeated: usize,
    pub flipped: usize,
    /// Edges that more than two faces share.
    pub crowded_edges: usize,
    pub small_pieces: usize,
}

/// The pieces of a mesh, in the order of their first faces. Pieces with less area than `min_area` times the
/// squared diagonal of the bounding box are dropped.
pub fn clean(vertices: &[V3], faces: &[[u32; 3]], min_area: f32) -> (Vec<Piece>, Report) {
    let mut report = Report::default();
    let (points, map) = weld(vertices);
    report.welded = vertices.len() - points.len();

    let mut seen = std::collections::HashSet::with_capacity(faces.len());
    let mut kept: Vec<[u32; 3]> = Vec::with_capacity(faces.len());
    for f in faces {
        let f = f.map(|i| map[i as usize]);
        if f.contains(&NONE) || f[0] == f[1] || f[1] == f[2] || f[2] == f[0] {
            report.collapsed += 1;
            continue;
        }
        let mut key = f;
        key.sort_unstable();
        if seen.insert(key) {
            kept.push(f);
        } else {
            report.repeated += 1;
        }
    }
    drop(seen);
    report.flipped = wind_alike(&mut kept);

    let rows = edges(&kept);
    let mut opposite = vec![NONE; kept.len() * 3];
    for group in rows.chunk_by(|a, b| a.0 == b.0) {
        if group.len() > 2 {
            report.crowded_edges += 1;
        }
        pair(&points, &kept, group, &mut opposite);
    }

    // The corners of one vertex that are joined through paired edges stay one vertex; other fans of faces
    // around it get their own.
    let mut fans = Sets::new(kept.len() * 3);
    let mut sheets = Sets::new(kept.len());
    for e in 0..opposite.len() as u32 {
        let o = opposite[e as usize];
        if o != NONE && e < o {
            fans.join(e, next(o));
            fans.join(next(e), o);
            sheets.join(e / 3, o / 3);
        }
    }

    let (mut lo, mut hi) = (V3::ZERO, V3::ZERO);
    if let Some(&p) = points.first() {
        (lo, hi) = points
            .iter()
            .fold((p, p), |(l, h), &q| (l.min(q), h.max(q)));
    }
    let least = f64::from(min_area) * f64::from((hi - lo).norm2());
    let mut of_sheet: HashMap<u32, usize> = HashMap::new();
    let mut members: Vec<(Vec<u32>, f64)> = Vec::new();
    for (f, face) in kept.iter().enumerate() {
        let at = *of_sheet.entry(sheets.find(f as u32)).or_insert_with(|| {
            members.push((Vec::new(), 0.0));
            members.len() - 1
        });
        members[at].0.push(f as u32);
        members[at].1 += area(&points, face);
    }

    let mut pieces = Vec::new();
    let mut place = vec![NONE; kept.len()];
    let mut id = vec![NONE; kept.len() * 3];
    for (list, size) in members {
        if size <= least {
            report.small_pieces += 1;
            continue;
        }
        let mut piece = Piece::default();
        for (n, &f) in list.iter().enumerate() {
            place[f as usize] = n as u32;
        }
        for &f in &list {
            let corner = |k: u32| {
                let fan = fans.find(3 * f + k) as usize;
                if id[fan] == NONE {
                    id[fan] = piece.vertices.len() as u32;
                    piece
                        .vertices
                        .push(points[kept[f as usize][k as usize] as usize]);
                }
                id[fan]
            };
            piece.faces.push([0, 1, 2].map(corner));
            for k in 0..3 {
                let o = opposite[(3 * f + k) as usize];
                piece.opposite.push(if o == NONE {
                    NONE
                } else {
                    3 * place[(o / 3) as usize] + o % 3
                });
            }
        }
        pieces.push(piece);
    }
    (pieces, report)
}

/// The distinct positions (closer than a millionth of the diagonal is one) and the one each vertex became
/// ([`NONE`] for a position that is not finite).
fn weld(vertices: &[V3]) -> (Vec<V3>, Vec<u32>) {
    let finite = vertices.iter().copied().filter(|p| p.finite());
    let (mut lo, mut hi) = (V3::ZERO, V3::ZERO);
    for (i, p) in finite.enumerate() {
        (lo, hi) = if i == 0 {
            (p, p)
        } else {
            (lo.min(p), hi.max(p))
        };
    }
    let near = ((hi - lo).norm() * 1e-6).max(f32::MIN_POSITIVE);
    let cell = near * 64.0;
    let mut points: Vec<V3> = Vec::new();
    // The last point made in each cell, and before each point the one made earlier in its cell.
    let mut last: HashMap<[i32; 3], u32> = HashMap::with_capacity(vertices.len() / 2);
    let mut earlier: Vec<u32> = Vec::new();
    let map = vertices
        .iter()
        .map(|&p| {
            if !p.finite() {
                return NONE;
            }
            let q = (p - lo).array();
            let from = q.map(|x| ((x - near) / cell).floor() as i32);
            let to = q.map(|x| ((x + near) / cell).floor() as i32);
            for x in from[0]..=to[0] {
                for y in from[1]..=to[1] {
                    for z in from[2]..=to[2] {
                        let mut at = last.get(&[x, y, z]).copied().unwrap_or(NONE);
                        while at != NONE {
                            if (points[at as usize] - p).norm2() <= near * near {
                                return at;
                            }
                            at = earlier[at as usize];
                        }
                    }
                }
            }
            let own = q.map(|x| (x / cell).floor() as i32);
            let id = points.len() as u32;
            points.push(p);
            earlier.push(last.insert(own, id).unwrap_or(NONE));
            id
        })
        .collect();
    (points, map)
}

/// Every half-edge under its two vertices (the smaller first), sorted.
fn edges(faces: &[[u32; 3]]) -> Vec<(u64, u32)> {
    let mut rows: Vec<(u64, u32)> = faces
        .par_iter()
        .enumerate()
        .flat_map_iter(|(f, face)| {
            (0..3).map(move |k| {
                let (a, b) = (face[k], face[(k + 1) % 3]);
                (
                    (u64::from(a.min(b)) << 32) | u64::from(a.max(b)),
                    (3 * f + k) as u32,
                )
            })
        })
        .collect();
    rows.par_sort_unstable();
    rows
}

/// Turns faces so that neighbours across an edge of two faces run along it in opposite directions; each
/// connected part keeps the winding most of its faces had. Returns how many were turned.
fn wind_alike(faces: &mut [[u32; 3]]) -> usize {
    let start = |faces: &[[u32; 3]], e: u32| faces[(e / 3) as usize][(e % 3) as usize];
    let mut beside: Vec<(u32, bool)> = vec![(NONE, false); faces.len() * 3];
    let mut any = false;
    for group in edges(faces).chunk_by(|a, b| a.0 == b.0) {
        if let [(_, e), (_, o)] = *group {
            let same = start(faces, e) == start(faces, o);
            any |= same;
            beside[e as usize] = (o / 3, same);
            beside[o as usize] = (e / 3, same);
        }
    }
    if !any {
        return 0;
    }
    let mut turn: Vec<Option<bool>> = vec![None; faces.len()];
    let mut turned = 0;
    for first in 0..faces.len() {
        if turn[first].is_some() {
            continue;
        }
        turn[first] = Some(false);
        let mut part = vec![first];
        let mut at = 0;
        while at < part.len() {
            let f = part[at];
            at += 1;
            for &(g, same) in &beside[3 * f..3 * f + 3] {
                if g != NONE && turn[g as usize].is_none() {
                    turn[g as usize] = Some(turn[f] == Some(!same));
                    part.push(g as usize);
                }
            }
        }
        let count = part.iter().filter(|&&f| turn[f] == Some(true)).count();
        let most = 2 * count > part.len();
        for &f in &part {
            if turn[f] == Some(!most) {
                faces[f].swap(1, 2);
                turned += 1;
            }
        }
    }
    turned
}

/// Joins the half-edges along one edge two by two. Of more than two faces, the two that enclose the inside
/// between them belong together (two solids that touch in an edge stay two solids).
fn pair(points: &[V3], faces: &[[u32; 3]], group: &[(u64, u32)], opposite: &mut [u32]) {
    let vertex = |e: u32| faces[(e / 3) as usize][(e % 3) as usize];
    let low = (group[0].0 >> 32) as u32;
    let mut join = |e: u32, o: u32| {
        opposite[e as usize] = o;
        opposite[o as usize] = e;
    };
    match *group {
        [_] => {}
        [(_, e), (_, o)] => {
            if vertex(e) != vertex(o) {
                join(e, o);
            }
        }
        _ => {
            let a = points[low as usize];
            let axis = (points[(group[0].0 & u64::from(u32::MAX)) as usize] - a).unit();
            let away = |e: u32| (points[vertex(prev(e)) as usize] - a).off(axis);
            let zero = away(group[0].1).unit();
            let side = axis.cross(zero);
            let mut around: Vec<(f32, u32)> = group
                .iter()
                .map(|&(_, e)| {
                    let d = away(e);
                    (libm::atan2f(side.dot(d), zero.dot(d)), e)
                })
                .collect();
            around.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
            // The inside of a face that runs along the axis lies towards smaller angles.
            loop {
                let n = around.len();
                let found = (0..n).find(|&i| {
                    vertex(around[i].1) == low && vertex(around[(i + n - 1) % n].1) != low
                });
                let Some(i) = found else { break };
                let j = (i + n - 1) % n;
                join(around[i].1, around[j].1);
                around.remove(i.max(j));
                around.remove(i.min(j));
            }
        }
    }
}

/// Disjoint sets; the smallest member names a set.
pub(crate) struct Sets(Vec<u32>);

impl Sets {
    pub fn new(n: usize) -> Self {
        Self((0..n as u32).collect())
    }

    pub fn find(&mut self, mut i: u32) -> u32 {
        while self.0[i as usize] != i {
            let up = self.0[self.0[i as usize] as usize];
            self.0[i as usize] = up;
            i = up;
        }
        i
    }

    /// Joins two sets and returns the name of the result.
    pub fn join(&mut self, a: u32, b: u32) -> u32 {
        let (a, b) = (self.find(a), self.find(b));
        self.0[a.max(b) as usize] = a.min(b);
        a.min(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cube of 12 triangles around `at`, wound outwards.
    fn cube(at: V3, half: f32, vertices: &mut Vec<V3>, faces: &mut Vec<[u32; 3]>) {
        let base = vertices.len() as u32;
        for k in 0..8 {
            let s = |bit: u32| if k & bit != 0 { half } else { -half };
            vertices.push(at + V3(s(1), s(2), s(4)));
        }
        for [a, b, c, d] in [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ] {
            faces.extend([[a, b, c], [a, c, d]].map(|f| f.map(|i: u32| i + base)));
        }
    }

    fn volume(p: &Piece) -> f32 {
        p.faces
            .iter()
            .map(|f| {
                let [a, b, c] = f.map(|i| p.vertices[i as usize]);
                a.dot(b.cross(c)) / 6.0
            })
            .sum()
    }

    /// A triangle soup (every face with its own corners), with a collapsed face, a repeated face, a face wound
    /// the wrong way and a vertex that is not a number, is one closed cube again.
    #[test]
    fn a_soup_becomes_one_closed_piece() {
        let (mut v, mut f) = (Vec::new(), Vec::new());
        cube(V3::ZERO, 1.0, &mut v, &mut f);
        let mut soup: Vec<V3> = f.iter().flat_map(|f| f.map(|i| v[i as usize])).collect();
        soup[5] += V3(1e-7, 0.0, 0.0);
        let mut faces: Vec<[u32; 3]> = (0..12).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
        faces[4].swap(1, 2);
        faces.push([0, 0, 1]);
        faces.push([1, 2, 0]);
        soup.push(V3(f32::NAN, 0.0, 0.0));
        faces.push([0, 1, 36]);
        let (pieces, report) = clean(&soup, &faces, 0.0);
        assert_eq!(pieces.len(), 1);
        assert!(pieces[0].closed());
        assert_eq!((pieces[0].vertices.len(), pieces[0].faces.len()), (8, 12));
        assert!((volume(&pieces[0]) - 8.0).abs() < 1e-3);
        assert_eq!(
            (report.collapsed, report.repeated, report.flipped),
            (2, 1, 1)
        );
    }

    /// Two cubes that share an edge, and two that share a corner, are taken apart into closed cubes.
    #[test]
    fn solids_that_touch_are_taken_apart() {
        for (shift, crowded) in [(V3(2.0, 2.0, 0.0), 1), (V3(2.0, 2.0, 2.0), 0)] {
            let (mut v, mut f) = (Vec::new(), Vec::new());
            cube(V3::ZERO, 1.0, &mut v, &mut f);
            cube(shift, 1.0, &mut v, &mut f);
            let (pieces, report) = clean(&v, &f, 0.0);
            assert_eq!(
                (pieces.len(), report.crowded_edges),
                (2, crowded),
                "{shift:?}"
            );
            for p in &pieces {
                assert!(p.closed());
                assert!((volume(p) - 8.0).abs() < 1e-3);
            }
        }
    }

    /// A third sheet on an edge is cut off along it; nothing is lost.
    #[test]
    fn a_fin_is_cut_off() {
        let (mut v, mut f) = (Vec::new(), Vec::new());
        cube(V3::ZERO, 1.0, &mut v, &mut f);
        v.push(V3(3.0, 1.0, 3.0));
        f.push([5, 7, 8]);
        let (pieces, report) = clean(&v, &f, 0.0);
        assert_eq!(report.crowded_edges, 1);
        assert_eq!(pieces.iter().map(|p| p.faces.len()).sum::<usize>(), 13);
    }

    /// Specks go by the size asked for; a hole leaves a boundary.
    #[test]
    fn small_pieces_go() {
        let (mut v, mut f) = (Vec::new(), Vec::new());
        cube(V3::ZERO, 1.0, &mut v, &mut f);
        cube(V3(1.5, 0.0, 0.0), 0.001, &mut v, &mut f);
        assert_eq!(clean(&v, &f, 0.0).0.len(), 2);
        let (pieces, report) = clean(&v, &f, 1e-5);
        assert_eq!((pieces.len(), report.small_pieces), (1, 1));
        let (open, _) = clean(&v, &f[1..12], 0.0);
        assert!(!open[0].closed());
        assert_eq!(open[0].opposite.iter().filter(|&&o| o == NONE).count(), 3);
    }
}
