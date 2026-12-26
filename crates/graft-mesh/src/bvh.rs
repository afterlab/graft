//! A bounding volume tree over triangles: the nearest hit of a ray and the nearest point of the surface.

use crate::vec::V3;

const LEAF: usize = 4;

/// The triangles are sorted so that node `i` (children `2i + 1` and `2i + 2`) holds a run of them, halved at
/// every level.
pub struct Bvh<'a> {
    vertices: &'a [V3],
    faces: &'a [[u32; 3]],
    order: Vec<u32>,
    boxes: Vec<[V3; 2]>,
}

/// The nearest point of the surface to a query: its face, its weights in that face, the point and the squared distance.
#[derive(Clone, Copy, Debug)]
pub struct Nearest {
    pub face: u32,
    pub weights: [f32; 3],
    pub point: V3,
    pub distance2: f32,
}

const EMPTY: [V3; 2] = [
    V3(f32::INFINITY, f32::INFINITY, f32::INFINITY),
    V3(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
];

fn sort(order: &mut [u32], centres: &[V3]) {
    if order.len() <= LEAF {
        return;
    }
    let (mut lo, mut hi) = (EMPTY[0], EMPTY[1]);
    for &f in order.iter() {
        lo = lo.min(centres[f as usize]);
        hi = hi.max(centres[f as usize]);
    }
    let size = (hi - lo).array();
    let axis = (0..3)
        .max_by(|&a, &b| size[a].total_cmp(&size[b]))
        .unwrap_or(0);
    let mid = order.len() / 2;
    order.select_nth_unstable_by(mid, |&a, &b| {
        let at = |f: u32| centres[f as usize].array()[axis];
        at(a).total_cmp(&at(b)).then(a.cmp(&b))
    });
    let (left, right) = order.split_at_mut(mid);
    if left.len() > 4096 {
        rayon::join(|| sort(left, centres), || sort(right, centres));
    } else {
        sort(left, centres);
        sort(right, centres);
    }
}

impl<'a> Bvh<'a> {
    pub fn new(vertices: &'a [V3], faces: &'a [[u32; 3]]) -> Self {
        let centres: Vec<V3> = faces
            .iter()
            .map(|f| {
                let [a, b, c] = f.map(|i| vertices[i as usize]);
                (a + b + c) * (1.0 / 3.0)
            })
            .collect();
        let mut order: Vec<u32> = (0..faces.len() as u32).collect();
        sort(&mut order, &centres);
        let mut tree = Self {
            vertices,
            faces,
            order,
            boxes: Vec::new(),
        };
        tree.bound(0, 0, faces.len());
        tree
    }

    fn triangle(&self, face: u32) -> [V3; 3] {
        self.faces[face as usize].map(|i| self.vertices[i as usize])
    }

    fn bound(&mut self, node: usize, start: usize, end: usize) -> [V3; 2] {
        let mut b = EMPTY;
        if end - start <= LEAF {
            for &f in &self.order[start..end] {
                for p in self.triangle(f) {
                    b = [b[0].min(p), b[1].max(p)];
                }
            }
        } else {
            let mid = start + (end - start) / 2;
            let l = self.bound(2 * node + 1, start, mid);
            let r = self.bound(2 * node + 2, mid, end);
            b = [l[0].min(r[0]), l[1].max(r[1])];
        }
        if self.boxes.len() <= node {
            self.boxes.resize(node + 1, EMPTY);
        }
        self.boxes[node] = b;
        b
    }

    /// How far along `dir` from `origin` the surface is first met, up to `limit`.
    pub fn ray(&self, origin: V3, dir: V3, limit: f32) -> Option<f32> {
        let inverse = dir.array().map(|d| 1.0 / d);
        let from = origin.array();
        let enters = |b: &[V3; 2], best: f32| {
            let (lo, hi) = (b[0].array(), b[1].array());
            let (mut near, mut far) = (0.0f32, best);
            for k in 0..3 {
                if dir.array()[k] == 0.0 {
                    if from[k] < lo[k] || from[k] > hi[k] {
                        return false;
                    }
                    continue;
                }
                let (a, b) = (
                    (lo[k] - from[k]) * inverse[k],
                    (hi[k] - from[k]) * inverse[k],
                );
                near = near.max(a.min(b));
                far = far.min(a.max(b));
            }
            near <= far
        };
        let mut best = limit;
        let mut hit = false;
        let mut stack = vec![(0usize, 0usize, self.order.len())];
        while let Some((node, start, end)) = stack.pop() {
            if start == end || !enters(&self.boxes[node], best) {
                continue;
            }
            if end - start > LEAF {
                let mid = start + (end - start) / 2;
                stack.push((2 * node + 2, mid, end));
                stack.push((2 * node + 1, start, mid));
                continue;
            }
            for &f in &self.order[start..end] {
                let [a, b, c] = self.triangle(f);
                let (e1, e2) = (b - a, c - a);
                let p = dir.cross(e2);
                let det = e1.dot(p);
                if det == 0.0 {
                    continue;
                }
                let inv = 1.0 / det;
                let s = origin - a;
                let u = s.dot(p) * inv;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let q = s.cross(e1);
                let v = dir.dot(q) * inv;
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let t = e2.dot(q) * inv;
                if t >= 0.0 && t <= best {
                    best = t;
                    hit = true;
                }
            }
        }
        hit.then_some(best)
    }

    /// The point of the surface closest to `p` (none without triangles).
    pub fn nearest(&self, p: V3) -> Option<Nearest> {
        let away = |b: &[V3; 2]| {
            let d = (b[0] - p).max(p - b[1]).max(V3::ZERO);
            d.norm2()
        };
        let mut best: Option<Nearest> = None;
        let mut stack = vec![(0usize, 0usize, self.order.len())];
        while let Some((node, start, end)) = stack.pop() {
            let limit = best.map_or(f32::INFINITY, |b| b.distance2);
            if start == end || away(&self.boxes[node]) > limit {
                continue;
            }
            if end - start > LEAF {
                let mid = start + (end - start) / 2;
                let (l, r) = ((2 * node + 1, start, mid), (2 * node + 2, mid, end));
                if away(&self.boxes[l.0]) <= away(&self.boxes[r.0]) {
                    stack.extend([r, l]);
                } else {
                    stack.extend([l, r]);
                }
                continue;
            }
            for &f in &self.order[start..end] {
                let t = self.triangle(f);
                let weights = closest(p, t);
                let point = t[0] * weights[0] + t[1] * weights[1] + t[2] * weights[2];
                let distance2 = (point - p).norm2();
                if best.is_none_or(|b| distance2 < b.distance2) {
                    best = Some(Nearest {
                        face: f,
                        weights,
                        point,
                        distance2,
                    });
                }
            }
        }
        best
    }
}

/// The weights of the point of triangle `abc` closest to `p` (Ericson, Real-Time Collision Detection, 5.1.5).
fn closest(p: V3, [a, b, c]: [V3; 3]) -> [f32; 3] {
    let part = |x: f32, y: f32| if x + y == 0.0 { 0.0 } else { x / (x + y) };
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = part(d1, -d3);
        return [1.0 - v, v, 0.0];
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = part(d2, -d6);
        return [1.0 - w, 0.0, w];
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = part(d4 - d3, d5 - d6);
        return [0.0, 1.0 - w, w];
    }
    let sum = va + vb + vc;
    let (v, w) = (vb / sum, vc / sum);
    [1.0 - v - w, v, w]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rays and nearest points agree with trying every triangle.
    #[test]
    fn it_finds_what_a_full_search_finds() {
        let mut rng = 1u32;
        let mut next = || {
            rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (rng >> 8) as f32 / (1 << 24) as f32
        };
        let mut vertices = Vec::new();
        for _ in 0..300 {
            let at = V3(next(), next(), next());
            for _ in 0..3 {
                vertices.push(at + V3(next(), next(), next()) * 0.1);
            }
        }
        let faces: Vec<[u32; 3]> = (0..300).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
        let tree = Bvh::new(&vertices, &faces);
        let mut hits = 0;
        for _ in 0..200 {
            let p = V3(next(), next(), next()) * 1.4 - V3(0.2, 0.2, 0.2);
            let all = faces
                .iter()
                .map(|f| {
                    let t = f.map(|i| vertices[i as usize]);
                    let w = closest(p, t);
                    (t[0] * w[0] + t[1] * w[1] + t[2] * w[2] - p).norm2()
                })
                .fold(f32::INFINITY, f32::min);
            let found = tree.nearest(p).unwrap();
            assert_eq!(found.distance2, all);
            let way = (V3(next(), next(), next()) - V3(0.5, 0.5, 0.5)).unit();
            let first = faces
                .iter()
                .filter_map(|f| Bvh::new(&vertices, &[*f]).ray(p, way, 2.0))
                .min_by(f32::total_cmp);
            assert_eq!(tree.ray(p, way, 2.0), first);
            hits += usize::from(first.is_some());
        }
        assert!(hits > 10, "{hits}");
        assert!(
            tree.ray(V3(5.0, 5.0, 5.0), V3(1.0, 0.0, 0.0), 100.0)
                .is_none()
        );
        let one = [V3(0.0, 0.0, 0.0), V3(1.0, 0.0, 0.0), V3(0.0, 1.0, 0.0)];
        let single = [[0, 1, 2]];
        let tree = Bvh::new(&one, &single);
        assert_eq!(
            tree.ray(V3(0.2, 0.2, 1.0), V3(0.0, 0.0, -1.0), 2.0),
            Some(1.0)
        );
        assert_eq!(tree.ray(V3(0.2, 0.2, 1.0), V3(0.0, 0.0, -1.0), 0.5), None);
    }
}
