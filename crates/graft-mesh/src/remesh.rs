//! Remeshing a whole model: clean-up, one lattice size for all of it, every piece on its own, colours.

use crate::bvh::Bvh;
use crate::clean::{self, Piece, Report};
use crate::instant::{self, field::Lattice};
use crate::load;
use crate::vec::V3;
use rayon::prelude::*;
use std::sync::Mutex;

/// The faces of the output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Output {
    /// Quads only: the lattice at twice the size, each face split once into quads.
    #[default]
    Quads,
    /// Quads with a few triangles and pentagons.
    QuadDominant,
    Triangles,
}

/// How fine the output is.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Target {
    /// A sixteenth of the input's vertices.
    #[default]
    Auto,
    Vertices(u32),
    Faces(u32),
    EdgeLength(f32),
}

/// The settings of the release's batch mode, with its defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub output: Output,
    pub target: Target,
    /// Edges that turn by more than this many degrees stay sharp.
    pub crease_angle: Option<f32>,
    pub align_to_boundaries: bool,
    /// Compare neighbours along the surface instead of in space.
    pub intrinsic: bool,
    /// Rounds of smoothing and putting back on the surface.
    pub smooth_iterations: u32,
    /// The same result on every run and every system; else the vertices are coloured in parallel.
    pub deterministic: bool,
    pub seed: u64,
    /// Pieces with less area than this share of the squared diagonal are dropped.
    pub min_piece_area: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            output: Output::Quads,
            target: Target::Auto,
            crease_angle: None,
            align_to_boundaries: false,
            intrinsic: false,
            smooth_iterations: 2,
            deterministic: false,
            seed: 0,
            min_piece_area: 1e-5,
        }
    }
}

/// Why there is no result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stop {
    Cancelled,
    Invalid(String),
}

/// The most faces asked for.
pub const MAX_FACES: f64 = 4_000_000.0;

/// Faces of any number of corners, one after the other.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Polys {
    /// Where each face starts in `corners`, and the end.
    pub starts: Vec<u32>,
    pub corners: Vec<u32>,
}

impl Default for Polys {
    fn default() -> Self {
        Self {
            starts: vec![0],
            corners: Vec::new(),
        }
    }
}

impl Polys {
    pub fn push(&mut self, face: &[u32]) {
        self.corners.extend_from_slice(face);
        self.starts.push(self.corners.len() as u32);
    }

    pub fn len(&self) -> usize {
        self.starts.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = &[u32]> {
        self.starts
            .windows(2)
            .map(|w| &self.corners[w[0] as usize..w[1] as usize])
    }

    /// Every side of every face, along the face.
    pub fn edges(&self) -> impl Iterator<Item = (u32, u32)> {
        self.iter()
            .flat_map(|f| (0..f.len()).map(|i| (f[i], f[(i + 1) % f.len()])))
    }
}

/// A mesh with polygon faces.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PolyMesh {
    pub vertices: Vec<V3>,
    /// Linear RGBA per vertex, or empty.
    pub colors: Vec<[f32; 4]>,
    pub faces: Polys,
}

impl PolyMesh {
    /// Each face as a fan of triangles from its first corner, and the face each triangle is of.
    pub fn triangles(&self) -> (Vec<[u32; 3]>, Vec<u32>) {
        let (mut triangles, mut of) = (Vec::new(), Vec::new());
        for (f, face) in self.faces.iter().enumerate() {
            for i in 2..face.len() {
                triangles.push([face[0], face[i - 1], face[i]]);
                of.push(f as u32);
            }
        }
        (triangles, of)
    }

    /// How many faces have `n` corners.
    pub fn with_corners(&self, n: usize) -> usize {
        self.faces.iter().filter(|f| f.len() == n).count()
    }

    /// Drops vertices no face uses, and turns each face so that it starts at another vertex than the face before it
    /// (what glTF's ngon encoding tells faces apart by).
    fn tidy(&mut self) {
        let mut id = vec![u32::MAX; self.vertices.len()];
        let mut vertices = Vec::with_capacity(self.vertices.len());
        for c in &mut self.faces.corners {
            let old = *c as usize;
            if id[old] == u32::MAX {
                id[old] = vertices.len() as u32;
                vertices.push(self.vertices[old]);
            }
            *c = id[old];
        }
        self.vertices = vertices;
        let mut last = u32::MAX;
        for w in self.faces.starts.windows(2) {
            let face = &mut self.faces.corners[w[0] as usize..w[1] as usize];
            if face[0] == last {
                face.rotate_left(1);
            }
            last = face[0];
        }
    }
}

/// The new mesh and what was done to get it.
#[derive(Clone, Debug, Default)]
pub struct Remeshed {
    pub mesh: PolyMesh,
    /// The edge length aimed at.
    pub edge_length: f32,
    pub pieces: usize,
    /// Pieces too thin for the lattice, whose faces were kept.
    pub kept: usize,
    /// Where the direction field turns around (faces there meet in other numbers than four or six).
    pub singularities: usize,
    pub cleaned: Report,
}

/// Who watches a run: whether to stop, and how far it is (0 to 1) with what it does now.
pub struct Watch<'a> {
    pub cancelled: &'a (dyn Fn() -> bool + Sync),
    pub progress: &'a (dyn Fn(f32, &str) + Sync),
}

/// Pieces get at least this many faces before subdivision, however coarse the target.
const LEAST_FACES: f64 = 24.0;

/// Remeshes a model. Every piece of it is remeshed, small ones finer than asked when they would vanish otherwise.
pub fn remesh(
    vertices: &[V3],
    faces: &[[u32; 3]],
    settings: &Settings,
    watch: &Watch,
) -> Result<Remeshed, Stop> {
    (watch.progress)(0.0, "cleaning up");
    if faces.is_empty() {
        return Err(Stop::Invalid("the mesh has no faces".into()));
    }
    let (pieces, cleaned) = clean::clean(vertices, faces, settings.min_piece_area.max(0.0));
    if (watch.cancelled)() {
        return Err(Stop::Cancelled);
    }
    if pieces.is_empty() {
        return Err(Stop::Invalid(
            "nothing is left of the mesh after clean-up; lower the smallest piece".into(),
        ));
    }
    let area: f64 = pieces.iter().map(Piece::area).sum();
    let count: usize = pieces.iter().map(|p| p.vertices.len()).sum();
    let lattice = match settings.output {
        Output::Triangles => Lattice::Triangle,
        _ => Lattice::Square,
    };
    let edge = edge_length(area, count, lattice, settings.target)?;
    // Splitting into quads halves the edges.
    let quads = settings.output == Output::Quads;
    let scale = if quads { edge * 2.0 } else { edge };

    let done = Mutex::new(0.0f64);
    let run = |piece: &Piece| -> Result<(instant::Out, bool), Stop> {
        let own = piece.area();
        let weight = own / area;
        let (mut told, closed) = (0.0f32, piece.closed());
        let told = Mutex::new(&mut told);
        let tell = |share: f32, what: &'static str| {
            // A piece done again adds nothing.
            let mut t = told.lock().unwrap_or_else(|e| e.into_inner());
            let share = share.min(1.0 - **t).max(0.0);
            **t += share;
            let mut all = done.lock().unwrap_or_else(|e| e.into_inner());
            *all += f64::from(share) * weight;
            (watch.progress)(*all as f32, what);
        };
        // Lattice faces; one of a quad mesh becomes four.
        let least = if quads {
            LEAST_FACES / 4.0
        } else {
            LEAST_FACES
        };
        let fits = (own / (least * f64::from(face_area(1.0, lattice)))).sqrt() as f32;
        let mut scale = scale.min(fits);
        let (mut best, mut most) = (instant::Out::default(), 0.0);
        // Faces of the output at this scale.
        let wanted =
            |scale: f32| own / f64::from(face_area(scale, lattice)) * if quads { 4.0 } else { 1.0 };
        let asked = wanted(scale);
        for _ in 0..4 {
            let out = instant::remesh(
                piece.clone(),
                scale,
                lattice,
                quads,
                settings,
                watch.cancelled,
                &tell,
            )?;
            let share = out.faces.len() as f64 / wanted(scale);
            // An open piece has lost at most a little of its rim.
            let whole = if closed {
                share > 0.6 && is_closed(&out.faces)
            } else {
                share > 0.1
            };
            if whole {
                return Ok((out, false));
            }
            if share > most {
                (best, most) = (out, share);
            }
            // Only a small piece gains by a finer lattice, and one that is far too thin gains nothing.
            if own > 16.0 * least * f64::from(face_area(scale, lattice)) || share < 0.1 {
                break;
            }
            scale *= 0.5;
        }
        // Thinner than the lattice, parts of it are lost: a light piece stays as it is.
        let light =
            piece.faces.len() as f64 * if quads { 3.0 } else { 1.0 } < 500f64.max(2.0 * asked);
        if best.faces.is_empty() || (most < 0.6 && light) {
            return Ok((instant::as_it_is(piece, quads), true));
        }
        Ok((best, false))
    };
    let outs: Vec<(instant::Out, bool)> = pieces.par_iter().map(run).collect::<Result<_, _>>()?;
    let mut mesh = PolyMesh::default();
    let (mut singularities, mut kept) = (0, 0);
    for (out, as_it_was) in outs {
        kept += usize::from(as_it_was);
        let base = mesh.vertices.len() as u32;
        mesh.vertices.extend(out.vertices);
        for f in out.faces.iter() {
            mesh.faces.corners.extend(f.iter().map(|i| i + base));
            mesh.faces.starts.push(mesh.faces.corners.len() as u32);
        }
        singularities += out.singularities;
    }
    if mesh.faces.is_empty() {
        return Err(Stop::Invalid(
            "the mesh is too small for faces of this size; ask for more or shorter edges".into(),
        ));
    }
    mesh.tidy();
    (watch.progress)(1.0, "done");
    Ok(Remeshed {
        mesh,
        edge_length: edge,
        pieces: pieces.len(),
        kept,
        singularities,
        cleaned,
    })
}

fn is_closed(faces: &Polys) -> bool {
    let edges: std::collections::HashSet<(u32, u32)> = faces.edges().collect();
    edges.iter().all(|&(a, b)| edges.contains(&(b, a)))
}

/// The area of one face with edges of `edge`.
fn face_area(edge: f32, lattice: Lattice) -> f32 {
    match lattice {
        Lattice::Square => edge * edge,
        Lattice::Triangle => 3f32.sqrt() / 4.0 * edge * edge,
    }
}

/// The edge length that gives the target on a surface of `area`.
fn edge_length(area: f64, vertices: usize, lattice: Lattice, target: Target) -> Result<f32, Stop> {
    // A square lattice has as many faces as vertices, a triangle lattice twice as many.
    let per_vertex = match lattice {
        Lattice::Square => 1.0,
        Lattice::Triangle => 2.0,
    };
    let faces = match target {
        Target::EdgeLength(l) if l > 0.0 && l.is_finite() => {
            area / f64::from(face_area(1.0, lattice)) / (f64::from(l) * f64::from(l))
        }
        Target::EdgeLength(_) => {
            return Err(Stop::Invalid("the edge length must be more than 0".into()));
        }
        Target::Auto => (vertices as f64 / 16.0).max(1.0) * per_vertex,
        Target::Vertices(0) | Target::Faces(0) => {
            return Err(Stop::Invalid("the target must be more than 0".into()));
        }
        Target::Vertices(n) => f64::from(n) * per_vertex,
        Target::Faces(n) => f64::from(n),
    };
    if faces > MAX_FACES {
        return Err(Stop::Invalid(format!(
            "that would make about {faces:.0} faces; up to {MAX_FACES:.0} are made"
        )));
    }
    if let Target::EdgeLength(l) = target {
        return Ok(l);
    }
    Ok((area / faces / f64::from(face_area(1.0, lattice))).sqrt() as f32)
}

/// Gives every vertex of `to` the base colour of `from` at the nearest point of its surface: material colour times
/// texture times vertex colours, linear. `to` must lie in the frame of `from`. Nothing when `from` has no colours.
pub fn carry_colours(from: &load::Mesh, to: &mut PolyMesh) -> bool {
    if !from.has_own_colours() {
        return false;
    }
    let vertices: Vec<V3> = from.positions.iter().map(|&p| p.into()).collect();
    let tree = Bvh::new(&vertices, &from.triangles);
    let linear: Vec<f32> = (0..=255u8)
        .map(|c| {
            let c = f32::from(c) / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                libm::powf((c + 0.055) / 1.055, 2.4)
            }
        })
        .collect();
    to.colors = to
        .vertices
        .par_iter()
        .map(|&p| {
            let Some(at) = tree.nearest(p) else {
                return [1.0; 4];
            };
            let f = at.face as usize;
            let corners = from.triangles[f].map(|i| i as usize);
            let mix = |k: usize, of: &dyn Fn(usize) -> f32| -> f32 {
                debug_assert!(k < 4);
                (0..3).map(|c| of(corners[c]) * at.weights[c]).sum()
            };
            let material = &from.materials[from.tri_material[f] as usize];
            let mut c = material.base;
            if !from.colors.is_empty() {
                for (k, x) in c.iter_mut().enumerate() {
                    *x *= mix(k, &|i| from.colors[i][k]);
                }
            }
            if let (Some(t), false) = (material.texture, from.uvs.is_empty()) {
                let [u, v] = [0, 1].map(|k| mix(k, &|i| from.uvs[i][k]));
                let texel = from.textures[t].sample(u, v);
                for k in 0..3 {
                    c[k] *= linear[usize::from(texel[k])];
                }
                c[3] *= f32::from(texel[3]) / 255.0;
            }
            c.map(|x| x.clamp(0.0, 1.0))
        })
        .collect();
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The colour at the nearest point: of a texture, of a material, and nothing from a grey mesh.
    #[test]
    fn colours_come_from_the_nearest_point() {
        let dir = std::env::temp_dir().join(format!("graft-carry-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let at = |points: &[[f32; 3]]| PolyMesh {
            vertices: points.iter().map(|&p| p.into()).collect(),
            ..PolyMesh::default()
        };
        // Red and green above, blue and white below.
        for square in load::tests::squares(&dir) {
            let mut m = at(&[
                [-0.5, 0.5, 0.1],
                [0.5, 0.5, 0.0],
                [-0.5, -0.5, -0.1],
                [0.5, -0.5, 0.0],
            ]);
            assert!(carry_colours(&square, &mut m));
            assert_eq!(
                m.colors,
                [
                    [1.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0, 1.0],
                    [1.0; 4]
                ]
            );
        }
        let mut m = at(&[[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
        assert!(carry_colours(&load::tests::two_parts(&dir), &mut m));
        assert_eq!(m.colors, [[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]);
        let mut m = at(&[[0.0; 3]]);
        assert!(!carry_colours(&load::tests::quad_cube(&dir), &mut m) && m.colors.is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
