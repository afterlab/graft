//! Reading a mesh file into one flat triangle list the viewer draws and the remesher reads: GLB and glTF through the
//! `gltf` crate (scene transforms applied, base colour factors, base colour textures and vertex
//! colours), OBJ through a small reader here (positions, normals, texture coordinates, vertex
//! colours, `usemtl` with the `Kd` colour and `map_Kd` texture of its `.mtl` file). Sizes are bounded.
//! PLY is read by `ply`. Each glTF node with a mesh, and each OBJ `o` or `g` group, is a named part; an OBJ face with more
//! than three corners (and a glTF polygon in the `FB_ngon_encoding`) keeps which of its triangles' edges are the polygon's own, so the wireframe draws
//! a quad as a quad.

use std::{collections::HashMap, path::Path, sync::OnceLock};

/// Files larger than this are refused.
pub const MAX_FILE_BYTES: u64 = 1 << 30;
/// Meshes with more triangles than this are refused (the viewer draws every triangle on the CPU).
pub const MAX_TRIANGLES: usize = 8_000_000;
/// Textures are scaled down to this side.
const MAX_TEXTURE_SIDE: u32 = 4096;

/// A base colour texture in RGBA8, sRGB-encoded as stored.
pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<[u8; 4]>,
}

impl Texture {
    /// The texel at `uv` (nearest, repeating).
    pub fn sample(&self, u: f32, v: f32) -> [u8; 4] {
        let wrap = |t: f32, n: u32| {
            let t = t - t.floor();
            ((t * n as f32) as u32).min(n - 1)
        };
        self.rgba[(wrap(v, self.height) * self.width + wrap(u, self.width)) as usize]
    }

    pub fn from_image(image: image::DynamicImage) -> Self {
        let image = if image.width().max(image.height()) > MAX_TEXTURE_SIDE {
            image.resize(
                MAX_TEXTURE_SIDE,
                MAX_TEXTURE_SIDE,
                image::imageops::FilterType::Triangle,
            )
        } else {
            image
        };
        let rgba = image.into_rgba8();
        let (width, height) = rgba.dimensions();
        let rgba = rgba.into_raw().as_chunks::<4>().0.to_vec();
        Self {
            width,
            height,
            rgba,
        }
    }
}

/// What a triangle is coloured with: a linear base colour times its texture, if any.
#[derive(Clone, Copy)]
pub struct Material {
    pub base: [f32; 4],
    pub texture: Option<usize>,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            base: [0.8, 0.8, 0.8, 1.0],
            texture: None,
        }
    }
}

/// An edge the wireframe draws: two vertices and the (up to two) triangles it borders, `u32::MAX` for none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edge {
    pub a: u32,
    pub b: u32,
    pub tris: [u32; 2],
}

/// Which edges of a triangle `[v0, v1, v2]` are a polygon's own: bit 0 is v0-v1, bit 1 v1-v2, bit 2 v2-v0.
pub const ALL_EDGES: u8 = 0b111;

/// A mesh as one list of triangles. `uvs` and `colors` are empty when no part has them, else one
/// per vertex (zero and white where a part has none). Colours are linear.
#[derive(Default)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub colors: Vec<[f32; 4]>,
    pub triangles: Vec<[u32; 3]>,
    /// The material of each triangle.
    pub tri_material: Vec<u32>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    /// The centre and radius of the bounding box.
    pub center: [f32; 3],
    pub radius: f32,
    /// The bounding box's lowest and highest corner.
    pub bounds: [[f32; 3]; 2],
    /// The names of the parts and the part of each triangle.
    pub parts: Vec<String>,
    pub tri_part: Vec<u32>,
    /// Per triangle, which of its edges are its polygon's own ([`ALL_EDGES`] for a plain triangle); empty
    /// when every face is a triangle.
    pub tri_edges: Vec<u8>,
    /// How many faces had more than three corners.
    pub polygons: usize,
    /// How many of `materials` came from the file (the rest are stand-ins for faces without one).
    pub own_materials: usize,
    /// The unit of the positions: glTF is in metres, OBJ names none.
    pub units: &'static str,
    /// The wireframe's edges, made the first time a wireframe is drawn.
    edges: OnceLock<Vec<Edge>>,
}

impl Mesh {
    /// The stats line under the dock picture: vertices, triangles (and polygons), parts, materials,
    /// textures and the bounding box's size.
    pub fn stats(&self) -> String {
        let count = |n: usize, one: &str, many: &str| {
            format!("{} {}", group(n), if n == 1 { one } else { many })
        };
        let mut used: Vec<u32> = self
            .tri_material
            .iter()
            .copied()
            .filter(|&m| (m as usize) < self.own_materials)
            .collect();
        used.sort_unstable();
        used.dedup();
        let mut out = vec![
            count(self.positions.len(), "vertex", "vertices"),
            count(self.triangles.len(), "triangle", "triangles"),
        ];
        if self.polygons > 0 {
            out.push(count(self.polygons, "polygon", "polygons"));
        }
        out.push(count(self.parts.len(), "part", "parts"));
        out.push(count(used.len(), "material", "materials"));
        out.push(count(self.textures.len(), "texture", "textures"));
        out.push(self.size_label());
        out.join(" \u{b7} ")
    }

    /// The bounding box's size, `2.00 × 1.00 × 0.500 m` (OBJ: `units`).
    pub fn size_label(&self) -> String {
        let [lo, hi] = self.bounds;
        let side = |k: usize| length_label(hi[k] - lo[k]);
        format!(
            "{} \u{d7} {} \u{d7} {} {}",
            side(0),
            side(1),
            side(2),
            self.units
        )
    }

    /// Whether the model brings its own look: a texture, vertex colours or a material colour other
    /// than the stand-in grey.
    pub fn has_own_colours(&self) -> bool {
        !self.textures.is_empty()
            || !self.colors.is_empty()
            || self.materials[..self.own_materials.min(self.materials.len())]
                .iter()
                .any(|m| m.base != Material::default().base)
    }

    /// Whether the model has texture coordinates.
    pub fn has_uvs(&self) -> bool {
        !self.uvs.is_empty()
    }

    /// The edges the wireframe draws, each once (vertices at one position count as one): every
    /// triangle edge, or for polygon faces only the polygon's own edges.
    pub fn edges(&self) -> &[Edge] {
        self.edges.get_or_init(|| self.make_edges())
    }

    fn make_edges(&self) -> Vec<Edge> {
        // Vertices at the same position (split by a seam in uvs or normals) are one.
        let mut weld: HashMap<[u32; 3], u32> = HashMap::with_capacity(self.positions.len());
        let ids: Vec<u32> = self
            .positions
            .iter()
            .map(|p| {
                let next = weld.len() as u32;
                *weld.entry(p.map(f32::to_bits)).or_insert(next)
            })
            .collect();
        drop(weld);
        // (smaller id, larger id, triangle, corner), sorted so each edge's rows sit together.
        let mut rows: Vec<(u64, u32, u8)> = Vec::with_capacity(self.triangles.len() * 3);
        for (t, tri) in self.triangles.iter().enumerate() {
            let mask = self.tri_edges.get(t).copied().unwrap_or(ALL_EDGES);
            for k in 0..3u8 {
                if mask & (1 << k) == 0 {
                    continue;
                }
                let (a, b) = (
                    ids[tri[k as usize] as usize],
                    ids[tri[(k as usize + 1) % 3] as usize],
                );
                if a == b {
                    continue;
                }
                let key = (u64::from(a.min(b)) << 32) | u64::from(a.max(b));
                rows.push((key, t as u32, k));
            }
        }
        rows.sort_unstable();
        let mut edges: Vec<Edge> = Vec::with_capacity(rows.len() / 2 + 1);
        let mut last = u64::MAX;
        for (key, t, k) in rows {
            if key == last {
                let edge = edges.last_mut().expect("an edge");
                if edge.tris[1] == u32::MAX {
                    edge.tris[1] = t;
                }
                continue;
            }
            last = key;
            let tri = self.triangles[t as usize];
            edges.push(Edge {
                a: tri[k as usize],
                b: tri[(k as usize + 1) % 3],
                tris: [t, u32::MAX],
            });
        }
        edges
    }

    /// Fill what the rasteriser needs: per-vertex normals (smooth, from the faces) where the file had
    /// none, the bounds, and a default material.
    fn finish(mut self, had_normals: Vec<bool>) -> Result<Self, String> {
        if self.triangles.is_empty() {
            return Err("the file has no triangles".into());
        }
        if self.materials.is_empty() {
            self.materials.push(Material::default());
        }
        if self.parts.is_empty() {
            self.parts.push("Part 1".into());
        }
        self.tri_part.resize(self.triangles.len(), 0);
        if self.polygons == 0 {
            self.tri_edges.clear();
        }
        if had_normals.iter().any(|h| !h) {
            let mut sum = vec![[0.0f32; 3]; self.positions.len()];
            for t in &self.triangles {
                let [a, b, c] = t.map(|i| self.positions[i as usize]);
                // Area-weighted face normal.
                let n = cross(sub(b, a), sub(c, a));
                for &i in t {
                    if !had_normals[i as usize] {
                        let s = &mut sum[i as usize];
                        *s = [s[0] + n[0], s[1] + n[1], s[2] + n[2]];
                    }
                }
            }
            for (i, s) in sum.into_iter().enumerate() {
                if !had_normals[i] {
                    self.normals[i] = normalize(s);
                }
            }
        }
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in &self.positions {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        self.center = [
            (lo[0] + hi[0]) / 2.0,
            (lo[1] + hi[1]) / 2.0,
            (lo[2] + hi[2]) / 2.0,
        ];
        self.radius = (length(sub(hi, lo)) / 2.0).max(1e-6);
        self.bounds = [lo, hi];
        if !self.radius.is_finite() {
            return Err("the mesh has positions that are not finite".into());
        }
        Ok(self)
    }
}

/// A length with three significant digits: `12.3`, `1.25`, `0.500`.
fn length_label(x: f32) -> String {
    let a = x.abs();
    if a >= 100.0 {
        format!("{x:.0}")
    } else if a >= 10.0 {
        format!("{x:.1}")
    } else if a >= 1.0 {
        format!("{x:.2}")
    } else {
        format!("{x:.3}")
    }
}

/// `12345` as `12,345`.
pub fn group(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length(a: [f32; 3]) -> f32 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

pub fn normalize(a: [f32; 3]) -> [f32; 3] {
    let l = length(a);
    if l > 1e-20 {
        [a[0] / l, a[1] / l, a[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// sRGB-encoded 0..1 to linear.
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Whether a file is of the type `mime`: by its own mime (`model/obj`, `model/gltf-binary`,
/// `model/gltf+json`) or, failing that, its extension `ext`.
fn is(path: &Path, own: &str, mime: &str, ext: &str) -> bool {
    let has = path.extension().and_then(|e| e.to_str());
    own == mime
        || (!own.starts_with("model/gltf") && has.is_some_and(|e| e.eq_ignore_ascii_case(ext)))
}

/// Read the mesh file at `path` (`mime` as the record gives it, empty when unknown).
pub fn load(path: &Path, mime: &str) -> Result<Mesh, String> {
    // The glTF reader trusts the lengths a file states and panics on a wrong one: that is a damaged file, not a fault here.
    std::panic::catch_unwind(|| read(path, mime)).unwrap_or_else(|_| Err(DAMAGED.into()))
}

const DAMAGED: &str = "the file is damaged";

fn read(path: &Path, mime: &str) -> Result<Mesh, String> {
    let length = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if length > MAX_FILE_BYTES {
        return Err("the file is larger than the mesh viewer accepts".into());
    }
    if is(path, mime, "model/obj", "obj") {
        load_obj(path)
    } else if is(path, mime, "model/ply", "ply") {
        crate::ply::load(path)?.finish()
    } else {
        load_gltf(path)
    }
}

fn mat_mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    // Column-major, as glTF stores them: out[c][r] = sum_k a[k][r] * b[c][k].
    let mut out = [[0.0; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = (0..4).map(|k| a[k][r] * b[c][k]).sum();
        }
    }
    out
}

fn transform_point(m: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    let v = |r: usize| m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r];
    let w = v(3);
    let w = if w.abs() > 1e-20 { w } else { 1.0 };
    [v(0) / w, v(1) / w, v(2) / w]
}

/// The normal matrix: the cofactors of the upper 3x3 (the inverse transpose up to scale).
fn normal_matrix(m: &[[f32; 4]; 4]) -> [[f32; 3]; 3] {
    let col = |c: usize| [m[c][0], m[c][1], m[c][2]];
    let (a, b, c) = (col(0), col(1), col(2));
    let det = a[0] * (b[1] * c[2] - b[2] * c[1]) - b[0] * (a[1] * c[2] - a[2] * c[1])
        + c[0] * (a[1] * b[2] - a[2] * b[1]);
    let s = if det < 0.0 { -1.0 } else { 1.0 };
    let (x, y, z) = (cross(b, c), cross(c, a), cross(a, b));
    [x, y, z].map(|v| v.map(|e| e * s))
}

fn transform_normal(n: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    normalize([
        n[0][0] * v[0] + n[1][0] * v[1] + n[2][0] * v[2],
        n[0][1] * v[0] + n[1][1] * v[1] + n[2][1] * v[2],
        n[0][2] * v[0] + n[1][2] * v[1] + n[2][2] * v[2],
    ])
}

/// What one load is building: the mesh and which vertices came with a normal.
pub(crate) struct Builder {
    pub(crate) mesh: Mesh,
    had_normals: Vec<bool>,
    any_uv: bool,
    any_color: bool,
}

impl Builder {
    pub(crate) fn new() -> Self {
        Self {
            mesh: Mesh::default(),
            had_normals: Vec::new(),
            any_uv: false,
            any_color: false,
        }
    }

    fn check_size(&self, more: usize) -> Result<(), String> {
        if self.mesh.triangles.len() + more > MAX_TRIANGLES {
            return Err(format!(
                "the mesh has more than {} triangles, more than the viewer draws",
                group(MAX_TRIANGLES)
            ));
        }
        Ok(())
    }

    /// A list of vertices or indices is no longer than the most triangles there may be can use.
    pub(crate) fn check_vertices(&self, more: usize) -> Result<(), String> {
        if more > 3 * MAX_TRIANGLES - self.mesh.positions.len().min(3 * MAX_TRIANGLES) {
            return Err(format!(
                "the mesh has more than {} vertices, more than the viewer draws",
                group(3 * MAX_TRIANGLES)
            ));
        }
        Ok(())
    }

    /// Start a part named `name` (or "Part N" when it has none) and return its index.
    pub(crate) fn part(&mut self, name: Option<&str>) -> u32 {
        let n = self.mesh.parts.len();
        let name = name.map(str::trim).filter(|s| !s.is_empty());
        self.mesh
            .parts
            .push(name.map_or_else(|| format!("Part {}", n + 1), str::to_owned));
        n as u32
    }

    /// A vertex with only a position.
    pub(crate) fn vertex(&mut self, position: [f32; 3]) {
        self.mesh.positions.push(position);
        self.mesh.normals.push([0.0, 0.0, 1.0]);
        self.had_normals.push(false);
    }

    /// The linear colour of the last vertex.
    pub(crate) fn colour(&mut self, colour: [f32; 4]) {
        self.any_color = true;
        self.mesh
            .colors
            .resize(self.mesh.positions.len() - 1, [1.0; 4]);
        self.mesh.colors.push(colour);
    }

    /// A face of three or more corners, as a fan of triangles: the first has the polygon's first edge, the
    /// last its closing one, and each the edge opposite the first corner.
    pub(crate) fn polygon(&mut self, face: &[u32], material: u32, part: u32) -> Result<(), String> {
        let n = face.len();
        self.check_size(n - 2)?;
        if n > 3 {
            self.mesh.polygons += 1;
        }
        for i in 2..n {
            self.mesh.triangles.push([face[0], face[i - 1], face[i]]);
            self.mesh.tri_material.push(material);
            self.mesh.tri_part.push(part);
            let first = if i == 2 { 1 } else { 0 };
            let closing = if i == n - 1 { 4 } else { 0 };
            self.mesh.tri_edges.push(first | 2 | closing);
        }
        Ok(())
    }

    /// Give every vertex a uv and a colour once any part has them.
    fn pad(&mut self) {
        let n = self.mesh.positions.len();
        if self.any_uv {
            self.mesh.uvs.resize(n, [0.0, 0.0]);
        }
        if self.any_color {
            self.mesh.colors.resize(n, [1.0; 4]);
        }
    }

    pub(crate) fn finish(mut self) -> Result<Mesh, String> {
        self.pad();
        self.mesh.finish(self.had_normals)
    }
}

/// Extensions that move the geometry out of plain accessors; such files cannot be drawn.
const COMPRESSED: [&str; 3] = [
    "KHR_draco_mesh_compression",
    "EXT_meshopt_compression",
    "KHR_mesh_quantization",
];

fn compressed(ext: &str) -> String {
    format!(
        "the file is compressed ({ext}), which the viewer cannot read; export it without compression to see it here"
    )
}

/// Whether an index in the file points past the list it is for (the reader would panic on it).
fn has_bad_index(document: &gltf::Document) -> bool {
    use gltf::json::validation::{Error, Validate};
    let (root, mut bad) = (document.as_json(), false);
    root.validate(root, gltf::json::Path::new, &mut |_, e| {
        bad |= e == Error::IndexOutOfBounds
    });
    bad
}

fn load_gltf(path: &Path) -> Result<Mesh, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let gltf::Gltf { document, blob } = gltf::Gltf::from_slice_without_validation(&bytes)
        .map_err(|_| "the file is damaged or not a glTF file")?;
    drop(bytes);
    if let Some(ext) = document
        .extensions_required()
        .find(|e| COMPRESSED.contains(e))
    {
        return Err(compressed(ext));
    }
    if has_bad_index(&document) {
        return Err(DAMAGED.into());
    }
    let base = path.parent();
    let buffers = gltf::import_buffers(&document, base, blob)
        .map_err(|e| format!("the file's buffers cannot be read: {e}"))?;

    let mut b = Builder::new();
    // Materials by index; one more at the end for primitives without a material. Textures decode
    // once each; one that cannot be decoded leaves its material untextured.
    let mut texture_of_image: HashMap<usize, Option<usize>> = HashMap::new();
    for material in document.materials() {
        let pbr = material.pbr_metallic_roughness();
        let texture = pbr.base_color_texture().and_then(|info| {
            let source = info.texture().source();
            *texture_of_image.entry(source.index()).or_insert_with(|| {
                let data = gltf::image::Data::from_source(source.source(), base, &buffers).ok()?;
                let texture = texture_from_gltf(data)?;
                b.mesh.textures.push(texture);
                Some(b.mesh.textures.len() - 1)
            })
        });
        b.mesh.materials.push(Material {
            base: pbr.base_color_factor(),
            texture,
        });
    }
    let fallback = b.mesh.materials.len() as u32;
    b.mesh.own_materials = b.mesh.materials.len();
    b.mesh.materials.push(Material::default());
    b.mesh.units = "m";

    let identity = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next());
    match scene {
        Some(scene) => {
            let mut stack: Vec<(gltf::Node, [[f32; 4]; 4])> =
                scene.nodes().map(|n| (n, identity)).collect();
            let mut visited = 0usize;
            while let Some((node, parent)) = stack.pop() {
                visited += 1;
                if visited > 1_000_000 {
                    return Err("the scene's node tree is too deep".into());
                }
                let world = mat_mul(&parent, &node.transform().matrix());
                if let Some(mesh) = node.mesh() {
                    let part = b.part(node.name().or(mesh.name()));
                    add_gltf_mesh(&mut b, &mesh, &world, &buffers, fallback, part)?;
                }
                stack.extend(node.children().map(|c| (c, world)));
            }
        }
        // No scene: every mesh as stored.
        None => {
            for mesh in document.meshes() {
                let part = b.part(mesh.name());
                add_gltf_mesh(&mut b, &mesh, &identity, &buffers, fallback, part)?;
            }
        }
    }
    // A file may name its compression without requiring it, and then holds no plain triangles.
    let ext = document.extensions_used().find(|e| COMPRESSED.contains(e));
    b.finish().map_err(|e| ext.map_or(e, compressed))
}

fn texture_from_gltf(data: gltf::image::Data) -> Option<Texture> {
    use gltf::image::Format;
    let (w, h) = (data.width, data.height);
    let image = match data.format {
        Format::R8G8B8A8 => {
            image::DynamicImage::ImageRgba8(image::RgbaImage::from_raw(w, h, data.pixels)?)
        }
        Format::R8G8B8 => {
            image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, data.pixels)?)
        }
        Format::R8 => {
            image::DynamicImage::ImageLuma8(image::GrayImage::from_raw(w, h, data.pixels)?)
        }
        Format::R8G8 => {
            image::DynamicImage::ImageLumaA8(image::ImageBuffer::from_raw(w, h, data.pixels)?)
        }
        // 16-bit and float textures: the high byte of each channel is enough for a preview.
        Format::R16G16B16A16 | Format::R16G16B16 | Format::R16 | Format::R16G16 => {
            let channels = match data.format {
                Format::R16G16B16A16 => 4,
                Format::R16G16B16 => 3,
                Format::R16G16 => 2,
                _ => 1,
            };
            let bytes: Vec<u8> = data
                .pixels
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c).to_be_bytes()[0])
                .collect();
            match channels {
                4 => image::DynamicImage::ImageRgba8(image::RgbaImage::from_raw(w, h, bytes)?),
                3 => image::DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, bytes)?),
                2 => image::DynamicImage::ImageLumaA8(image::ImageBuffer::from_raw(w, h, bytes)?),
                _ => image::DynamicImage::ImageLuma8(image::GrayImage::from_raw(w, h, bytes)?),
            }
        }
        Format::R32G32B32FLOAT | Format::R32G32B32A32FLOAT => return None,
    };
    Some(Texture::from_image(image))
}

fn add_gltf_mesh(
    b: &mut Builder,
    mesh: &gltf::Mesh,
    world: &[[f32; 4]; 4],
    buffers: &[gltf::buffer::Data],
    fallback: u32,
    part: u32,
) -> Result<(), String> {
    use gltf::mesh::Mode;
    let normal_m = normal_matrix(world);
    for prim in mesh.primitives() {
        let mode = prim.mode();
        if !matches!(
            mode,
            Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan
        ) {
            continue;
        }
        // A sparse list may state any length without holding it.
        let positions = prim.get(&gltf::Semantic::Positions);
        b.check_vertices(positions.map_or(0, |a| a.count()))?;
        if prim
            .indices()
            .is_some_and(|a| a.count() > 3 * MAX_TRIANGLES)
        {
            b.check_size(MAX_TRIANGLES + 1)?;
        }
        let reader = prim.reader(|buffer| buffers.get(buffer.index()).map(|d| &d.0[..]));
        let Some(positions) = reader.read_positions() else {
            // Positions that are stored but cannot be read: the file states more than it holds.
            if prim
                .get(&gltf::Semantic::Positions)
                .is_some_and(|a| a.view().is_some())
            {
                return Err(DAMAGED.into());
            }
            continue;
        };
        let start = b.mesh.positions.len();
        b.mesh
            .positions
            .extend(positions.map(|p| transform_point(world, p)));
        let count = b.mesh.positions.len() - start;
        match reader.read_normals() {
            Some(normals) => {
                b.mesh
                    .normals
                    .extend(normals.take(count).map(|n| transform_normal(&normal_m, n)));
                b.mesh.normals.resize(start + count, [0.0, 0.0, 1.0]);
                b.had_normals.resize(start + count, true);
            }
            None => {
                b.mesh.normals.resize(start + count, [0.0, 0.0, 1.0]);
                b.had_normals.resize(start + count, false);
            }
        }
        let material = prim.material();
        let uv_set = material
            .pbr_metallic_roughness()
            .base_color_texture()
            .map_or(0, |t| t.tex_coord());
        if let Some(uvs) = reader.read_tex_coords(uv_set) {
            if !b.any_uv {
                b.any_uv = true;
                b.mesh.uvs.resize(start, [0.0, 0.0]);
            }
            b.mesh.uvs.extend(uvs.into_f32().take(count));
        }
        if let Some(colors) = reader.read_colors(0) {
            if !b.any_color {
                b.any_color = true;
                b.mesh.colors.resize(start, [1.0; 4]);
            }
            b.mesh.colors.extend(colors.into_rgba_f32().take(count));
        }
        b.pad();
        let indices: Vec<u32> = match reader.read_indices() {
            Some(i) => i.into_u32().collect(),
            None => (0..count as u32).collect(),
        };
        let corner = |i: u32| -> Result<u32, String> {
            if (i as usize) < count {
                Ok(start as u32 + i)
            } else {
                Err("a primitive's index is past its vertices".into())
            }
        };
        let tris: Vec<[u32; 3]> = match mode {
            Mode::Triangles => indices.as_chunks::<3>().0.to_vec(),
            Mode::TriangleStrip => (2..indices.len())
                .map(|i| {
                    if i % 2 == 0 {
                        [indices[i - 2], indices[i - 1], indices[i]]
                    } else {
                        [indices[i - 1], indices[i - 2], indices[i]]
                    }
                })
                .collect(),
            _ => (2..indices.len())
                .map(|i| [indices[0], indices[i - 1], indices[i]])
                .collect(),
        };
        b.check_size(tris.len())?;
        let m = material.index().map_or(fallback, |i| i as u32);
        if mode == Mode::Triangles && prim.extension_value("FB_ngon_encoding").is_some() {
            // Triangles in a row that start at one vertex are one polygon.
            b.mesh.tri_edges.resize(b.mesh.triangles.len(), ALL_EDGES);
            for fan in tris.chunk_by(|a, b| a[0] == b[0]) {
                let mut face = vec![fan[0][0], fan[0][1]];
                face.extend(fan.iter().map(|t| t[2]));
                for i in &mut face {
                    *i = corner(*i)?;
                }
                b.polygon(&face, m, part)?;
            }
            continue;
        }
        for t in tris {
            b.mesh
                .triangles
                .push([corner(t[0])?, corner(t[1])?, corner(t[2])?]);
            b.mesh.tri_material.push(m);
            b.mesh.tri_part.push(part);
        }
    }
    Ok(())
}

/// The `Kd` colours and `map_Kd` textures of an `.mtl` file, by material name.
fn read_mtl(path: &Path, mesh: &mut Mesh) -> HashMap<String, u32> {
    let mut names = HashMap::new();
    let Ok(text) = std::fs::read_to_string(path) else {
        return names;
    };
    let dir = path.parent().unwrap_or(Path::new(""));
    let mut current: Option<u32> = None;
    for line in text.lines() {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("newmtl") => {
                let name = words.collect::<Vec<_>>().join(" ");
                mesh.materials.push(Material::default());
                let index = (mesh.materials.len() - 1) as u32;
                names.insert(name, index);
                current = Some(index);
            }
            Some("Kd") => {
                if let Some(i) = current {
                    let c: Vec<f32> = words.filter_map(|w| w.parse().ok()).collect();
                    if c.len() >= 3 {
                        mesh.materials[i as usize].base = [
                            srgb_to_linear(c[0]),
                            srgb_to_linear(c[1]),
                            srgb_to_linear(c[2]),
                            1.0,
                        ];
                    }
                }
            }
            Some("map_Kd") => {
                // Options come first; the file name is the last word.
                if let (Some(i), Some(file)) = (current, words.last()) {
                    let texture = image::ImageReader::open(dir.join(file.replace('\\', "/")))
                        .ok()
                        .and_then(|r| r.with_guessed_format().ok())
                        .and_then(|r| r.decode().ok());
                    if let Some(texture) = texture {
                        mesh.textures.push(Texture::from_image(texture));
                        let m = &mut mesh.materials[i as usize];
                        m.texture = Some(mesh.textures.len() - 1);
                        // A map with Kd left at its default shows the map's own colours.
                        if m.base == Material::default().base {
                            m.base = [1.0; 4];
                        }
                    }
                }
            }
            _ => {}
        }
    }
    names
}

fn load_obj(path: &Path) -> Result<Mesh, String> {
    // Names and comments may be in any encoding; the numbers are plain text.
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&bytes);
    let dir = path.parent().unwrap_or(Path::new(""));
    let mut b = Builder::new();
    let mut v: Vec<[f32; 3]> = Vec::new();
    let mut vt: Vec<[f32; 2]> = Vec::new();
    let mut vn: Vec<[f32; 3]> = Vec::new();
    let mut vc: Vec<[f32; 4]> = Vec::new();
    let mut names: HashMap<String, u32> = HashMap::new();
    let mut material = 0u32;
    let mut have_default = false;
    // The `o` or `g` name the next faces belong to; its part is made at its first face.
    let mut group_name: Option<String> = None;
    let mut groups: HashMap<Option<String>, u32> = HashMap::new();
    // One mesh vertex per distinct (position, uv, normal) corner.
    let mut corners: HashMap<(u32, u32, u32), u32> = HashMap::new();
    let parse = |w: Option<&str>| w.and_then(|w| w.parse::<f32>().ok()).unwrap_or(0.0);
    for line in text.lines() {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("v") => {
                let p = [
                    parse(words.next()),
                    parse(words.next()),
                    parse(words.next()),
                ];
                v.push(p);
                // "v x y z r g b": vertex colours, as many exporters write them.
                let rest: Vec<f32> = words.filter_map(|w| w.parse().ok()).collect();
                if rest.len() >= 3 {
                    if vc.is_empty() {
                        vc.resize(v.len() - 1, [1.0; 4]);
                    }
                    vc.push([
                        srgb_to_linear(rest[0]),
                        srgb_to_linear(rest[1]),
                        srgb_to_linear(rest[2]),
                        1.0,
                    ]);
                } else if !vc.is_empty() {
                    vc.push([1.0; 4]);
                }
            }
            // OBJ counts v from the bottom of the picture, glTF and the rasteriser from the top.
            Some("vt") => vt.push([parse(words.next()), 1.0 - parse(words.next())]),
            Some("vn") => vn.push(normalize([
                parse(words.next()),
                parse(words.next()),
                parse(words.next()),
            ])),
            Some("mtllib") => {
                let file = words.collect::<Vec<_>>().join(" ");
                names.extend(read_mtl(&dir.join(file.replace('\\', "/")), &mut b.mesh));
            }
            Some("o" | "g") => {
                let name = words.collect::<Vec<_>>().join(" ");
                group_name = (!name.trim().is_empty()).then_some(name);
            }
            Some("usemtl") => {
                let name = words.collect::<Vec<_>>().join(" ");
                material = match names.get(&name) {
                    Some(&i) => i,
                    None => u32::MAX,
                };
            }
            Some("f") => {
                let mut face = Vec::with_capacity(4);
                for word in words {
                    let mut parts = word.split('/');
                    // 1-based; negative counts back from the end; 0 = none.
                    let index = |s: Option<&str>, len: usize| -> u32 {
                        match s.and_then(|s| s.parse::<i64>().ok()) {
                            Some(i) if i > 0 && (i as usize) <= len => i as u32,
                            Some(i) if i < 0 && ((-i) as usize) <= len => {
                                (len as i64 + i + 1) as u32
                            }
                            _ => 0,
                        }
                    };
                    let key = (
                        index(parts.next(), v.len()),
                        index(parts.next(), vt.len()),
                        index(parts.next(), vn.len()),
                    );
                    if key.0 == 0 {
                        return Err("a face refers to a vertex that does not exist".into());
                    }
                    let next = b.mesh.positions.len() as u32;
                    let id = *corners.entry(key).or_insert_with(|| {
                        b.mesh.positions.push(v[key.0 as usize - 1]);
                        match key.2 {
                            0 => {
                                b.mesh.normals.push([0.0, 0.0, 1.0]);
                                b.had_normals.push(false);
                            }
                            n => {
                                b.mesh.normals.push(vn[n as usize - 1]);
                                b.had_normals.push(true);
                            }
                        }
                        b.mesh.uvs.push(if key.1 == 0 {
                            [0.0, 0.0]
                        } else {
                            vt[key.1 as usize - 1]
                        });
                        b.mesh
                            .colors
                            .push(vc.get(key.0 as usize - 1).copied().unwrap_or([1.0; 4]));
                        next
                    });
                    face.push(id);
                }
                if face.len() < 3 {
                    continue;
                }
                let m = if material == u32::MAX || b.mesh.materials.is_empty() {
                    have_default = true;
                    u32::MAX
                } else {
                    material
                };
                let p = match groups.get(&group_name) {
                    Some(&p) => p,
                    None => {
                        let p = b.part(group_name.as_deref());
                        groups.insert(group_name.clone(), p);
                        p
                    }
                };
                b.polygon(&face, m, p)?;
            }
            _ => {}
        }
    }
    b.mesh.own_materials = b.mesh.materials.len();
    b.mesh.units = "units";
    if have_default {
        b.mesh.materials.push(Material::default());
        let fallback = (b.mesh.materials.len() - 1) as u32;
        for m in &mut b.mesh.tri_material {
            if *m == u32::MAX {
                *m = fallback;
            }
        }
    }
    if vt.is_empty() {
        b.mesh.uvs.clear();
    }
    if vc.is_empty() {
        b.mesh.colors.clear();
    }
    b.finish()
}

#[cfg(any(test, feature = "test-support"))]
pub mod tests {
    use super::{Mesh, load};
    use std::path::Path;
    #[cfg(test)]
    use std::path::PathBuf;

    /// A 2 x 2 picture: red and green above, blue and white below.
    fn texture() -> Vec<u8> {
        let mut png = Vec::new();
        let pixels = vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        image::RgbImage::from_raw(2, 2, pixels)
            .unwrap()
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        png
    }

    /// A square facing +z with that picture on it, as glTF JSON (changed by `edit`) and its binary part.
    fn glb(edit: impl Fn(String) -> String) -> Vec<u8> {
        let mut bin = Vec::new();
        for v in [
            -1.0f32, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, 0.0, -1.0, 1.0, 0.0,
        ] {
            bin.extend(v.to_le_bytes());
        }
        for v in [0.0f32, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0] {
            bin.extend(v.to_le_bytes());
        }
        for i in [0u16, 1, 2, 0, 2, 3] {
            bin.extend(i.to_le_bytes());
        }
        let png = texture();
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
            "meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"TEXCOORD_0":1}},"indices":2,"material":0}}]}}],
            "materials":[{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}}}}],
            "textures":[{{"source":0}}],"images":[{{"bufferView":3,"mimeType":"image/png"}}],
            "accessors":[{{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[-1,-1,0],"max":[1,1,0]}},
            {{"bufferView":1,"componentType":5126,"count":4,"type":"VEC2"}},{{"bufferView":2,"componentType":5123,"count":6,"type":"SCALAR"}}],
            "bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":48}},{{"buffer":0,"byteOffset":48,"byteLength":32}},
            {{"buffer":0,"byteOffset":80,"byteLength":12}},{{"buffer":0,"byteOffset":92,"byteLength":{}}}],"buffers":[{{"byteLength":{}}}]}}"#,
            png.len(),
            bin.len() + png.len()
        );
        bin.extend(png);
        let mut json = edit(json).into_bytes();
        json.resize(json.len().next_multiple_of(4), b' ');
        bin.resize(bin.len().next_multiple_of(4), 0);
        let mut out = b"glTF".to_vec();
        for n in [
            2,
            12 + 8 + json.len() + 8 + bin.len(),
            json.len(),
            0x4E4F_534A,
        ] {
            out.extend((n as u32).to_le_bytes());
        }
        out.extend(json);
        for n in [bin.len(), 0x004E_4942] {
            out.extend((n as u32).to_le_bytes());
        }
        out.extend(bin);
        out
    }

    #[cfg(test)]
    fn folder(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("graft-mesh-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// The same square as a GLB and as an OBJ with its material file and picture.
    pub fn squares(dir: &Path) -> [Mesh; 2] {
        std::fs::write(dir.join("square.glb"), glb(|json| json)).unwrap();
        std::fs::write(dir.join("square.png"), texture()).unwrap();
        std::fs::write(
            dir.join("square.mtl"),
            "newmtl skin\nKd 1 1 1\nmap_Kd square.png\n",
        )
        .unwrap();
        let obj = "# caf\u{e9}\nmtllib square.mtl\nv -1 -1 0\nv 1 -1 0\nv 1 1 0\nv -1 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl skin\nf 1/1 2/2 3/3 4/4\n";
        // The comment in Latin-1, which is not UTF-8.
        let obj: Vec<u8> = obj.chars().map(|c| c as u8).collect();
        std::fs::write(dir.join("square.obj"), obj).unwrap();
        ["square.glb", "square.obj"].map(|f| load(&dir.join(f), "").unwrap())
    }

    /// A cube of six quads (no normals or uvs), wound outwards.
    pub fn quad_cube(dir: &Path) -> Mesh {
        let obj = "v -1 -1 -1\nv 1 -1 -1\nv 1 1 -1\nv -1 1 -1\nv -1 -1 1\nv 1 -1 1\nv 1 1 1\nv -1 1 1\n\
                   f 5 6 7 8\nf 2 1 4 3\nf 1 5 8 4\nf 6 2 3 7\nf 8 7 3 4\nf 1 2 6 5\n";
        std::fs::write(dir.join("cube.obj"), obj).unwrap();
        load(&dir.join("cube.obj"), "model/obj").unwrap()
    }

    /// Two squares side by side, parts "left" (red) and "right" (blue), with uvs.
    pub fn two_parts(dir: &Path) -> Mesh {
        std::fs::write(
            dir.join("parts.mtl"),
            "newmtl red\nKd 1 0 0\nnewmtl blue\nKd 0 0 1\n",
        )
        .unwrap();
        let obj = "mtllib parts.mtl\nv -2 -1 0\nv 0 -1 0\nv 0 1 0\nv -2 1 0\nv 0 -1 0\nv 2 -1 0\nv 2 1 0\nv 0 1 0\n\
                   vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\no left\nusemtl red\nf 1/1 2/2 3/3 4/4\no right\nusemtl blue\nf 5/1 6/2 7/3 8/4\n";
        std::fs::write(dir.join("parts.obj"), obj).unwrap();
        load(&dir.join("parts.obj"), "").unwrap()
    }

    /// A wavy sheet of `nx` x `nz` squares (two triangles each) with uvs, its halves two parts.
    pub fn wavy_sheet(nx: usize, nz: usize) -> Mesh {
        let mut mesh = Mesh::default();
        for j in 0..=nz {
            for i in 0..=nx {
                let (u, v) = (i as f32 / nx as f32, j as f32 / nz as f32);
                let y = 0.1 * (u * 25.0).sin() * (v * 17.0).cos();
                mesh.positions.push([u * 2.0 - 1.0, y, v * 2.0 - 1.0]);
                mesh.normals.push([0.0, 1.0, 0.0]);
                mesh.uvs.push([u, v]);
            }
        }
        let at = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
        for j in 0..nz {
            for i in 0..nx {
                let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                let part = u32::from(i >= nx / 2);
                mesh.triangles.extend([[a, d, c], [a, c, b]]);
                mesh.tri_part.extend([part, part]);
            }
        }
        mesh.tri_material = vec![0; mesh.triangles.len()];
        mesh.parts = vec!["near".into(), "far".into()];
        let n = mesh.positions.len();
        mesh.finish(vec![false; n]).unwrap()
    }

    /// Nodes give glTF parts their names (else their mesh's, else "Part N"); OBJ `o` and `g` do for OBJ,
    /// and a face of more than three corners keeps only its own edges for the wireframe.
    #[test]
    fn parts_and_polygon_edges_are_kept() {
        let dir = folder("parts");
        std::fs::write(
            dir.join("lid.glb"),
            glb(|j| {
                j.replace(
                    r#""nodes":[{"mesh":0}]"#,
                    r#""nodes":[{"mesh":0,"name":"lid"}]"#,
                )
            }),
        )
        .unwrap();
        let lid = load(&dir.join("lid.glb"), "").unwrap();
        assert_eq!(lid.parts, ["lid"]);
        let [glb_square, obj_square] = squares(&dir);
        assert_eq!(glb_square.parts, ["Part 1"]);
        assert_eq!(
            (glb_square.edges().len(), glb_square.polygons),
            (5, 0),
            "two triangles: the diagonal is an edge"
        );
        assert_eq!(
            (obj_square.edges().len(), obj_square.polygons),
            (4, 1),
            "one quad: no diagonal"
        );
        let parts = two_parts(&dir);
        assert_eq!(parts.parts, ["left", "right"]);
        assert_eq!(parts.tri_part, [0, 0, 1, 1]);
        assert_eq!(parts.edges().len(), 7, "the shared side once");
        let cube = quad_cube(&dir);
        assert_eq!(
            (cube.triangles.len(), cube.polygons, cube.edges().len()),
            (12, 6, 12)
        );
        assert!(
            cube.edges().iter().all(|e| e.tris[1] != u32::MAX),
            "closed: every edge has two faces"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The stats line names vertices, triangles, polygons, parts, materials, textures and the box's size.
    #[test]
    fn the_stats_line_counts_what_the_model_holds() {
        let dir = folder("stats");
        let [glb_square, obj_square] = squares(&dir);
        assert_eq!(
            glb_square.stats(),
            "4 vertices \u{b7} 2 triangles \u{b7} 1 part \u{b7} 1 material \u{b7} 1 texture \u{b7} 2.00 \u{d7} 2.00 \u{d7} 0.000 m"
        );
        assert_eq!(
            obj_square.stats(),
            "4 vertices \u{b7} 2 triangles \u{b7} 1 polygon \u{b7} 1 part \u{b7} 1 material \u{b7} 1 texture \u{b7} 2.00 \u{d7} 2.00 \u{d7} 0.000 units"
        );
        let cube = quad_cube(&dir);
        assert!(
            cube.stats()
                .contains("6 polygons \u{b7} 1 part \u{b7} 0 materials \u{b7} 0 textures"),
            "{}",
            cube.stats()
        );
        assert!(!cube.has_own_colours() && !cube.has_uvs());
        assert!(two_parts(&dir).has_own_colours() && glb_square.has_own_colours());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// GLB counts a picture's rows from the top and OBJ from the bottom: both put red at the top left.
    #[test]
    fn a_glb_and_an_obj_show_the_texture_the_same_way_up() {
        let dir = folder("same");
        for mesh in squares(&dir) {
            assert_eq!((mesh.triangles.len(), mesh.textures.len()), (2, 1));
            let corner = |p: [f32; 2]| {
                let at = mesh
                    .positions
                    .iter()
                    .position(|q| q[0] == p[0] && q[1] == p[1])
                    .unwrap();
                let [u, v] = mesh.uvs[at];
                mesh.textures[0].sample(u.clamp(0.1, 0.9), v.clamp(0.1, 0.9))
            };
            assert_eq!(corner([-1.0, 1.0]), [255, 0, 0, 255]);
            assert_eq!(corner([1.0, 1.0]), [0, 255, 0, 255]);
            assert_eq!(corner([-1.0, -1.0]), [0, 0, 255, 255]);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A broken or compressed file ends in a sentence for the viewer, never in a panic.
    #[test]
    fn a_broken_or_compressed_file_says_so() {
        let dir = folder("broken");
        let whole = glb(|json| json);
        let says = |name: &str, bytes: &[u8]| {
            std::fs::write(dir.join(name), bytes).unwrap();
            load(&dir.join(name), "")
                .err()
                .unwrap_or_else(|| panic!("{name} loads"))
        };
        assert!(says("cut.glb", &whole[..whole.len() / 2]).contains("damaged"));
        assert!(says("text.glb", b"not a mesh").contains("damaged"));
        assert_eq!(
            says(
                "material.glb",
                &glb(|j| j.replace(r#""material":0"#, r#""material":7"#))
            ),
            "the file is damaged"
        );
        assert_eq!(
            says(
                "count.glb",
                &glb(|j| j.replace(r#""count":4"#, r#""count":4000"#))
            ),
            "the file is damaged"
        );
        // A sparse list with nothing under it is as long as it says it is.
        let sparse = r#""count":4000000000,"sparse":{"count":1,"indices":{"bufferView":0,"componentType":5125},"values":{"bufferView":0}}"#;
        let why = says(
            "sparse.glb",
            &glb(|j| {
                j.replacen(r#""bufferView":0,"#, "", 1)
                    .replacen(r#""count":4"#, sparse, 1)
            }),
        );
        assert!(why.contains("vertices"), "{why}");
        for key in ["extensionsRequired", "extensionsUsed"] {
            let plain = r#""attributes":{"POSITION":0,"TEXCOORD_0":1}"#;
            let draco = glb(|j| {
                j.replace(plain, r#""attributes":{}"#).replacen(
                    '{',
                    &format!(r#"{{"{key}":["KHR_draco_mesh_compression"],"#),
                    1,
                )
            });
            let why = says("draco.glb", &draco);
            assert!(
                why.contains("compressed (KHR_draco_mesh_compression)"),
                "{key}: {why}"
            );
        }
        assert_eq!(says("empty.obj", b"v 0 0 0\n"), "the file has no triangles");
        assert!(says("face.obj", b"v 0 0 0\nf 1 2 3\n").contains("vertex that does not exist"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
