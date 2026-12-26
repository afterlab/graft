//! The colour of a visible pixel in each display mode: the model's own colours (with or without its
//! textures), neutral clay, surface normals, a colour per part or a checker through the texture
//! coordinates; lit by the studio lights or evenly, smooth or flat, back faces tinted when asked.

use std::sync::OnceLock;

use super::load::{Mesh, normalize, srgb_to_linear};
use super::look::{BackFaces, Lights, Look, Mode};
use super::raster::{AMBIENT, Camera, Fragment, HEAD, HEAD_LIGHT, KEY, KEY_LIGHT, view_basis};

/// The solid mode's clay (linear).
pub const CLAY: [f32; 3] = [0.47, 0.47, 0.44];
/// What a back face is mixed with when tinted (linear red), and how much.
const BACK_TINT: [f32; 3] = [0.8, 0.03, 0.03];
const BACK_MIX: f32 = 0.65;
/// Checker squares across the texture's width and height.
const CHECKS: f32 = 8.0;

fn decode_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)))
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The studio lights' brightness on a surface with view-space normal `n`.
pub fn studio(n: [f32; 3]) -> f32 {
    let key = normalize(KEY);
    AMBIENT + KEY_LIGHT * dot(n, key).max(0.0) + HEAD_LIGHT * dot(n, HEAD).max(0.0)
}

/// The material's base colour at a pixel: factor, then the texture (when `textured`), then vertex colours.
pub fn base_colour(mesh: &Mesh, fragment: &Fragment, textured: bool) -> [f32; 4] {
    let lut = decode_lut();
    let t = fragment.triangle;
    let [i0, i1, i2] = mesh.triangles[t].map(|i| i as usize);
    let [w0, w1, w2] = fragment.weights;
    let material = &mesh.materials[mesh.tri_material[t] as usize];
    let mut colour = material.base;
    if textured
        && let Some(texture) = material.texture.and_then(|i| mesh.textures.get(i))
        && !mesh.uvs.is_empty()
    {
        let (u0, u1, u2) = (mesh.uvs[i0], mesh.uvs[i1], mesh.uvs[i2]);
        let texel = texture.sample(
            u0[0] * w0 + u1[0] * w1 + u2[0] * w2,
            u0[1] * w0 + u1[1] * w1 + u2[1] * w2,
        );
        for k in 0..3 {
            colour[k] *= lut[texel[k] as usize];
        }
    }
    if !mesh.colors.is_empty() {
        let (c0, c1, c2) = (mesh.colors[i0], mesh.colors[i1], mesh.colors[i2]);
        for k in 0..3 {
            colour[k] *= c0[k] * w0 + c1[k] * w1 + c2[k] * w2;
        }
    }
    colour
}

/// The colour of part `index` (sRGB 0..1): hues a golden angle apart, so neighbours differ.
pub fn part_colour(index: usize) -> [f32; 3] {
    let h = (index as f32 * 0.618_034 + 0.08).fract() * 6.0;
    let (s, v) = (0.55, 0.92);
    let c = v * s;
    let x = c * (1.0 - (h % 2.0 - 1.0).abs());
    let (r, g, b) = match h as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = v - c;
    [r + m, g + m, b + m]
}

/// Paints the visible pixels of one picture.
pub struct Shader<'a> {
    mesh: &'a Mesh,
    look: Look,
    mode: Mode,
    /// The camera's right, up and back, to turn view-space normals back into the mesh's space.
    basis: [[f32; 3]; 3],
    parts: Vec<[f32; 3]>,
}

impl<'a> Shader<'a> {
    pub fn new(mesh: &'a Mesh, look: &Look, mode: Mode, camera: &Camera) -> Self {
        let parts = if mode == Mode::Parts {
            (0..mesh.parts.len()).map(|i| part_colour(i).map(srgb_to_linear)).collect()
        } else {
            Vec::new()
        };
        Self {
            mesh,
            look: *look,
            mode,
            basis: view_basis(camera),
            parts,
        }
    }

    /// The pixel's linear colour.
    pub fn paint(&self, f: &Fragment) -> [f32; 3] {
        // The normal the light falls on: the blended one turned to the camera, or the face's own.
        let n = if self.look.flat {
            if f.front { f.face } else { f.face.map(|e| -e) }
        } else {
            f.normal
        };
        let light = match self.look.lights {
            Lights::Studio => studio(n),
            Lights::Flat => 1.0,
        };
        let colour: [f32; 3] = match self.mode {
            Mode::Textured => {
                let c = base_colour(self.mesh, f, true);
                [c[0], c[1], c[2]]
            }
            Mode::Colours => {
                let c = base_colour(self.mesh, f, false);
                [c[0], c[1], c[2]]
            }
            Mode::Solid | Mode::SolidWire | Mode::Wireframe => CLAY,
            Mode::Parts => {
                let p = self.mesh.tri_part.get(f.triangle).copied().unwrap_or(0) as usize;
                self.parts.get(p).copied().unwrap_or(CLAY)
            }
            Mode::UvChecker => self.checker(f),
            // The normal as the file has it (not turned to the camera), in the model's space, as a
            // normal map stores it: x, y, z from -1..1 to 0..1 encoded.
            Mode::Normals => {
                let v = if self.look.flat { f.face } else { f.smooth };
                let [r, u, b] = self.basis;
                let world: [f32; 3] = std::array::from_fn(|k| r[k] * v[0] + u[k] * v[1] + b[k] * v[2]);
                return self.back(world.map(|e| srgb_to_linear((e * 0.5 + 0.5).clamp(0.0, 1.0))), f);
            }
        };
        self.back([colour[0] * light, colour[1] * light, colour[2] * light], f)
    }

    /// A face turned away from the camera, mixed with red when back faces are tinted.
    fn back(&self, c: [f32; 3], f: &Fragment) -> [f32; 3] {
        if self.look.back_faces == BackFaces::Tint && !f.front {
            std::array::from_fn(|k| c[k] * (1.0 - BACK_MIX) + BACK_TINT[k] * BACK_MIX)
        } else {
            c
        }
    }

    /// Light and dark squares through the texture coordinates, warmer to the right (u) and bluer
    /// down (v), so which way a texture runs shows.
    fn checker(&self, f: &Fragment) -> [f32; 3] {
        let mesh = self.mesh;
        let [i0, i1, i2] = mesh.triangles[f.triangle].map(|i| i as usize);
        let [w0, w1, w2] = f.weights;
        let (u0, u1, u2) = (mesh.uvs[i0], mesh.uvs[i1], mesh.uvs[i2]);
        let u = u0[0] * w0 + u1[0] * w1 + u2[0] * w2;
        let v = u0[1] * w0 + u1[1] * w1 + u2[1] * w2;
        let (fu, fv) = (u - u.floor(), v - v.floor());
        let (i, j) = ((fu * CHECKS) as i32, (fv * CHECKS) as i32);
        let l = if (i + j) % 2 == 0 { 0.8 } else { 0.12 };
        [l * (0.55 + 0.45 * fu), l * 0.8, l * (0.55 + 0.45 * fv)]
    }
}
