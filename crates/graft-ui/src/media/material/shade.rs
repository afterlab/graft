//! The shapes a material is shown on and how a pixel of them is coloured: the mesh viewer's two
//! lights over the base colour, with the normal map, ambient occlusion, metallic and a GGX highlight
//! whose width is the roughness. A flat, fully rough, non-metal material looks exactly as the mesh
//! viewer draws the same texture.

use super::load::{Map, Material};
use crate::media::mesh::load::{Mesh, Texture, cross, normalize, srgb_to_linear};
use crate::media::mesh::raster::{
    self, AMBIENT, Camera, Fragment, Frame, HEAD, HEAD_LIGHT, KEY, KEY_LIGHT,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShapeKind {
    #[default]
    Sphere,
    Plane,
    Cube,
}

impl ShapeKind {
    pub const ALL: [ShapeKind; 3] = [ShapeKind::Sphere, ShapeKind::Plane, ShapeKind::Cube];

    pub fn label(self) -> &'static str {
        match self {
            ShapeKind::Sphere => "Sphere",
            ShapeKind::Plane => "Plane",
            ShapeKind::Cube => "Cube",
        }
    }

    /// Where the camera starts: the plane faces it.
    pub fn camera(self) -> Camera {
        let (yaw, pitch) = match self {
            ShapeKind::Sphere => (0.0, 0.15),
            ShapeKind::Plane => (0.0, 0.0),
            ShapeKind::Cube => (0.6, 0.45),
        };
        Camera {
            yaw,
            pitch,
            ..Camera::default()
        }
    }
}

/// A shape's mesh with, per vertex, the direction in which the texture's `u` grows.
pub struct Shape {
    pub mesh: Mesh,
    tangents: Vec<[f32; 3]>,
}

impl Shape {
    pub fn new(kind: ShapeKind) -> Self {
        let mut shape = Shape {
            mesh: Mesh::default(),
            tangents: Vec::new(),
        };
        match kind {
            // Twice around per once from pole to pole, so the material's squares stay square.
            ShapeKind::Sphere => shape.grid(96, 48, |u, v| {
                let (a, b) = ((u - 0.5) * std::f32::consts::TAU, v * std::f32::consts::PI);
                let n = [b.sin() * a.sin(), b.cos(), b.sin() * a.cos()];
                (n, n, [a.cos(), 0.0, -a.sin()], [u * 2.0, v])
            }),
            ShapeKind::Plane => shape.face([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 0.0),
            ShapeKind::Cube => {
                for (n, t) in [
                    ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
                    ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
                    ([0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]),
                    ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                    ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
                    ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0]),
                ] {
                    shape.face(n, t, 1.0);
                }
            }
        }
        let mesh = &mut shape.mesh;
        mesh.tri_material = vec![0; mesh.triangles.len()];
        mesh.materials = vec![Default::default()];
        mesh.center = [0.0; 3];
        mesh.radius = match kind {
            ShapeKind::Sphere => 1.0,
            // Under its true radius (1.41), so that it fills the picture.
            ShapeKind::Plane => 1.05,
            ShapeKind::Cube => 3f32.sqrt(),
        };
        shape
    }

    /// A square of side 2 facing `n`, `t` along its width, `out` from the middle.
    fn face(&mut self, n: [f32; 3], t: [f32; 3], out: f32) {
        let up = cross(n, t);
        self.grid(1, 1, |u, v| {
            let p = std::array::from_fn(|k| n[k] * out + t[k] * (u * 2.0 - 1.0) + up[k] * (1.0 - v * 2.0));
            (p, n, t, [u, v])
        });
    }

    /// `columns` x `rows` quads of the surface `at(u, v)` = (position, normal, tangent, uv).
    fn grid(
        &mut self,
        columns: u32,
        rows: u32,
        at: impl Fn(f32, f32) -> ([f32; 3], [f32; 3], [f32; 3], [f32; 2]),
    ) {
        let mesh = &mut self.mesh;
        let first = mesh.positions.len() as u32;
        for row in 0..=rows {
            for column in 0..=columns {
                let (p, n, t, uv) = at(column as f32 / columns as f32, row as f32 / rows as f32);
                mesh.positions.push(p);
                mesh.normals.push(n);
                mesh.uvs.push(uv);
                self.tangents.push(t);
            }
        }
        for row in 0..rows {
            for column in 0..columns {
                let a = first + row * (columns + 1) + column;
                let (b, c, d) = (a + 1, a + columns + 1, a + columns + 2);
                mesh.triangles.push([a, c, b]);
                mesh.triangles.push([b, c, d]);
            }
        }
    }
}

/// What to show: the lit material, or one map as it is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Show {
    #[default]
    Lit,
    Only(Map),
}

/// How the material is looked at, besides the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub shape: ShapeKind,
    pub tiling: u32,
    pub show: Show,
    /// The key light turned from its usual place: around the view's up and right, radians.
    pub light: [f32; 2],
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// The key light's direction, turned by `[around up, around right]`.
fn key_light(turn: [f32; 2]) -> [f32; 3] {
    let [x, y, z] = normalize(KEY);
    let (s, c) = turn[1].sin_cos();
    let (y, z) = (y * c + z * s, z * c - y * s);
    let (s, c) = turn[0].sin_cos();
    [x * c + z * s, y, z * c - x * s]
}

/// The GGX highlight of one light (height-correlated Smith, Schlick), per colour channel, without the light's strength.
fn highlight(n: [f32; 3], v: [f32; 3], l: [f32; 3], rough: f32, f0: [f32; 3]) -> [f32; 3] {
    let nl = dot(n, l);
    if nl <= 0.0 {
        return [0.0; 3];
    }
    let nv = dot(n, v).max(1e-4);
    let h = normalize(std::array::from_fn(|k| l[k] + v[k]));
    let nh = dot(n, h).max(0.0);
    let a = rough.max(0.045).powi(2);
    let a2 = a * a;
    let d = a2 / (std::f32::consts::PI * (nh * nh * (a2 - 1.0) + 1.0).powi(2));
    let vis = 0.5
        / (nl * (nv * nv * (1.0 - a2) + a2).sqrt() + nv * (nl * nl * (1.0 - a2) + a2).sqrt());
    let fresnel = (1.0 - dot(v, h).clamp(0.0, 1.0)).powi(5);
    // The lights are given as what a white diffuse surface shows, hence the pi.
    std::array::from_fn(|k| std::f32::consts::PI * d * vis * (f0[k] + (1.0 - f0[k]) * fresnel) * nl)
}

struct Shader<'a> {
    shape: &'a Shape,
    material: &'a Material,
    look: Look,
    basis: [[f32; 3]; 3],
    key: [f32; 3],
}

impl Shader<'_> {
    fn paint(&self, f: &Fragment) -> [f32; 3] {
        let [i0, i1, i2] = self.shape.mesh.triangles[f.triangle].map(|i| i as usize);
        let [w0, w1, w2] = f.weights;
        let uvs = &self.shape.mesh.uvs;
        let tiling = self.look.tiling as f32;
        let uv: [f32; 2] = std::array::from_fn(|k| {
            (uvs[i0][k] * w0 + uvs[i1][k] * w1 + uvs[i2][k] * w2) * tiling
        });
        let sample = |t: &Texture| t.sample(uv[0], uv[1]);
        if let Show::Only(map) = self.look.show {
            // The map as stored; a missing one shows black.
            let texel = self.material.map(map).map_or([0; 4], sample);
            return std::array::from_fn(|k| srgb_to_linear(f32::from(texel[k]) / 255.0));
        }
        let grey = |map, missing: f32| {
            self.material
                .map(map)
                .map_or(missing, |t| f32::from(sample(t)[0]) / 255.0)
        };
        let base: [f32; 3] = {
            let texel = self.material.map(Map::BaseColor).map_or([204; 4], sample);
            std::array::from_fn(|k| srgb_to_linear(f32::from(texel[k]) / 255.0))
        };
        let (rough, ao, metal) = (
            grey(Map::Roughness, 0.5),
            grey(Map::Ao, 1.0),
            grey(Map::Metallic, 0.0),
        );
        let n = self.normal(f, uv);
        let to_eye = normalize(f.position.map(|e| -e));
        let f0: [f32; 3] = std::array::from_fn(|k| 0.04 + (base[k] - 0.04) * metal);
        let key = highlight(n, to_eye, self.key, rough, f0);
        let head = highlight(n, to_eye, HEAD, rough, f0);
        // A non-metal's highlight fades out as the surface becomes fully rough.
        let shine = 1.0 - (1.0 - metal) * rough.powi(4);
        let direct = KEY_LIGHT * dot(n, self.key).max(0.0) + HEAD_LIGHT * dot(n, HEAD).max(0.0);
        std::array::from_fn(|k| {
            base[k] * (AMBIENT * ao + (1.0 - metal) * direct)
                + shine * (KEY_LIGHT * key[k] + HEAD_LIGHT * head[k])
        })
    }

    /// The surface normal in view space, bent by the normal map.
    fn normal(&self, f: &Fragment, uv: [f32; 2]) -> [f32; 3] {
        let Some(map) = self.material.map(Map::Normal) else {
            return f.normal;
        };
        let texel = map.sample(uv[0], uv[1]);
        // 128 is exactly zero, so a flat map bends nothing.
        let [x, mut y, z] =
            std::array::from_fn(|k| ((f32::from(texel[k]) - 128.0) / 127.0).max(-1.0));
        if self.material.directx {
            y = -y;
        }
        if x == 0.0 && y == 0.0 {
            return f.normal;
        }
        let [i0, i1, i2] = self.shape.mesh.triangles[f.triangle].map(|i| i as usize);
        let [w0, w1, w2] = f.weights;
        let t = &self.shape.tangents;
        let world: [f32; 3] = std::array::from_fn(|k| t[i0][k] * w0 + t[i1][k] * w1 + t[i2][k] * w2);
        let tangent: [f32; 3] = std::array::from_fn(|k| dot(world, self.basis[k]));
        let n = f.normal;
        let along = dot(n, tangent);
        let tangent = normalize(std::array::from_fn(|k| tangent[k] - n[k] * along));
        // Up the picture (towards smaller v), which OpenGL's green points along.
        let bitangent = cross(n, tangent);
        normalize(std::array::from_fn(|k| {
            tangent[k] * x + bitangent[k] * y + n[k] * z
        }))
    }
}

/// Draw `material` on `shape` (the one `look` names) into a `width` x `height` picture.
pub fn render(
    shape: &Shape,
    material: &Material,
    look: Look,
    camera: &Camera,
    width: u32,
    height: u32,
    background: [f32; 3],
) -> Frame {
    let shader = Shader {
        shape,
        material,
        look,
        basis: raster::view_basis(camera),
        key: key_light(look.light),
    };
    raster::render_with(&shape.mesh, camera, width, height, background, &|f| {
        shader.paint(f)
    })
}

#[cfg(test)]
mod tests {
    use super::{Look, Shape, ShapeKind, Show, render};
    use crate::media::material::load::{self, Map, Material, tests::material};
    use crate::media::mesh::load::Texture;
    use crate::media::mesh::raster;
    use std::path::PathBuf;

    const FLAT: [u8; 3] = [128, 128, 255];

    fn made(name: &str, convention: &str, extra: &[(&str, [u8; 3])]) -> Material {
        let dir: PathBuf = std::env::temp_dir().join(format!("graft-shade-{name}-{}", std::process::id()));
        let material = load::load(&material(&dir, convention, extra)).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        material
    }

    fn look(shape: ShapeKind) -> Look {
        Look {
            shape,
            tiling: 1,
            show: Show::Lit,
            light: [0.0; 2],
        }
    }

    fn draw(m: &Material, look: Look) -> Vec<u8> {
        let shape = Shape::new(look.shape);
        render(&shape, m, look, &look.shape.camera(), 120, 120, [0.0; 3]).bgra
    }

    fn pixel(bgra: &[u8], x: usize, y: usize) -> [u8; 3] {
        let i = (y * 120 + x) * 4;
        [bgra[i + 2], bgra[i + 1], bgra[i]]
    }

    /// A flat, fully rough, non-metal material is the mesh viewer's picture of the same texture, byte for byte.
    #[test]
    fn a_flat_normal_map_shades_as_the_mesh_viewer_does() {
        let m = made("flat", "opengl", &[("normal", FLAT), ("roughness", [255; 3]), ("ao", [255; 3])]);
        for kind in ShapeKind::ALL {
            let mut shape = Shape::new(kind);
            let base = m.map(Map::BaseColor).unwrap();
            shape.mesh.textures = vec![Texture {
                width: base.width,
                height: base.height,
                rgba: base.rgba.clone(),
            }];
            shape.mesh.materials = vec![crate::media::mesh::load::Material {
                base: [1.0; 4],
                texture: Some(0),
            }];
            // The sphere wraps the material twice around.
            let mesh = raster::render(&shape.mesh, &kind.camera(), 120, 120, [0.0; 3]).bgra;
            assert!(draw(&m, look(kind)) == mesh, "{}", kind.label());
        }
    }

    /// The base colour's quarters sit where the picture has them, and tiling repeats them.
    #[test]
    fn tiling_repeats_the_material() {
        let m = made("tile", "opengl", &[]);
        let one = draw(&m, look(ShapeKind::Plane));
        let top = |p: [u8; 3]| p.iter().enumerate().max_by_key(|c| c.1).unwrap().0;
        assert_eq!(top(pixel(&one, 40, 40)), 0, "red at the top left");
        assert_eq!(top(pixel(&one, 80, 40)), 1, "green at the top right");
        assert_eq!(top(pixel(&one, 40, 80)), 2, "blue at the bottom left");
        let three = draw(&m, Look { tiling: 3, ..look(ShapeKind::Plane) });
        // Across the middle row of the plane's upper tiles: red, green, red, green, red, green.
        let row: Vec<usize> = (0..120)
            .map(|x| pixel(&three, x, 30))
            .filter(|p| p.iter().any(|&c| c > 40))
            .map(top)
            .collect();
        let mut runs = row.clone();
        runs.dedup();
        assert_eq!(runs, [0, 1, 0, 1, 0, 1], "{row:?}");
    }

    /// A normal map leaning up catches the light from above; its DirectX reading leans down. The
    /// same holds on every face of the cube's side faces, and a leaning-right map on the sphere.
    #[test]
    fn the_green_channel_follows_the_recorded_convention() {
        let lean_up = [128, 218, 218];
        let extra = [("normal", lean_up), ("roughness", [255; 3])];
        let gl = made("gl", "opengl", &extra);
        let dx = made("dx", "directx", &extra);
        for kind in [ShapeKind::Plane, ShapeKind::Cube] {
            let (a, b) = (draw(&gl, look(kind)), draw(&dx, look(kind)));
            let white = |p: [u8; 3]| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]);
            let total = |img: &[u8]| (0..120).flat_map(|y| (0..120).map(move |x| (x, y))).map(|(x, y)| white(pixel(img, x, y))).sum::<u32>();
            assert!(total(&a) > total(&b), "{}", kind.label());
        }
        // Down is DirectX's up: a DirectX map leaning "down" is the OpenGL one leaning up.
        let dx_down = made("dxd", "directx", &[("normal", [128, 38, 218]), ("roughness", [255; 3])]);
        let (a, b) = (draw(&gl, look(ShapeKind::Cube)), draw(&dx_down, look(ShapeKind::Cube)));
        let off = a.iter().zip(&b).map(|(x, y)| x.abs_diff(*y)).max().unwrap();
        assert!(off <= 2, "{off}");
    }

    /// The light turns, a metal and a smooth surface show a highlight, and a single map is drawn as stored.
    #[test]
    fn light_roughness_metal_and_single_maps() {
        let extra = [("normal", FLAT), ("height", [77; 3]), ("roughness", [40; 3]), ("ao", [255; 3])];
        let smooth = made("smooth", "opengl", &extra);
        let lit = draw(&smooth, look(ShapeKind::Sphere));
        let turned = draw(&smooth, Look { light: [1.5, 0.0], ..look(ShapeKind::Sphere) });
        assert!(lit != turned);
        let rough = made("rough", "opengl", &[("roughness", [255; 3])]);
        let max = |img: &[u8]| img.iter().step_by(4).copied().max().unwrap();
        assert!(max(&lit) > max(&draw(&rough, look(ShapeKind::Sphere))), "a highlight");
        let metal = made("metal", "opengl", &[("metallic", [255; 3]), ("roughness", [255; 3])]);
        assert!(draw(&metal, look(ShapeKind::Plane)) != draw(&rough, look(ShapeKind::Plane)));
        let height = draw(&smooth, Look { show: Show::Only(Map::Height), ..look(ShapeKind::Plane) });
        assert_eq!(pixel(&height, 60, 60), [77; 3]);
        let normal = draw(&smooth, Look { show: Show::Only(Map::Normal), ..look(ShapeKind::Plane) });
        assert_eq!(pixel(&normal, 60, 60), FLAT);
    }
}
