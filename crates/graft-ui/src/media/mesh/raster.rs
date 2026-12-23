//! The CPU rasteriser (gpui has no 3-D pipeline): an orbit camera, a visibility pass per band of
//! rows on scoped threads (depth test, the nearest triangle and its perspective-correct barycentrics
//! per pixel), then one shading pass per pixel: base colour (material factor, texture, vertex colour)
//! under a key light and a head light, two-sided. Output is BGRA, ready to become a texture.

use std::{sync::OnceLock, time::Instant};

use super::load::{Mesh, cross, normalize, srgb_to_linear, sub};

/// Vertical field of view, radians.
const FOV: f32 = 0.70;
/// Rows per band of work.
const BAND_ROWS: usize = 16;
/// Pitch stays inside this (radians) so the camera never flips over the pole.
const MAX_PITCH: f32 = 1.55;

/// Where the camera is, relative to the mesh's bounds: orbit angles, zoom (1 = the whole mesh fits)
/// and pan (in bounding radii, along the view's right and up).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    pub pan: [f32; 2],
}

impl Default for Camera {
    /// Three-quarter view from the front, a little above.
    fn default() -> Self {
        Self {
            yaw: 0.6,
            pitch: 0.35,
            zoom: 1.0,
            pan: [0.0, 0.0],
        }
    }
}

impl Camera {
    /// Turn by a pointer move of `dx`, `dy` px in a view `height` px tall (a full drag across turns
    /// about half a circle).
    pub fn orbit(&mut self, dx: f32, dy: f32, height: f32) {
        let k = std::f32::consts::PI / height.max(1.0);
        self.yaw -= dx * k;
        self.pitch = (self.pitch + dy * k).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Move the target with the pointer (`dx`, `dy` px in a view `height` px tall).
    pub fn pan_by(&mut self, dx: f32, dy: f32, height: f32) {
        // At zoom 1 the bounding sphere spans about the view height.
        let k = 2.0 / (height.max(1.0) * self.zoom);
        self.pan[0] -= dx * k;
        self.pan[1] += dy * k;
    }

    /// Zoom in (`steps` > 0) or out by wheel steps.
    pub fn zoom_by(&mut self, steps: f32) {
        self.zoom = (self.zoom * 1.15f32.powf(steps)).clamp(0.2, 50.0);
    }
}

/// One rendered picture: BGRA rows and how long it took.
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
    pub millis: f32,
}

fn decode_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)))
}

const ENCODE_STEPS: usize = 4096;

fn encode_lut() -> &'static [u8] {
    static LUT: OnceLock<Vec<u8>> = OnceLock::new();
    LUT.get_or_init(|| {
        (0..=ENCODE_STEPS)
            .map(|i| {
                let c = i as f32 / ENCODE_STEPS as f32;
                let s = if c <= 0.003_130_8 {
                    c * 12.92
                } else {
                    1.055 * c.powf(1.0 / 2.4) - 0.055
                };
                (s.clamp(0.0, 1.0) * 255.0).round() as u8
            })
            .collect()
    })
}

fn encode(c: f32) -> u8 {
    encode_lut()[(c.clamp(0.0, 1.0) * ENCODE_STEPS as f32) as usize]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A vertex after the camera: screen position, 1/depth (0 = behind the near plane) and the
/// normal in view space.
#[derive(Clone, Copy, Default)]
struct Projected {
    x: f32,
    y: f32,
    inv_depth: f32,
    view: [f32; 3],
    normal: [f32; 3],
}

/// The camera's frame: eye, right, up and back (from the target to the eye).
struct View {
    eye: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    back: [f32; 3],
    focal: f32,
    near: f32,
}

impl View {
    fn new(mesh: &Mesh, camera: &Camera, width: u32, height: u32) -> Self {
        let [right, up, back] = view_basis(camera);
        let r = mesh.radius;
        let target: [f32; 3] = std::array::from_fn(|k| {
            mesh.center[k] + (right[k] * camera.pan[0] + up[k] * camera.pan[1]) * r
        });
        // The bounding sphere just fits the shorter side at zoom 1.
        let distance = r / (FOV / 2.0).sin() * 1.05 / camera.zoom;
        let eye: [f32; 3] = std::array::from_fn(|k| target[k] + back[k] * distance);
        let focal = width.min(height) as f32 / 2.0 / (FOV / 2.0).tan();
        Self {
            eye,
            right,
            up,
            back,
            focal,
            near: r * 1e-3,
        }
    }

    fn project(&self, p: [f32; 3], n: [f32; 3], width: u32, height: u32) -> Projected {
        let q = sub(p, self.eye);
        let view = [dot(q, self.right), dot(q, self.up), dot(q, self.back)];
        let depth = -view[2];
        let normal = [dot(n, self.right), dot(n, self.up), dot(n, self.back)];
        if depth < self.near {
            return Projected {
                view,
                normal,
                ..Default::default()
            };
        }
        let inv_depth = 1.0 / depth;
        Projected {
            x: width as f32 / 2.0 + self.focal * view[0] * inv_depth,
            y: height as f32 / 2.0 - self.focal * view[1] * inv_depth,
            inv_depth,
            view,
            normal,
        }
    }
}

/// The camera's right, up and back (towards the eye) in the mesh's space: a direction's view-space
/// coordinates are its dot products with them.
pub fn view_basis(camera: &Camera) -> [[f32; 3]; 3] {
    let (sy, cy, sp, cp) = (
        camera.yaw.sin(),
        camera.yaw.cos(),
        camera.pitch.sin(),
        camera.pitch.cos(),
    );
    let back = [cp * sy, sp, cp * cy];
    let right = normalize(cross([0.0, 1.0, 0.0], back));
    [right, cross(back, right), back]
}

/// One visible pixel, for a shader: its triangle, the corners' weights, and the surface's normal and
/// position in view space (the normal turned to the side the camera sees).
pub struct Fragment {
    pub triangle: usize,
    pub weights: [f32; 3],
    pub normal: [f32; 3],
    pub position: [f32; 3],
}

/// What the visibility pass leaves per pixel.
#[derive(Clone, Copy)]
struct Hit {
    inv_depth: f32,
    triangle: u32,
    /// Perspective-correct weights of the second and third corner.
    b1: f32,
    b2: f32,
}

const NO_HIT: Hit = Hit {
    inv_depth: 0.0,
    triangle: u32::MAX,
    b1: 0.0,
    b2: 0.0,
};

/// Draw `mesh` from `camera` into a `width` x `height` picture over `background` (sRGB 0..1).
pub fn render(
    mesh: &Mesh,
    camera: &Camera,
    width: u32,
    height: u32,
    background: [f32; 3],
) -> Frame {
    render_with(mesh, camera, width, height, background, &|fragment| {
        surface(mesh, fragment)
    })
}

/// As [`render`], with `paint` giving each visible pixel its linear RGB.
pub fn render_with<P: Fn(&Fragment) -> [f32; 3] + Sync>(
    mesh: &Mesh,
    camera: &Camera,
    width: u32,
    height: u32,
    background: [f32; 3],
    paint: &P,
) -> Frame {
    let started = Instant::now();
    let (width, height) = (width.max(1), height.max(1));
    let view = View::new(mesh, camera, width, height);
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 16);

    // Vertices through the camera, in parallel chunks.
    let mut projected = vec![Projected::default(); mesh.positions.len()];
    let chunk = projected.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (c, out) in projected.chunks_mut(chunk).enumerate() {
            let view = &view;
            s.spawn(move || {
                for (i, slot) in out.iter_mut().enumerate() {
                    let v = c * chunk + i;
                    *slot = view.project(mesh.positions[v], mesh.normals[v], width, height);
                }
            });
        }
    });

    // Triangles binned by the bands of rows they touch, one set of bins per chunk of triangles.
    let bands = (height as usize).div_ceil(BAND_ROWS);
    let chunk = mesh.triangles.len().div_ceil(threads).max(1);
    let mut bins: Vec<Vec<Vec<u32>>> =
        vec![vec![Vec::new(); bands]; mesh.triangles.len().div_ceil(chunk)];
    std::thread::scope(|s| {
        for (c, (triangles, bins)) in mesh.triangles.chunks(chunk).zip(&mut bins).enumerate() {
            let projected = &projected;
            s.spawn(move || {
                for (i, tri) in triangles.iter().enumerate() {
                    let [p0, p1, p2] = tri.map(|i| projected[i as usize]);
                    if p0.inv_depth == 0.0 || p1.inv_depth == 0.0 || p2.inv_depth == 0.0 {
                        continue;
                    }
                    let (lo_y, hi_y) = (p0.y.min(p1.y).min(p2.y), p0.y.max(p1.y).max(p2.y));
                    let (lo_x, hi_x) = (p0.x.min(p1.x).min(p2.x), p0.x.max(p1.x).max(p2.x));
                    if hi_y < 0.0 || lo_y >= height as f32 || hi_x < 0.0 || lo_x >= width as f32 {
                        continue;
                    }
                    let first = (lo_y.max(0.0) as usize) / BAND_ROWS;
                    let last = ((hi_y.min(height as f32 - 1.0)) as usize) / BAND_ROWS;
                    for bin in &mut bins[first..=last.min(bands - 1)] {
                        bin.push((c * chunk + i) as u32);
                    }
                }
            });
        }
    });

    let bg = [
        encode(srgb_to_linear(background[2])),
        encode(srgb_to_linear(background[1])),
        encode(srgb_to_linear(background[0])),
    ];
    let mut bgra = vec![0u8; width as usize * height as usize * 4];
    let row_bytes = width as usize * 4;
    let mut work: Vec<Vec<(usize, &mut [u8])>> = (0..threads).map(|_| Vec::new()).collect();
    for (band, rows) in bgra.chunks_mut(row_bytes * BAND_ROWS).enumerate() {
        work[band % threads].push((band, rows));
    }
    std::thread::scope(|s| {
        for jobs in work {
            let (projected, bins) = (&projected, &bins);
            s.spawn(move || {
                let mut hits = Vec::new();
                for (band, rows) in jobs {
                    draw_band(
                        mesh,
                        projected,
                        bins.iter().flat_map(|b| &b[band]),
                        band * BAND_ROWS,
                        width as usize,
                        rows,
                        &mut hits,
                        bg,
                        paint,
                    );
                }
            });
        }
    });
    Frame {
        width,
        height,
        bgra,
        millis: started.elapsed().as_secs_f32() * 1000.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_band<'a, P: Fn(&Fragment) -> [f32; 3]>(
    mesh: &Mesh,
    projected: &[Projected],
    triangles: impl Iterator<Item = &'a u32>,
    top: usize,
    width: usize,
    out: &mut [u8],
    hits: &mut Vec<Hit>,
    bg: [u8; 3],
    paint: &P,
) {
    let rows = out.len() / (width * 4);
    hits.clear();
    hits.resize(rows * width, NO_HIT);
    let (top_f, bottom_f) = (top as f32, (top + rows) as f32);
    for &t in triangles {
        let [a, b, c] = mesh.triangles[t as usize].map(|i| projected[i as usize]);
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if area.abs() < 1e-12 {
            continue;
        }
        let x0 = a.x.min(b.x).min(c.x).floor().max(0.0) as usize;
        let x1 = (a.x.max(b.x).max(c.x).ceil() as usize).min(width);
        let y0 = a.y.min(b.y).min(c.y).floor().max(top_f) as usize;
        let y1 = (a.y.max(b.y).max(c.y).ceil().min(bottom_f)) as usize;
        let inv_area = 1.0 / area;
        for y in y0..y1 {
            let py = y as f32 + 0.5;
            let row = (y - top) * width;
            for x in x0..x1 {
                let px = x as f32 + 0.5;
                let w0 = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) * inv_area;
                let w1 = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) * inv_area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let inv_depth = w0 * a.inv_depth + w1 * b.inv_depth + w2 * c.inv_depth;
                let hit = &mut hits[row + x];
                if inv_depth > hit.inv_depth {
                    let k = 1.0 / inv_depth;
                    *hit = Hit {
                        inv_depth,
                        triangle: t,
                        b1: w1 * b.inv_depth * k,
                        b2: w2 * c.inv_depth * k,
                    };
                }
            }
        }
    }
    shade(mesh, projected, hits, out, bg, paint);
}

/// Light directions in view space (towards the light): a key light above left, and the head light.
pub const KEY: [f32; 3] = [-0.45, 0.6, 0.66];
pub const HEAD: [f32; 3] = [0.0, 0.0, 1.0];
/// How bright the ambient light and the two lights are, against a base colour.
pub const AMBIENT: f32 = 0.2;
pub const KEY_LIGHT: f32 = 0.62;
pub const HEAD_LIGHT: f32 = 0.3;

fn shade<P: Fn(&Fragment) -> [f32; 3]>(
    mesh: &Mesh,
    projected: &[Projected],
    hits: &[Hit],
    out: &mut [u8],
    bg: [u8; 3],
    paint: &P,
) {
    for (hit, px) in hits.iter().zip(out.as_chunks_mut::<4>().0) {
        if hit.triangle == u32::MAX {
            *px = [bg[0], bg[1], bg[2], 255];
            continue;
        }
        let t = hit.triangle as usize;
        let [i0, i1, i2] = mesh.triangles[t].map(|i| i as usize);
        let (w1, w2) = (hit.b1, hit.b2);
        let w0 = 1.0 - w1 - w2;
        let (a, b, c) = (&projected[i0], &projected[i1], &projected[i2]);
        let mut n = normalize(std::array::from_fn(|k| {
            a.normal[k] * w0 + b.normal[k] * w1 + c.normal[k] * w2
        }));
        // Two-sided: the side of the triangle the camera sees decides which way the normal points.
        let face = cross(sub(b.view, a.view), sub(c.view, a.view));
        let facing = dot(face, a.view) < 0.0;
        if facing != (dot(n, face) >= 0.0) {
            n = n.map(|e| -e);
        }
        let colour = paint(&Fragment {
            triangle: t,
            weights: [w0, w1, w2],
            normal: n,
            position: std::array::from_fn(|k| a.view[k] * w0 + b.view[k] * w1 + c.view[k] * w2),
        });
        *px = [encode(colour[2]), encode(colour[1]), encode(colour[0]), 255];
    }
}

/// The mesh viewer's colour of a pixel: the material's base colour (factor, texture, vertex colour)
/// under the two lights.
fn surface(mesh: &Mesh, fragment: &Fragment) -> [f32; 3] {
    let lut = decode_lut();
    let key = normalize(KEY);
    let t = fragment.triangle;
    let [i0, i1, i2] = mesh.triangles[t].map(|i| i as usize);
    let [w0, w1, w2] = fragment.weights;
    let n = fragment.normal;
    let material = &mesh.materials[mesh.tri_material[t] as usize];
    let mut colour = material.base;
    if let Some(texture) = material.texture.and_then(|i| mesh.textures.get(i))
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
    let light = AMBIENT + KEY_LIGHT * dot(n, key).max(0.0) + HEAD_LIGHT * dot(n, HEAD).max(0.0);
    [colour[0] * light, colour[1] * light, colour[2] * light]
}

#[cfg(test)]
mod tests {
    use super::{Camera, render};
    use crate::media::mesh::load::tests::squares;

    /// Which of the texture's colours a pixel shows (the brightest channels win), or none for the background.
    fn colour(bgra: &[u8], width: usize, x: usize, y: usize) -> Option<&'static str> {
        let [b, g, r] = [0, 1, 2].map(|k| bgra[(y * width + x) * 4 + k] > 100);
        match (r, g, b) {
            (true, false, false) => Some("red"),
            (false, true, false) => Some("green"),
            (false, false, true) => Some("blue"),
            (true, true, true) => Some("white"),
            _ => None,
        }
    }

    /// Both formats draw the same picture, and orbit, pan and zoom move it the way the pointer goes.
    #[test]
    fn the_square_turns_moves_and_grows() {
        let dir = std::env::temp_dir().join(format!("graft-mesh-raster-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let front = Camera { yaw: 0.0, pitch: 0.0, ..Camera::default() };
        for mesh in squares(&dir) {
            let draw = |camera: &Camera| render(&mesh, camera, 100, 100, [0.0; 3]).bgra;
            let seen = |camera: &Camera, at: [(usize, usize); 4]| at.map(|(x, y)| colour(&draw(camera), 100, x, y));
            let corners = [(35, 35), (65, 35), (35, 65), (65, 65)];
            assert_eq!(seen(&front, corners), [Some("red"), Some("green"), Some("blue"), Some("white")]);
            assert_eq!(colour(&draw(&front), 100, 5, 50), None, "background beside the mesh");
            // Half a turn: the back, mirrored.
            let mut back = front;
            back.orbit(100.0, 0.0, 100.0);
            assert_eq!(seen(&back, corners), [Some("green"), Some("red"), Some("white"), Some("blue")]);
            // To the right and down: what was in the middle is now there.
            let mut moved = front;
            moved.pan_by(20.0, 20.0, 100.0);
            let shifted = draw(&moved);
            assert_eq!(colour(&shifted, 100, 55, 55), Some("red"));
            assert_eq!(colour(&shifted, 100, 5, 5), None);
            let mut near = front;
            near.zoom_by(8.0);
            assert_eq!(seen(&near, [(5, 5), (95, 5), (5, 95), (95, 95)]), [Some("red"), Some("green"), Some("blue"), Some("white")]);
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
