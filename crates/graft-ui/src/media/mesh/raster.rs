//! The CPU rasteriser (gpui has no 3-D pipeline): an orbit camera, a visibility pass per band of
//! rows on scoped threads (depth test, the nearest triangle and its perspective-correct barycentrics
//! per pixel), then one shading pass per pixel: base colour (material factor, texture, vertex colour)
//! under a key light and a head light, two-sided. Output is BGRA, ready to become a texture.
//! [`draw`] adds the dock's display modes and toggles ([`Look`]): another paint per mode, culled or
//! tinted back faces, a backdrop, and a line pass over the picture (the wireframe, the ground grid,
//! the axes and the bounding box), depth-tested against what the visibility pass found.

use std::{sync::OnceLock, time::Instant};

use super::load::{Mesh, cross, normalize, srgb_to_linear, sub};
use super::look::{BackFaces, Background, Look, Mode};
use super::shade::Shader;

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

/// One rendered picture: BGRA rows and how long it took; for the parts mode also the triangle seen at
/// each pixel (`u32::MAX`: none), and a sentence when the wireframe shows only some edges.
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
    pub millis: f32,
    pub ids: Vec<u32>,
    pub note: Option<String>,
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
    /// From the eye to the target.
    distance: f32,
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
            distance,
        }
    }

    /// A point in the mesh's space in view space.
    fn to_view(&self, p: [f32; 3]) -> [f32; 3] {
        let q = sub(p, self.eye);
        [dot(q, self.right), dot(q, self.up), dot(q, self.back)]
    }

    /// The part of a segment (view space) in front of the near plane, on the picture: x, y and 1/depth.
    fn clip(&self, a: [f32; 3], b: [f32; 3], width: u32, height: u32) -> Option<([f32; 3], [f32; 3])> {
        let (da, db) = (-a[2], -b[2]);
        if da < self.near && db < self.near {
            return None;
        }
        let towards = |p: [f32; 3], q: [f32; 3], dp: f32, dq: f32| {
            let t = (self.near - dp) / (dq - dp);
            std::array::from_fn(|k| p[k] + (q[k] - p[k]) * t)
        };
        let (a, b) = if da < self.near {
            (towards(a, b, da, db), b)
        } else if db < self.near {
            (a, towards(b, a, db, da))
        } else {
            (a, b)
        };
        let screen = |p: [f32; 3]| {
            let inv = 1.0 / (-p[2]).max(self.near);
            [width as f32 / 2.0 + self.focal * p[0] * inv, height as f32 / 2.0 - self.focal * p[1] * inv, inv]
        };
        Some((screen(a), screen(b)))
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
/// position in view space (the normal turned to the side the camera sees). `front`: the triangle is
/// wound towards the camera; `face` is its normal by its winding and `smooth` the corners' normals
/// blended, as the file has them (neither turned).
pub struct Fragment {
    pub triangle: usize,
    pub weights: [f32; 3],
    pub normal: [f32; 3],
    pub position: [f32; 3],
    pub front: bool,
    pub face: [f32; 3],
    pub smooth: [f32; 3],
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
    let pass = Pass {
        cull: false,
        surface: true,
        backdrop: Backdrop::Plain(encoded(background)),
    };
    raster(mesh, camera, width, height, &pass, paint).frame
}

/// Edges the wireframe draws at most, in a full picture and while the pointer drags; past that it
/// draws an even share of them and says so.
pub const WIRE_EDGES: usize = 2_000_000;
pub const WIRE_EDGES_DRAGGING: usize = 400_000;

/// Draw `mesh` as the dock shows it: `look`'s mode and toggles, over `dark` (sRGB 0..1) when the
/// background is dark. `dragging` draws lighter (fewer wireframe edges).
pub fn draw(
    mesh: &Mesh,
    camera: &Camera,
    width: u32,
    height: u32,
    look: &Look,
    dark: [f32; 3],
    dragging: bool,
) -> Frame {
    let started = Instant::now();
    let mode = look.mode_for(mesh);
    let backdrop = match look.background {
        Background::Dark => Backdrop::Plain(encoded(dark)),
        Background::Light => Backdrop::Plain(LIGHT_BACKGROUND),
        Background::Checker => Backdrop::Checker(CHECKER),
    };
    let pass = Pass {
        cull: look.back_faces == BackFaces::Cull,
        surface: mode != Mode::Wireframe,
        backdrop,
    };
    let shader = Shader::new(mesh, look, mode, camera);
    let mut out = raster(mesh, camera, width, height, &pass, &|f| shader.paint(f));
    let mut segments = Vec::new();
    let mut note = None;
    if mode.wire() {
        let budget = if dragging { WIRE_EDGES_DRAGGING } else { WIRE_EDGES };
        note = wire_segments(mesh, &out, look, mode, budget, &mut segments);
    }
    overlay_segments(mesh, &out, look, &mut segments);
    draw_lines(&mut out, &segments);
    if mode == Mode::Parts {
        out.frame.ids = out.hits.iter().map(|h| h.triangle).collect();
    }
    out.frame.note = note;
    out.frame.millis = started.elapsed().as_secs_f32() * 1000.0;
    out.frame
}

/// What lies behind the model: one colour, or a checkerboard of two (BGR, encoded).
#[derive(Clone, Copy)]
enum Backdrop {
    Plain([u8; 3]),
    Checker([[u8; 3]; 2]),
}

/// The light background and the checkerboard's two greys (BGR, encoded).
const LIGHT_BACKGROUND: [u8; 3] = [222, 222, 222];
const CHECKER: [[u8; 3]; 2] = [[92, 92, 92], [64, 64, 64]];
/// Checker squares, in pixels.
const CHECKER_SIDE: usize = 16;

impl Backdrop {
    fn at(&self, x: usize, y: usize) -> [u8; 3] {
        match *self {
            Backdrop::Plain(c) => c,
            Backdrop::Checker(c) => c[(x / CHECKER_SIDE + y / CHECKER_SIDE) % 2],
        }
    }
}

/// sRGB 0..1 to encoded BGR as the picture stores it.
fn encoded(c: [f32; 3]) -> [u8; 3] {
    [
        encode(srgb_to_linear(c[2])),
        encode(srgb_to_linear(c[1])),
        encode(srgb_to_linear(c[0])),
    ]
}

/// How the visibility and shading passes run: cull back faces, draw the surface at all, and what
/// shows where nothing is.
struct Pass {
    cull: bool,
    surface: bool,
    backdrop: Backdrop,
}

/// A rendered picture with what the line pass needs: the camera, the vertices through it and what
/// was seen at each pixel.
struct Raster {
    frame: Frame,
    view: View,
    projected: Vec<Projected>,
    hits: Vec<Hit>,
}

fn raster<P: Fn(&Fragment) -> [f32; 3] + Sync>(
    mesh: &Mesh,
    camera: &Camera,
    width: u32,
    height: u32,
    pass: &Pass,
    paint: &P,
) -> Raster {
    let started = Instant::now();
    let (width, height) = (width.max(1), height.max(1));
    let view = View::new(mesh, camera, width, height);
    let threads = threads();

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
    let triangles = if pass.surface { &mesh.triangles[..] } else { &[] };
    let chunk = triangles.len().div_ceil(threads).max(1);
    let mut bins: Vec<Vec<Vec<u32>>> =
        vec![vec![Vec::new(); bands]; triangles.len().div_ceil(chunk)];
    std::thread::scope(|s| {
        for (c, (triangles, bins)) in triangles.chunks(chunk).zip(&mut bins).enumerate() {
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

    let mut bgra = vec![0u8; width as usize * height as usize * 4];
    let mut hits = vec![NO_HIT; width as usize * height as usize];
    let row_bytes = width as usize * 4;
    type Job<'a> = (usize, &'a mut [u8], &'a mut [Hit]);
    let mut work: Vec<Vec<Job>> = (0..threads).map(|_| Vec::new()).collect();
    for (band, (rows, band_hits)) in bgra
        .chunks_mut(row_bytes * BAND_ROWS)
        .zip(hits.chunks_mut(width as usize * BAND_ROWS))
        .enumerate()
    {
        work[band % threads].push((band, rows, band_hits));
    }
    std::thread::scope(|s| {
        for jobs in work {
            let (projected, bins) = (&projected, &bins);
            s.spawn(move || {
                for (band, rows, band_hits) in jobs {
                    let top = band * BAND_ROWS;
                    draw_band(
                        mesh,
                        projected,
                        bins.iter().flat_map(|b| &b[band]),
                        top,
                        width as usize,
                        band_hits,
                        pass.cull,
                    );
                    shade(mesh, projected, band_hits, rows, top, width as usize, &pass.backdrop, paint);
                }
            });
        }
    });
    Raster {
        frame: Frame {
            width,
            height,
            bgra,
            millis: started.elapsed().as_secs_f32() * 1000.0,
            ids: Vec::new(),
            note: None,
        },
        view,
        projected,
        hits,
    }
}

fn threads() -> usize {
    std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 16)
}

/// The visibility pass of one band: the nearest triangle at each pixel (`cull`: only those facing the camera).
fn draw_band<'a>(
    mesh: &Mesh,
    projected: &[Projected],
    triangles: impl Iterator<Item = &'a u32>,
    top: usize,
    width: usize,
    hits: &mut [Hit],
    cull: bool,
) {
    let rows = hits.len() / width;
    let (top_f, bottom_f) = (top as f32, (top + rows) as f32);
    for &t in triangles {
        let [a, b, c] = mesh.triangles[t as usize].map(|i| projected[i as usize]);
        let area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        // Rows run down the picture, so a triangle wound counter-clockwise towards the camera has a negative area.
        if area.abs() < 1e-12 || (cull && area > 0.0) {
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
}

/// Light directions in view space (towards the light): a key light above left, and the head light.
pub const KEY: [f32; 3] = [-0.45, 0.6, 0.66];
pub const HEAD: [f32; 3] = [0.0, 0.0, 1.0];
/// How bright the ambient light and the two lights are, against a base colour.
pub const AMBIENT: f32 = 0.2;
pub const KEY_LIGHT: f32 = 0.62;
pub const HEAD_LIGHT: f32 = 0.3;

#[allow(clippy::too_many_arguments)]
fn shade<P: Fn(&Fragment) -> [f32; 3]>(
    mesh: &Mesh,
    projected: &[Projected],
    hits: &[Hit],
    out: &mut [u8],
    top: usize,
    width: usize,
    backdrop: &Backdrop,
    paint: &P,
) {
    for (i, (hit, px)) in hits.iter().zip(out.as_chunks_mut::<4>().0).enumerate() {
        if hit.triangle == u32::MAX {
            let bg = backdrop.at(i % width, top + i / width);
            *px = [bg[0], bg[1], bg[2], 255];
            continue;
        }
        let t = hit.triangle as usize;
        let [i0, i1, i2] = mesh.triangles[t].map(|i| i as usize);
        let (w1, w2) = (hit.b1, hit.b2);
        let w0 = 1.0 - w1 - w2;
        let (a, b, c) = (&projected[i0], &projected[i1], &projected[i2]);
        let smooth = normalize(std::array::from_fn(|k| {
            a.normal[k] * w0 + b.normal[k] * w1 + c.normal[k] * w2
        }));
        let mut n = smooth;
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
            front: facing,
            face: normalize(face),
            smooth,
        });
        *px = [encode(colour[2]), encode(colour[1]), encode(colour[0]), 255];
    }
}

/// The mesh viewer's colour of a pixel: the material's base colour (factor, texture, vertex colour)
/// under the two lights.
fn surface(mesh: &Mesh, fragment: &Fragment) -> [f32; 3] {
    let colour = super::shade::base_colour(mesh, fragment, true);
    let light = super::shade::studio(fragment.normal);
    [colour[0] * light, colour[1] * light, colour[2] * light]
}

/// One line on the picture: its ends (x, y, 1/depth), colour (BGR, encoded), opacity and the depth test.
#[derive(Clone, Copy)]
struct Segment {
    a: [f32; 3],
    b: [f32; 3],
    colour: [u8; 3],
    alpha: f32,
    test: Test,
}

#[derive(Clone, Copy, PartialEq)]
enum Test {
    /// Drawn over everything.
    None,
    /// Hidden behind the surface.
    Depth,
    /// Hidden behind the surface, except on the triangles the edge borders (so it never fights them).
    Edge([u32; 2]),
}

/// Edges shorter than this (pixels) are drawn fainter, down to a fifth.
const SHORT_EDGE: f32 = 6.0;

/// How far (as a share of 1/depth) a line may lie behind the surface and still show.
const DEPTH_SLACK: f32 = 2e-3;

/// The wireframe's lines: every polygon edge, or an even share of them past `budget` (then the sentence
/// that says so).
fn wire_segments(
    mesh: &Mesh,
    out: &Raster,
    look: &Look,
    mode: Mode,
    budget: usize,
    segments: &mut Vec<Segment>,
) -> Option<String> {
    let edges = mesh.edges();
    let step = edges.len().div_ceil(budget.max(1)).max(1);
    let light = matches!(look.background, Background::Light);
    let (colour, alpha) = match mode {
        Mode::Wireframe if light => ([52, 44, 40], 0.9),
        Mode::Wireframe => ([235, 222, 210], 0.9),
        _ => ([30, 26, 24], 0.8),
    };
    let cull = look.back_faces == BackFaces::Cull;
    let projected = &out.projected;
    let front = |t: u32| {
        if t == u32::MAX {
            return false;
        }
        let [a, b, c] = mesh.triangles[t as usize].map(|i| projected[i as usize]);
        (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) < 0.0
    };
    // The model's depth range, so that far edges of the see-through wireframe are fainter.
    let distance = out.view.distance;
    let (near, far) = (
        1.0 / (distance - mesh.radius).max(out.view.near),
        1.0 / (distance + mesh.radius),
    );
    for edge in edges.iter().step_by(step) {
        if cull && !front(edge.tris[0]) && !front(edge.tris[1]) {
            continue;
        }
        let (pa, pb) = (&projected[edge.a as usize], &projected[edge.b as usize]);
        let Some((a, b)) = out.view.clip(pa.view, pb.view, out.frame.width, out.frame.height) else {
            continue;
        };
        // Edges only a few pixels long (a dense model, or one far away) are fainter, so the surface still reads.
        let long = (b[0] - a[0]).hypot(b[1] - a[1]);
        let alpha = alpha * (long / SHORT_EDGE).clamp(0.2, 1.0);
        let (alpha, test) = if mode == Mode::Wireframe {
            let mid = (a[2] + b[2]) / 2.0;
            let k = ((mid - far) / (near - far).max(1e-12)).clamp(0.0, 1.0);
            (alpha * (0.3 + 0.7 * k), Test::None)
        } else {
            (alpha, Test::Edge(edge.tris))
        };
        segments.push(Segment { a, b, colour, alpha, test });
    }
    (step > 1).then(|| {
        format!(
            "Wireframe: a dense model, 1 in {step} of its {} edges shown",
            super::load::group(edges.len())
        )
    })
}

/// The ground grid, the axes and the bounding box, as `look` asks.
fn overlay_segments(mesh: &Mesh, out: &Raster, look: &Look, segments: &mut Vec<Segment>) {
    let (w, h) = (out.frame.width, out.frame.height);
    let view = &out.view;
    let line = |segments: &mut Vec<Segment>, p: [f32; 3], q: [f32; 3], colour: [u8; 3], alpha: f32, test: Test| {
        if let Some((a, b)) = view.clip(view.to_view(p), view.to_view(q), w, h) {
            segments.push(Segment { a, b, colour, alpha, test });
        }
    };
    let [lo, hi] = mesh.bounds;
    let r = mesh.radius;
    let light = matches!(look.background, Background::Light);
    if look.grid {
        // Lines at round multiples, about sixteen across, on the plane under the model.
        let step = round_step(r * 4.0 / 16.0);
        let ground = lo[1];
        let span = |k: usize| {
            let (a, b) = (((mesh.center[k] - 2.0 * r) / step).floor(), ((mesh.center[k] + 2.0 * r) / step).ceil());
            (a as i64, b as i64)
        };
        let ((x0, x1), (z0, z1)) = (span(0), span(2));
        let colour = if light { [110, 110, 110] } else { [150, 150, 150] };
        for i in x0..=x1 {
            let x = i as f32 * step;
            if look.axes && i == 0 {
                continue;
            }
            let alpha = if i % 5 == 0 { 0.45 } else { 0.22 };
            line(segments, [x, ground, z0 as f32 * step], [x, ground, z1 as f32 * step], colour, alpha, Test::Depth);
        }
        for i in z0..=z1 {
            let z = i as f32 * step;
            if look.axes && i == 0 {
                continue;
            }
            let alpha = if i % 5 == 0 { 0.45 } else { 0.22 };
            line(segments, [x0 as f32 * step, ground, z], [x1 as f32 * step, ground, z], colour, alpha, Test::Depth);
        }
    }
    if look.axes {
        // The world's axes through the origin: X red, Y green, Z blue (BGR).
        let reach = (0..3).map(|k| mesh.center[k].abs()).fold(0.0, f32::max) + 2.0 * r;
        let axes = [([1.0, 0.0, 0.0], [60, 60, 230]), ([0.0, 1.0, 0.0], [70, 200, 70]), ([0.0, 0.0, 1.0], [235, 120, 50])];
        for (dir, colour) in axes {
            let end = |s: f32| dir.map(|d: f32| d * s);
            line(segments, end(-reach), end(reach), colour, 0.9, Test::Depth);
        }
        // And a small triad in the lower left corner that turns with the camera.
        let side = (w.min(h) as f32 * 0.07).clamp(14.0, 48.0);
        let origin = [side * 1.4, h as f32 - side * 1.4, 1.0];
        for (dir, colour) in axes {
            let tip = [origin[0] + side * dot(dir, view.right), origin[1] - side * dot(dir, view.up), 1.0];
            segments.push(Segment { a: origin, b: tip, colour, alpha: 1.0, test: Test::None });
        }
    }
    if look.bounds {
        let corner = |i: usize| [if i & 1 == 0 { lo[0] } else { hi[0] }, if i & 2 == 0 { lo[1] } else { hi[1] }, if i & 4 == 0 { lo[2] } else { hi[2] }];
        for i in 0..8 {
            for bit in [1, 2, 4] {
                if i & bit == 0 {
                    line(segments, corner(i), corner(i | bit), [60, 190, 250], 0.9, Test::None);
                }
            }
        }
    }
}

/// A round length near `x`: 1, 2 or 5 times a power of ten.
fn round_step(x: f32) -> f32 {
    let x = x.max(1e-9);
    let p = 10f32.powf(x.log10().floor());
    [1.0, 2.0, 5.0, 10.0].into_iter().map(|m| m * p).find(|&s| s >= x).unwrap_or(10.0 * p)
}

/// Draw `segments` into the picture, one band of rows per job (each pixel written by one thread).
fn draw_lines(out: &mut Raster, segments: &[Segment]) {
    if segments.is_empty() {
        return;
    }
    let (width, height) = (out.frame.width as usize, out.frame.height as usize);
    let bands = height.div_ceil(BAND_ROWS);
    let threads = threads();
    let chunk = segments.len().div_ceil(threads).max(1);
    let mut bins: Vec<Vec<Vec<u32>>> = vec![vec![Vec::new(); bands]; segments.len().div_ceil(chunk)];
    std::thread::scope(|s| {
        for (c, (part, bins)) in segments.chunks(chunk).zip(&mut bins).enumerate() {
            s.spawn(move || {
                for (i, seg) in part.iter().enumerate() {
                    let (lo, hi) = (seg.a[1].min(seg.b[1]) - 1.0, seg.a[1].max(seg.b[1]) + 1.0);
                    let (left, right) = (seg.a[0].min(seg.b[0]), seg.a[0].max(seg.b[0]));
                    if hi < 0.0 || lo >= height as f32 || right < -1.0 || left > width as f32 + 1.0 {
                        continue;
                    }
                    let first = lo.max(0.0) as usize / BAND_ROWS;
                    let last = (hi.min(height as f32 - 1.0) as usize / BAND_ROWS).min(bands - 1);
                    for bin in &mut bins[first..=last] {
                        bin.push((c * chunk + i) as u32);
                    }
                }
            });
        }
    });
    let row_bytes = width * 4;
    type Job<'a> = (usize, &'a mut [u8], &'a [Hit]);
    let mut work: Vec<Vec<Job>> = (0..threads).map(|_| Vec::new()).collect();
    for (band, (rows, hits)) in out
        .frame
        .bgra
        .chunks_mut(row_bytes * BAND_ROWS)
        .zip(out.hits.chunks(width * BAND_ROWS))
        .enumerate()
    {
        work[band % threads].push((band, rows, hits));
    }
    std::thread::scope(|s| {
        for jobs in work {
            let bins = &bins;
            s.spawn(move || {
                for (band, rows, hits) in jobs {
                    let mut lines = Band { top: band * BAND_ROWS, width, rows, hits };
                    for &i in bins.iter().flat_map(|b| &b[band]) {
                        lines.line(&segments[i as usize]);
                    }
                }
            });
        }
    });
}

/// The rows of the picture one line job writes, with what the visibility pass found there.
struct Band<'a> {
    top: usize,
    width: usize,
    rows: &'a mut [u8],
    hits: &'a [Hit],
}

impl Band<'_> {
    fn bottom(&self) -> usize {
        self.top + self.hits.len() / self.width
    }

    /// One anti-aliased line, a pixel wide: stepping along its longer side, two pixels across share each step.
    fn line(&mut self, seg: &Segment) {
        let ([x0, y0, z0], [x1, y1, z1]) = (seg.a, seg.b);
        let (dx, dy) = (x1 - x0, y1 - y0);
        let steep = dy.abs() > dx.abs();
        // Along the major axis m, across it n.
        let (m0, m1, n0, dn, dm) = if steep { (y0, y1, x0, dx, dy) } else { (x0, x1, y0, dy, dx) };
        let (lo, hi) = (m0.min(m1), m0.max(m1));
        // Only the steps whose pixels can fall in this band's rows.
        let (mut first, mut last) = (lo.floor() as i64, hi.floor() as i64);
        let (top, bottom) = (self.top as i64, self.bottom() as i64);
        if steep {
            first = first.max(top - 1);
            last = last.min(bottom);
        } else if dy.abs() > 1e-6 {
            // Where along x the line is inside rows top-1 .. bottom+1.
            let at = |y: f32| x0 + (y - y0) * dx / dy;
            let (a, b) = (at(top as f32 - 1.0), at(bottom as f32 + 1.0));
            first = first.max(a.min(b).floor() as i64 - 1);
            last = last.min(a.max(b).ceil() as i64 + 1);
        }
        let limit = if steep { bottom } else { self.width as i64 };
        first = first.max(0);
        last = last.min(limit - 1);
        for m in first..=last {
            let at = (m as f32 + 0.5).clamp(lo, hi);
            let t = if dm.abs() > 1e-6 { (at - m0) / dm } else { 0.0 };
            let n = n0 + dn * t - 0.5;
            let z = z0 + (z1 - z0) * t;
            let base = n.floor();
            let frac = n - base;
            for (across, cover) in [(base as i64, 1.0 - frac), (base as i64 + 1, frac)] {
                let (x, y) = if steep { (across, m) } else { (m, across) };
                self.plot(x, y, z, seg, cover);
            }
        }
    }

    fn plot(&mut self, x: i64, y: i64, z: f32, seg: &Segment, cover: f32) {
        if x < 0 || x >= self.width as i64 || y < self.top as i64 || y >= self.bottom() as i64 || cover <= 0.0 {
            return;
        }
        let i = (y as usize - self.top) * self.width + x as usize;
        let hit = self.hits[i];
        let seen = match seg.test {
            Test::None => true,
            _ if hit.triangle == u32::MAX => true,
            Test::Edge(tris) if tris.contains(&hit.triangle) => true,
            _ => z >= hit.inv_depth * (1.0 - DEPTH_SLACK),
        };
        if !seen {
            return;
        }
        let a = (seg.alpha * cover).clamp(0.0, 1.0);
        let px = &mut self.rows[i * 4..i * 4 + 3];
        for k in 0..3 {
            px[k] = (f32::from(px[k]) + (f32::from(seg.colour[k]) - f32::from(px[k])) * a).round() as u8;
        }
    }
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

    use super::{Frame, WIRE_EDGES_DRAGGING, draw};
    use crate::media::mesh::load::tests::{quad_cube, two_parts, wavy_sheet};
    use crate::media::mesh::look::{BackFaces, Background, Lights, Look, Mode};
    use crate::media::mesh::shade::part_colour;

    const SIDE: u32 = 100;
    const FRONT: Camera = Camera { yaw: 0.0, pitch: 0.0, zoom: 1.0, pan: [0.0, 0.0] };

    fn dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("graft-mesh-look-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn look(mode: Mode) -> Look {
        Look { mode: Some(mode), ..Look::default() }
    }

    fn shot(mesh: &crate::media::mesh::load::Mesh, camera: &Camera, look: &Look) -> Frame {
        draw(mesh, camera, SIDE, SIDE, look, [0.0; 3], false)
    }

    /// The pixel's RGB.
    fn rgb(frame: &Frame, x: usize, y: usize) -> [u8; 3] {
        let i = (y * frame.width as usize + x) * 4;
        [frame.bgra[i + 2], frame.bgra[i + 1], frame.bgra[i]]
    }

    fn near(a: [u8; 3], b: [u8; 3], by: u8) -> bool {
        (0..3).all(|k| a[k].abs_diff(b[k]) <= by)
    }

    /// Textured is the picture the viewer drew before display modes, byte for byte, from every side;
    /// so is the default look on a model with textures or colours.
    #[test]
    fn textured_draws_the_pictures_of_before() {
        let dir = dir("textured");
        let mut meshes: Vec<_> = squares(&dir).into_iter().collect();
        meshes.push(two_parts(&dir));
        let turned = Camera { yaw: 2.5, pitch: -0.4, zoom: 1.7, pan: [0.1, -0.2] };
        for mesh in &meshes {
            for camera in [Camera::default(), FRONT, turned] {
                let before = render(mesh, &camera, 120, 90, [0.1, 0.12, 0.15]).bgra;
                for look in [look(Mode::Textured), Look::default()] {
                    assert!(draw(mesh, &camera, 120, 90, &look, [0.1, 0.12, 0.15], false).bgra == before);
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Solid is neutral clay whatever the texture; Colours shows base and vertex colours without textures.
    #[test]
    fn solid_is_clay_and_colours_leave_out_textures() {
        let dir = dir("solid");
        let corners = [(35, 35), (65, 35), (35, 65), (65, 65)];
        for mesh in squares(&dir) {
            let solid = shot(&mesh, &FRONT, &look(Mode::Solid));
            let seen = corners.map(|(x, y)| rgb(&solid, x, y));
            assert!(seen.iter().all(|&c| near(c, seen[0], 2) && near(c, [c[0]; 3], 8)), "{seen:?}");
            // The square's Kd and factor are white: without its picture it is one plain colour.
            let colours = shot(&mesh, &FRONT, &look(Mode::Colours));
            let seen = corners.map(|(x, y)| rgb(&colours, x, y));
            assert!(seen.iter().all(|&c| near(c, seen[0], 2)), "{seen:?}");
        }
        let parts = two_parts(&dir);
        let colours = shot(&parts, &FRONT, &look(Mode::Colours));
        let (left, right) = (rgb(&colours, 30, 50), rgb(&colours, 70, 50));
        assert!(left[0] > 150 && left[1] < 20 && left[2] < 20, "red Kd: {left:?}");
        assert!(right[2] > 150 && right[0] < 20 && right[1] < 20, "blue Kd: {right:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Normals are drawn as a normal map stores them, in the model's space: a square facing +z is
    /// (128, 128, 255) from the front, turned, and from behind.
    #[test]
    fn normals_are_colours_of_the_direction() {
        let dir = dir("normals");
        let [square, _] = squares(&dir);
        let mut turned = FRONT;
        turned.orbit(20.0, 10.0, 100.0);
        let mut behind = FRONT;
        behind.orbit(100.0, 0.0, 100.0);
        for camera in [FRONT, turned, behind] {
            let frame = shot(&square, &camera, &look(Mode::Normals));
            assert!(near(rgb(&frame, 50, 50), [128, 128, 255], 2), "{:?}", rgb(&frame, 50, 50));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Each part has a colour of its own, and the frame says which triangle (so which part) is at a pixel.
    #[test]
    fn parts_have_colours_of_their_own() {
        let dir = dir("parts");
        let parts = two_parts(&dir);
        let flat = Look { lights: Lights::Flat, ..look(Mode::Parts) };
        let frame = shot(&parts, &FRONT, &flat);
        let colour = |p: usize| part_colour(p).map(|c| (c * 255.0).round() as u8);
        assert!(near(rgb(&frame, 30, 50), colour(0), 2) && near(rgb(&frame, 70, 50), colour(1), 2));
        assert_ne!(colour(0), colour(1));
        let part_at = |x: usize, y: usize| {
            let t = frame.ids[y * SIDE as usize + x];
            (t != u32::MAX).then(|| parts.parts[parts.tri_part[t as usize] as usize].as_str())
        };
        assert_eq!((part_at(30, 50), part_at(70, 50), part_at(2, 2)), (Some("left"), Some("right"), None));
        assert!(shot(&parts, &FRONT, &look(Mode::Solid)).ids.is_empty(), "only the parts mode keeps them");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The UV checker alternates light and dark squares through the texture coordinates; a model
    /// without them cannot use it and is drawn in its own mode instead.
    #[test]
    fn the_uv_checker_follows_the_uvs() {
        let dir = dir("checker");
        for mesh in squares(&dir) {
            let frame = shot(&mesh, &FRONT, &Look { lights: Lights::Flat, ..look(Mode::UvChecker) });
            // The square spans 18..82 px: eight squares of 8 px.
            let row: Vec<bool> = (0..8).map(|i| rgb(&frame, 22 + 8 * i, 54)[1] > 100).collect();
            assert_eq!(row, [true, false, true, false, true, false, true, false], "{row:?}");
        }
        let cube = quad_cube(&dir);
        assert!(Mode::UvChecker.unavailable(&cube).is_some());
        assert_eq!(look(Mode::UvChecker).mode_for(&cube), Mode::Solid);
        assert!(shot(&cube, &Camera::default(), &look(Mode::UvChecker)).bgra == shot(&cube, &Camera::default(), &look(Mode::Solid)).bgra);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The wireframe draws a quad's own edges, not the diagonal its triangles share; a triangle mesh's
    /// diagonal is an edge. It sees through the model; on top of the solid it hides what is behind.
    #[test]
    fn the_wireframe_draws_polygon_edges() {
        let dir = dir("wire");
        let [glb_square, obj_square] = squares(&dir);
        let lit = |f: &Frame, x: usize, y: usize| rgb(f, x, y)[1] > 40;
        let tri = shot(&glb_square, &FRONT, &look(Mode::Wireframe));
        let quad = shot(&obj_square, &FRONT, &look(Mode::Wireframe));
        let middle = |f: &Frame| (48..53).any(|y| lit(f, 50, y));
        assert!(middle(&tri) && !middle(&quad), "the diagonal through the middle");
        for f in [&tri, &quad] {
            assert!(lit(f, 18, 50) || lit(f, 19, 50), "the left side");
            assert!(!lit(f, 35, 65) && !lit(f, 5, 50), "inside and beside the square: nothing");
            assert!(f.note.is_none());
        }
        // A cube of quads from the front: see-through shows the back face's smaller square inside the
        // front one; on the solid, the front face is plain.
        let cube = quad_cube(&dir);
        let xray = shot(&cube, &FRONT, &look(Mode::Wireframe));
        let solid = shot(&cube, &FRONT, &Look { flat: true, ..look(Mode::SolidWire) });
        let clay = rgb(&solid, 50, 50);
        assert!((15..22).any(|x| lit(&xray, x, 50)), "the front face's side");
        assert!((26..32).any(|x| lit(&xray, x, 50)), "the back face's side, seen through");
        assert!((26..50).all(|x| near(rgb(&solid, x, 50), clay, 3)), "no hidden edge on the solid");
        let dark = (5..50).filter(|&x| rgb(&solid, x, 50)[1] + 30 < clay[1]).count();
        assert!(dark >= 1, "the front face's own side is drawn on the clay");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Flat shading gives a face one colour; smooth blends the corners' normals (the cube's are shared).
    #[test]
    fn flat_and_smooth_shading() {
        let dir = dir("shading");
        let cube = quad_cube(&dir);
        let camera = Camera::default();
        let smooth = shot(&cube, &camera, &look(Mode::Solid));
        let flat = shot(&cube, &camera, &Look { flat: true, ..look(Mode::Solid) });
        // Two points on the face towards the viewer.
        let (a, b) = ((44, 50), (56, 62));
        assert!(near(rgb(&flat, a.0, a.1), rgb(&flat, b.0, b.1), 1));
        assert!(!near(rgb(&smooth, a.0, a.1), rgb(&smooth, b.0, b.1), 3));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Back faces: shown as the front, culled (nothing there) or tinted red; front faces stay.
    #[test]
    fn back_faces_show_cull_or_tint() {
        let dir = dir("back");
        let [square, _] = squares(&dir);
        let mut behind = FRONT;
        behind.orbit(100.0, 0.0, 100.0);
        let solid = |back_faces| Look { back_faces, ..look(Mode::Solid) };
        let shown = rgb(&shot(&square, &behind, &solid(BackFaces::Show)), 50, 50);
        let front = rgb(&shot(&square, &FRONT, &solid(BackFaces::Cull)), 50, 50);
        assert!(near(shown, front, 2) && shown[1] > 60, "{shown:?} {front:?}");
        assert_eq!(rgb(&shot(&square, &behind, &solid(BackFaces::Cull)), 50, 50), [0, 0, 0]);
        let tinted = rgb(&shot(&square, &behind, &solid(BackFaces::Tint)), 50, 50);
        assert!(tinted[0] > tinted[1] + 80 && tinted[0] > tinted[2] + 80, "{tinted:?}");
        assert!(near(rgb(&shot(&square, &FRONT, &solid(BackFaces::Tint)), 50, 50), front, 0));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The grid, the axes and the box each add lines (the axes in red, green and blue, the box in amber),
    /// and only where they are.
    #[test]
    fn grid_axes_and_box() {
        let dir = dir("overlays");
        let cube = quad_cube(&dir);
        let camera = Camera::default();
        let plain = shot(&cube, &camera, &look(Mode::Solid));
        let changed = |f: &Frame| (0..f.bgra.len() / 4).filter(|i| f.bgra[i * 4..i * 4 + 3] != plain.bgra[i * 4..i * 4 + 3]).count();
        let count = |f: &Frame, test: fn([u8; 3]) -> bool| {
            (0..SIDE as usize * SIDE as usize).filter(|i| test(rgb(f, i % SIDE as usize, i / SIDE as usize))).count()
        };
        let grid = shot(&cube, &camera, &Look { grid: true, ..look(Mode::Solid) });
        assert!(changed(&grid) > 50);
        assert_eq!(rgb(&grid, 50, 45), rgb(&plain, 50, 45), "the model hides the grid behind it");
        let axes = shot(&cube, &camera, &Look { axes: true, ..look(Mode::Solid) });
        let red = |c: [u8; 3]| c[0] > 150 && c[1] < 100 && c[2] < 100;
        let green = |c: [u8; 3]| c[1] > 120 && c[0] < 100 && c[2] < 100;
        assert!(count(&axes, red) > 5 && count(&axes, green) > 5);
        assert_eq!(count(&plain, red), 0);
        let boxed = shot(&cube, &camera, &Look { bounds: true, ..look(Mode::Solid) });
        let amber = |c: [u8; 3]| c[0] > 180 && c[1] > 120 && c[2] < 110;
        assert!(count(&boxed, amber) > 40 && count(&plain, amber) == 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Flat lights show the colours as they are; studio lights shade them. Backgrounds: dark (the
    /// panel's), light, checker.
    #[test]
    fn lights_and_backgrounds() {
        let dir = dir("lights");
        let [square, _] = squares(&dir);
        let flat = shot(&square, &FRONT, &Look { lights: Lights::Flat, ..look(Mode::Textured) });
        assert_eq!(rgb(&flat, 35, 35), [255, 0, 0]);
        let studio = shot(&square, &FRONT, &look(Mode::Textured));
        assert!(rgb(&studio, 35, 35)[0] < 250);
        let bg = |background| shot(&square, &FRONT, &Look { background, ..look(Mode::Solid) });
        let dark = draw(&square, &FRONT, SIDE, SIDE, &look(Mode::Solid), [0.2, 0.2, 0.2], false);
        assert!(near(rgb(&dark, 2, 2), [51; 3], 1));
        assert_eq!(rgb(&bg(Background::Light), 2, 2), [222; 3]);
        let checker = bg(Background::Checker);
        assert_ne!(rgb(&checker, 2, 2), rgb(&checker, 18, 2));
        assert_eq!(rgb(&checker, 2, 2), rgb(&checker, 2, 34));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Past its share of edges the wireframe draws an even share and says so: while dragging the share is
    /// smaller, so a dense model stays light to turn.
    #[test]
    fn a_dense_wireframe_says_it_shows_some_edges() {
        let sheet = wavy_sheet(400, 400);
        assert!(sheet.edges().len() > WIRE_EDGES_DRAGGING && sheet.edges().len() < super::WIRE_EDGES);
        let camera = Camera::default();
        for mode in [Mode::Wireframe, Mode::SolidWire] {
            let still = draw(&sheet, &camera, SIDE, SIDE, &look(mode), [0.0; 3], false);
            let dragged = draw(&sheet, &camera, SIDE, SIDE, &look(mode), [0.0; 3], true);
            assert_eq!(still.note, None);
            assert_eq!(dragged.note.as_deref(), Some("Wireframe: a dense model, 1 in 2 of its 480,800 edges shown"));
        }
    }

    /// Every mode on a model of a million triangles, timed (run by hand: cargo test -p graft-ui
    /// million_triangles -- --ignored --nocapture).
    #[test]
    #[ignore]
    fn million_triangles_in_every_mode() {
        let sheet = wavy_sheet(708, 708);
        println!("{} triangles, {} edges", sheet.triangles.len(), sheet.edges().len());
        let camera = Camera::default();
        for mode in Mode::ALL {
            for (w, h, dragging) in [(1280, 900, false), (640, 450, true)] {
                let frame = draw(&sheet, &camera, w, h, &look(mode), [0.0; 3], dragging);
                println!("{:<18} {w} x {h} {:>7.1} ms {}", mode.label(), frame.millis, frame.note.unwrap_or_default());
            }
        }
        let all = Look { flat: true, back_faces: BackFaces::Tint, grid: true, axes: true, bounds: true, ..look(Mode::SolidWire) };
        let frame = draw(&sheet, &camera, 1280, 900, &all, [0.0; 3], false);
        println!("every toggle      1280 x 900 {:>7.1} ms", frame.millis);
    }
}
