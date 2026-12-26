//! The CPU splat renderer (gpui has no 3-D pipeline), by the rules of the Python pack's pure-PyTorch rasteriser
//! (`graft_3d.splat.rasterize`, adapted from gsplat's reference implementation): each Gaussian projected through a pinhole camera
//! (EWA footprint with gsplat's 1.3 x field-of-view clamp and 0.3 px low-pass), culled outside the picture and behind the near
//! plane, coloured by its spherical harmonics seen from the camera, listed in the 16 x 16 px tiles its 3-sigma box touches, each
//! list sorted front to back, and composited per pixel (alpha capped at 0.999, under 1/255 skipped, a pixel done when its
//! transmittance would fall to 1e-4; a pixel takes a Gaussian only inside its 3-sigma box). Work is split by rows of tiles over
//! scoped threads. A test holds the picture equal to the Python rasteriser's on a fixture scene.

use std::time::Instant;

use super::load::Splats;

/// Field of view across the shorter side, radians.
pub const FOV: f32 = 0.70;
/// The margin the framed sphere gets.
const FRAME_MARGIN: f32 = 1.05;
const TILE: usize = 16;
const EPS2D: f32 = 0.3;
const ALPHA_MIN: f32 = 1.0 / 255.0;
const ALPHA_MAX: f32 = 0.999;
const T_MIN: f32 = 1e-4;
/// Tile entries one picture may hold (8 bytes each); past it the picture is drawn with fewer Gaussians.
const MAX_ENTRIES: usize = 48_000_000;
/// Pitch stays inside this (radians) so the camera never flips over the pole.
const MAX_PITCH: f32 = 1.55;
const SH_C0: f32 = 0.282_094_8;
const SH_C1: f32 = 0.488_602_5;
const SH_C2: [f32; 5] = [1.092_548_5, -1.092_548_5, 0.315_391_57, -1.092_548_5, 0.546_274_2];
const SH_C3: [f32; 7] = [-0.590_043_6, 2.890_611_4, -0.457_045_8, 0.373_176_33, -0.457_045_8, 1.445_305_7, -0.590_043_6];

type M3 = [[f32; 3]; 3];

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize(a: [f32; 3]) -> [f32; 3] {
    let n = dot(a, a).sqrt().max(1e-12);
    a.map(|v| v / n)
}

fn mul(a: &M3, v: [f32; 3]) -> [f32; 3] {
    [dot(a[0], v), dot(a[1], v), dot(a[2], v)]
}

fn matmul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]))
}

/// Where the viewer's camera is, relative to the framed splat: orbit angles about the up axis (0, 0 looks along the scene's
/// forward axis), zoom (1 = the framed sphere fits) and pan (in radii, along the view's right and up).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub yaw: f32,
    pub pitch: f32,
    pub zoom: f32,
    pub pan: [f32; 2],
}

impl Default for Camera {
    /// From the front: a splat made from a photo is seen from where the photo was taken.
    fn default() -> Self {
        Self { yaw: 0.0, pitch: 0.0, zoom: 1.0, pan: [0.0, 0.0] }
    }
}

impl Camera {
    /// Turn by a pointer move of `dx`, `dy` px in a view `height` px tall (a full drag across turns about half a circle).
    pub fn orbit(&mut self, dx: f32, dy: f32, height: f32) {
        let k = std::f32::consts::PI / height.max(1.0);
        self.yaw -= dx * k;
        self.pitch = (self.pitch + dy * k).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Move the target with the pointer (`dx`, `dy` px in a view `height` px tall).
    pub fn pan_by(&mut self, dx: f32, dy: f32, height: f32) {
        let k = 2.0 / (height.max(1.0) * self.zoom);
        self.pan[0] -= dx * k;
        self.pan[1] += dy * k;
    }

    /// Zoom in (`steps` > 0) or out by wheel steps.
    pub fn zoom_by(&mut self, steps: f32) {
        self.zoom = (self.zoom * 1.15f32.powf(steps)).clamp(0.05, 200.0);
    }
}

/// A pinhole camera: world to camera in OpenCV axes (x right, y down, z forward), focal lengths and principal point in px.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pinhole {
    pub rot: M3,
    pub t: [f32; 3],
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
    pub width: u32,
    pub height: u32,
    pub near: f32,
}

impl Pinhole {
    fn position(&self) -> [f32; 3] {
        let r = &self.rot;
        std::array::from_fn(|j| -(r[0][j] * self.t[0] + r[1][j] * self.t[1] + r[2][j] * self.t[2]))
    }
}

/// The rotation that turns `up` to +y: the shortest turn, or a half turn about x when `up` is -y.
pub fn up_rotation(up: [f32; 3]) -> M3 {
    let u = normalize(up);
    let c = u[1];
    if c > 1.0 - 1e-6 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    if c < -1.0 + 1e-6 {
        return [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
    }
    let v = cross(u, [0.0, 1.0, 0.0]);
    let k = [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]];
    let kk = matmul(&k, &k);
    std::array::from_fn(|i| std::array::from_fn(|j| f32::from(i == j) + k[i][j] + kk[i][j] / (1.0 + c)))
}

/// The viewer's orbit camera (the Python pack's `orbit_camera` with the viewer's field of view).
pub fn orbit(s: &Splats, camera: &Camera, up: [f32; 3], width: u32, height: u32) -> Pinhole {
    let c = up_rotation(up);
    let (sy, cy, sp, cp) = (camera.yaw.sin(), camera.yaw.cos(), camera.pitch.sin(), camera.pitch.cos());
    let back = [cp * sy, sp, cp * cy];
    let right = normalize(cross([0.0, 1.0, 0.0], back));
    let upv = cross(back, right);
    let r = s.radius;
    let centre = mul(&c, s.center);
    let target: [f32; 3] = std::array::from_fn(|k| centre[k] + (right[k] * camera.pan[0] + upv[k] * camera.pan[1]) * r);
    let distance = r / (FOV / 2.0).sin() * FRAME_MARGIN / camera.zoom;
    let eye: [f32; 3] = std::array::from_fn(|k| target[k] + back[k] * distance);
    let rcc = [right, upv.map(|v| -v), back.map(|v| -v)];
    let rot = matmul(&rcc, &c);
    let t = mul(&rcc, eye).map(|v| -v);
    let focal = width.min(height) as f32 / 2.0 / (FOV / 2.0).tan();
    Pinhole { rot, t, fx: focal, fy: focal, cx: width as f32 / 2.0, cy: height as f32 / 2.0, width, height, near: r * 1e-3 }
}

/// One rendered picture: BGRA rows, how long it took, and how many Gaussians it drew from (every `stride`-th).
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
    pub millis: f32,
    pub stride: usize,
}

/// A Gaussian through the camera.
#[derive(Clone, Copy)]
struct Proj {
    x: f32,
    y: f32,
    conic: [f32; 3],
    radius: f32,
    depth: f32,
    opacity: f32,
    color: [f32; 3],
    /// Tiles x0, y0, x1, y1 (end exclusive).
    tiles: [u32; 4],
}

fn sh_color(s: &Splats, i: usize, dir: [f32; 3]) -> [f32; 3] {
    let dc = s.dc[i];
    let mut out = dc.map(|v| SH_C0 * v);
    let k = s.rest_k;
    if k > 0 {
        let d = normalize(dir);
        let (x, y, z) = (d[0], d[1], d[2]);
        let sh = &s.rest[i * k * 3..(i + 1) * k * 3];
        let at = |j: usize, c: usize| sh[j * 3 + c];
        let mut basis = [0.0f32; 15];
        basis[0] = -SH_C1 * y;
        basis[1] = SH_C1 * z;
        basis[2] = -SH_C1 * x;
        if k > 3 {
            let (xx, yy, zz, xy, yz, xz) = (x * x, y * y, z * z, x * y, y * z, x * z);
            basis[3] = SH_C2[0] * xy;
            basis[4] = SH_C2[1] * yz;
            basis[5] = SH_C2[2] * (2.0 * zz - xx - yy);
            basis[6] = SH_C2[3] * xz;
            basis[7] = SH_C2[4] * (xx - yy);
            if k > 8 {
                basis[8] = SH_C3[0] * y * (3.0 * xx - yy);
                basis[9] = SH_C3[1] * xy * z;
                basis[10] = SH_C3[2] * y * (4.0 * zz - xx - yy);
                basis[11] = SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
                basis[12] = SH_C3[4] * x * (4.0 * zz - xx - yy);
                basis[13] = SH_C3[5] * z * (xx - yy);
                basis[14] = SH_C3[6] * x * (xx - 3.0 * yy);
            }
        }
        for (j, b) in basis.iter().enumerate().take(k) {
            for (c, o) in out.iter_mut().enumerate() {
                *o += b * at(j, c);
            }
        }
    }
    out.map(|v| (v + 0.5).max(0.0))
}

fn project(s: &Splats, i: usize, cam: &Pinhole, eye: [f32; 3], tiles: (u32, u32)) -> Option<Proj> {
    let m = s.means[i];
    let r = &cam.rot;
    let mc: [f32; 3] = std::array::from_fn(|k| dot(r[k], m) + cam.t[k]);
    let (tx, ty, tz) = (mc[0], mc[1], mc[2]);
    if !(tz > cam.near) || !tx.is_finite() || !ty.is_finite() {
        return None;
    }
    let c6 = s.cov[i];
    let cw = [[c6[0], c6[1], c6[2]], [c6[1], c6[3], c6[4]], [c6[2], c6[4], c6[5]]];
    // R C Rᵀ
    let rc = matmul(r, &cw);
    let cc: M3 = std::array::from_fn(|a| std::array::from_fn(|b| dot(rc[a], r[b])));
    let (w, h) = (cam.width as f32, cam.height as f32);
    let (tan_x, tan_y) = (0.5 * w / cam.fx, 0.5 * h / cam.fy);
    let (lim_xp, lim_xn) = ((w - cam.cx) / cam.fx + 0.3 * tan_x, cam.cx / cam.fx + 0.3 * tan_x);
    let (lim_yp, lim_yn) = ((h - cam.cy) / cam.fy + 0.3 * tan_y, cam.cy / cam.fy + 0.3 * tan_y);
    let cx_ = tz * (tx / tz).clamp(-lim_xn, lim_xp);
    let cy_ = tz * (ty / tz).clamp(-lim_yn, lim_yp);
    let j0 = [cam.fx / tz, 0.0, -cam.fx * cx_ / (tz * tz)];
    let j1 = [0.0, cam.fy / tz, -cam.fy * cy_ / (tz * tz)];
    let (cj0, cj1) = (mul(&cc, j0), mul(&cc, j1));
    let (a0, b, c0) = (dot(j0, cj0), 0.5 * (dot(j0, cj1) + dot(j1, cj0)), dot(j1, cj1));
    let det_orig = a0 * c0 - b * b;
    let (a, c) = (a0 + EPS2D, c0 + EPS2D);
    let det_raw = a * c - b * b;
    if !(det_raw > 1e-10) {
        return None;
    }
    let det = det_raw;
    let (x, y) = (cam.fx * tx / tz + cam.cx, cam.fy * ty / tz + cam.cy);
    let half = (a + c) / 2.0;
    let v1 = half + (half * half - det).max(0.01).sqrt();
    let radius = (3.0 * v1.sqrt()).ceil();
    if !x.is_finite() || !y.is_finite() || !radius.is_finite() {
        return None;
    }
    if x + radius <= 0.0 || x - radius >= w || y + radius <= 0.0 || y - radius >= h {
        return None;
    }
    let t = TILE as f32;
    let span = |lo: f32, hi: f32, n: u32| (((lo / t).floor().clamp(0.0, n as f32)) as u32, ((hi / t).ceil().clamp(0.0, n as f32)) as u32);
    let (x0, x1) = span(x - radius, x + radius, tiles.0);
    let (y0, y1) = span(y - radius, y + radius, tiles.1);
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    let mut opacity = s.alpha[i];
    if s.antialiased {
        opacity *= (det_orig / det).max(0.0).sqrt();
    }
    let dir = [m[0] - eye[0], m[1] - eye[1], m[2] - eye[2]];
    Some(Proj {
        x,
        y,
        conic: [c / det, -b / det, a / det],
        radius,
        depth: tz,
        opacity,
        color: sh_color(s, i, dir),
        tiles: [x0, y0, x1, y1],
    })
}

/// Draw every `stride`-th Gaussian of `s` from `cam` over `background` (RGB 0..1): RGB and coverage per pixel.
pub fn render_rgb(s: &Splats, cam: &Pinhole, background: [f32; 3], stride: usize) -> (Vec<[f32; 3]>, Vec<f32>, usize) {
    let (width, height) = (cam.width.max(1) as usize, cam.height.max(1) as usize);
    let tiles = (width.div_ceil(TILE) as u32, height.div_ceil(TILE) as u32);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16);
    let eye = cam.position();
    let mut stride = stride.max(1);
    let (projs, offsets, mut entries) = loop {
        let picked = s.len().div_ceil(stride);
        let chunk = picked.div_ceil(threads).max(1);
        let mut parts: Vec<Vec<(u32, Proj)>> = vec![Vec::new(); picked.div_ceil(chunk)];
        std::thread::scope(|scope| {
            for (c, out) in parts.iter_mut().enumerate() {
                scope.spawn(move || {
                    for k in c * chunk..((c + 1) * chunk).min(picked) {
                        let i = k * stride;
                        if let Some(p) = project(s, i, cam, eye, tiles) {
                            out.push((i as u32, p));
                        }
                    }
                });
            }
        });
        let projs: Vec<(u32, Proj)> = parts.into_iter().flatten().collect();
        let n_tiles = (tiles.0 * tiles.1) as usize;
        let mut counts = vec![0usize; n_tiles + 1];
        for (_, p) in &projs {
            let [x0, y0, x1, y1] = p.tiles;
            for ty in y0..y1 {
                for tx in x0..x1 {
                    counts[(ty * tiles.0 + tx) as usize + 1] += 1;
                }
            }
        }
        for k in 1..counts.len() {
            counts[k] += counts[k - 1];
        }
        let total = counts[n_tiles];
        if total > MAX_ENTRIES && projs.len() > 1 {
            stride *= 2;
            continue;
        }
        let mut cursor = counts.clone();
        let mut entries = vec![(0.0f32, 0u32); total];
        for (j, (_, p)) in projs.iter().enumerate() {
            let [x0, y0, x1, y1] = p.tiles;
            for ty in y0..y1 {
                for tx in x0..x1 {
                    let slot = &mut cursor[(ty * tiles.0 + tx) as usize];
                    entries[*slot] = (p.depth, j as u32);
                    *slot += 1;
                }
            }
        }
        break (projs, counts, entries);
    };

    let mut rgb = vec![[0.0f32; 3]; width * height];
    let mut alpha = vec![0.0f32; width * height];
    // One job per row of tiles: its rows of pixels and its tiles' entries (tile-major, so a row of tiles is one range).
    let row_px = width * TILE;
    let mut jobs: Vec<Vec<(usize, &mut [[f32; 3]], &mut [f32], &mut [(f32, u32)])>> = (0..threads).map(|_| Vec::new()).collect();
    let mut rest: &mut [(f32, u32)] = &mut entries;
    let mut taken = 0;
    for (band, (pix, cov)) in rgb.chunks_mut(row_px).zip(alpha.chunks_mut(row_px)).enumerate() {
        let end = offsets[((band + 1) * tiles.0 as usize).min(offsets.len() - 1)];
        let (mine, after) = std::mem::take(&mut rest).split_at_mut(end - taken);
        rest = after;
        taken = end;
        jobs[band % threads].push((band, pix, cov, mine));
    }
    std::thread::scope(|scope| {
        for work in jobs {
            let (projs, offsets) = (&projs, &offsets);
            scope.spawn(move || {
                for (band, pix, cov, list) in work {
                    let base = offsets[band * tiles.0 as usize];
                    for tx in 0..tiles.0 as usize {
                        let tile = band * tiles.0 as usize + tx;
                        let range = offsets[tile] - base..offsets[tile + 1] - base;
                        let list = &mut list[range];
                        list.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(projs[a.1 as usize].0.cmp(&projs[b.1 as usize].0)));
                        draw_tile(projs, list, tx * TILE, band * TILE, width, pix, cov, background);
                    }
                }
            });
        }
    });
    (rgb, alpha, stride)
}

#[allow(clippy::too_many_arguments)]
fn draw_tile(
    projs: &[(u32, Proj)],
    list: &[(f32, u32)],
    left: usize,
    top: usize,
    width: usize,
    rgb: &mut [[f32; 3]],
    cov: &mut [f32],
    background: [f32; 3],
) {
    let rows = rgb.len() / width;
    let (w, h) = ((width - left).min(TILE), rows.min(TILE));
    let mut t = [1.0f32; TILE * TILE];
    let mut acc = [[0.0f32; 3]; TILE * TILE];
    let mut done = [false; TILE * TILE];
    let mut left_px = w * h;
    for &(_, j) in list {
        if left_px == 0 {
            break;
        }
        let p = &projs[j as usize].1;
        // Only the pixels inside the Gaussian's 3-sigma box.
        let lo_x = ((p.x - p.radius - 0.5).ceil() - left as f32).max(0.0) as usize;
        let hi_x = ((p.x + p.radius - 0.5).floor() - left as f32 + 1.0).clamp(0.0, w as f32) as usize;
        let lo_y = ((p.y - p.radius - 0.5).ceil() - top as f32).max(0.0) as usize;
        let hi_y = ((p.y + p.radius - 0.5).floor() - top as f32 + 1.0).clamp(0.0, h as f32) as usize;
        let [ca, cb, cc] = p.conic;
        for py in lo_y..hi_y {
            let dy = p.y - ((top + py) as f32 + 0.5);
            for px in lo_x..hi_x {
                let k = py * TILE + px;
                if done[k] {
                    continue;
                }
                let dx = p.x - ((left + px) as f32 + 0.5);
                let sigma = 0.5 * (ca * dx * dx + cc * dy * dy) + cb * dx * dy;
                if sigma < 0.0 {
                    continue;
                }
                let a = (p.opacity * (-sigma).exp()).min(ALPHA_MAX);
                if a < ALPHA_MIN {
                    continue;
                }
                let next = t[k] * (1.0 - a);
                if next <= T_MIN {
                    done[k] = true;
                    left_px -= 1;
                    continue;
                }
                let wgt = a * t[k];
                for c in 0..3 {
                    acc[k][c] += p.color[c] * wgt;
                }
                t[k] = next;
            }
        }
    }
    for py in 0..h {
        for px in 0..w {
            let k = py * TILE + px;
            let out = py * width + left + px;
            rgb[out] = std::array::from_fn(|c| acc[k][c] + t[k] * background[c]);
            cov[out] = 1.0 - t[k];
        }
    }
}

/// Draw `s` from `cam` into a BGRA picture over `background` (RGB 0..1); `stride` > 1 draws every `stride`-th Gaussian.
pub fn render(s: &Splats, cam: &Pinhole, background: [f32; 3], stride: usize) -> Frame {
    let started = Instant::now();
    let (rgb, _, stride) = render_rgb(s, cam, background, stride);
    let mut bgra = Vec::with_capacity(rgb.len() * 4);
    for px in rgb {
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        bgra.extend([q(px[2]), q(px[1]), q(px[0]), 255]);
    }
    Frame { width: cam.width.max(1), height: cam.height.max(1), bgra, millis: started.elapsed().as_secs_f32() * 1000.0, stride }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media::splat::load::tests::scene;

    /// The cameras of the fixture scene and the pictures the Python rasteriser drew from them (fixtures/README.md).
    fn fixture_cameras() -> Vec<(Pinhole, [f32; 3], image::RgbImage)> {
        let spec: serde_json::Value = serde_json::from_str(include_str!("fixtures/scene.json")).unwrap();
        let pngs: [&[u8]; 3] = [include_bytes!("fixtures/scene-0.png"), include_bytes!("fixtures/scene-1.png"), include_bytes!("fixtures/scene-2.png")];
        let num = |v: &serde_json::Value| v.as_f64().unwrap() as f32;
        spec["cameras"]
            .as_array()
            .unwrap()
            .iter()
            .zip(pngs)
            .map(|(c, png)| {
                let vm = &c["viewmat"];
                let rot = std::array::from_fn(|i| std::array::from_fn(|j| num(&vm[i][j])));
                let t = std::array::from_fn(|i| num(&vm[i][3]));
                let cam = Pinhole {
                    rot,
                    t,
                    fx: num(&c["fx"]),
                    fy: num(&c["fy"]),
                    cx: num(&c["cx"]),
                    cy: num(&c["cy"]),
                    width: c["width"].as_u64().unwrap() as u32,
                    height: c["height"].as_u64().unwrap() as u32,
                    near: num(&c["near"]),
                };
                let bg = std::array::from_fn(|k| num(&c["background"][k]));
                (cam, bg, image::load_from_memory(png).unwrap().into_rgb8())
            })
            .collect()
    }

    /// The viewer's renderer draws the fixture scene as the Python rasteriser of the Render splat node does: no channel of any
    /// pixel further apart than 3/255, and on average under 0.25/255.
    #[test]
    fn the_picture_equals_the_python_rasterisers() {
        let s = scene();
        let spec: serde_json::Value = serde_json::from_str(include_str!("fixtures/scene.json")).unwrap();
        for (n, (cam, bg, want)) in fixture_cameras().into_iter().enumerate() {
            // The viewer's own orbit camera is the Python one.
            let o = &spec["cameras"][n]["orbit"];
            let f = |v: &serde_json::Value| v.as_f64().unwrap() as f32;
            let camera = Camera { yaw: f(&o["yaw"]), pitch: f(&o["pitch"]), zoom: f(&o["zoom"]), pan: [f(&o["pan"][0]), f(&o["pan"][1])] };
            let ours = orbit(&s, &camera, s.up, cam.width, cam.height);
            let close = |a: f32, b: f32| (a - b).abs() <= 1e-4 * (1.0 + b.abs());
            assert!((0..3).all(|i| (0..3).all(|j| close(ours.rot[i][j], cam.rot[i][j])) && close(ours.t[i], cam.t[i])), "camera {n}: {ours:?} vs {cam:?}");
            assert!(close(ours.fx, cam.fx) && close(ours.near, cam.near));
            let frame = render(&s, &cam, bg, 1);
            assert_eq!((frame.width, frame.height), want.dimensions());
            let (mut worst, mut sum) = (0i32, 0i64);
            for (got, want) in frame.bgra.chunks(4).zip(want.pixels()) {
                for c in 0..3 {
                    let d = (got[2 - c] as i32 - want.0[c] as i32).abs();
                    worst = worst.max(d);
                    sum += d as i64;
                }
            }
            let mean = sum as f64 / (want.len() as f64);
            println!("camera {n}: worst {worst}/255, mean {mean:.3}/255");
            assert!(worst <= 3 && mean < 0.25, "camera {n}: worst {worst}/255, mean {mean:.3}/255");
        }
    }

    /// The orbit camera turns, pans and zooms the way the pointer goes, and every `stride`-th Gaussian is drawn while moving.
    #[test]
    fn the_orbit_camera_follows_the_pointer() {
        let s = scene();
        let cov = |camera: &Camera| -> f32 { render_rgb(&s, &orbit(&s, camera, s.up, 64, 64), [0.0; 3], 1).1.iter().sum() };
        let front = Camera::default();
        let mut near = front;
        near.zoom_by(6.0);
        assert!(cov(&near) > cov(&front), "closer covers more of the picture");
        let mut moved = front;
        moved.pan_by(40.0, 0.0, 64.0);
        let column = |camera: &Camera| -> f32 {
            let (_, a, _) = render_rgb(&s, &orbit(&s, camera, s.up, 64, 64), [0.0; 3], 1);
            (0..64).map(|y| a[y * 64 + 60]).sum()
        };
        assert!(column(&moved) > column(&front), "panned left, the scene moves right");
        let mut turned = front;
        turned.orbit(32.0, 0.0, 64.0);
        let p = orbit(&s, &turned, s.up, 64, 64);
        assert_ne!(p.rot, orbit(&s, &front, s.up, 64, 64).rot);
        let (_, _, stride) = render_rgb(&s, &p, [0.0; 3], 4);
        assert_eq!(stride, 4);
    }

    /// The same scene in OpenGL axes, seen through the same turned camera, is the same picture (the axes, the rotations and the
    /// odd SH bands all follow the turn).
    #[test]
    fn a_splat_in_other_axes_draws_the_same() {
        let s = scene();
        let cam = orbit(&s, &Camera { yaw: 0.7, pitch: 0.3, ..Camera::default() }, s.up, 48, 40);
        let flip = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        let other = s.with_axes(crate::media::splat::load::Axes::OpenGl).finish().unwrap();
        let turned = Pinhole { rot: matmul(&cam.rot, &flip), ..cam };
        let (a, _, _) = render_rgb(&s, &cam, [0.2; 3], 1);
        let (b, _, _) = render_rgb(&other, &turned, [0.2; 3], 1);
        let worst = a.iter().zip(&b).flat_map(|(x, y)| (0..3).map(move |c| (x[c] - y[c]).abs())).fold(0.0f32, f32::max);
        assert!(worst < 1e-3, "{worst}");
    }

    /// A million Gaussians draw in a time the viewer can turn with (printed; run with --ignored for the reading).
    #[test]
    #[ignore]
    fn a_million_gaussians_reading() {
        let s = crate::media::splat::load::tests::random(1_000_000, 3);
        for (w, h) in [(1280, 900), (640, 450)] {
            let cam = orbit(&s, &Camera::default(), s.up, w, h);
            let frame = render(&s, &cam, [0.1; 3], 1);
            println!("{w} x {h}: {:.0} ms", frame.millis);
        }
    }
}
