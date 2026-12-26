//! Reading and writing splat files: the standard 3DGS binary PLY (the INRIA layout, little endian, with Graft's comment line naming
//! the axes, the up vector and the antialiasing flag) and Niantic's SPZ (versions 1 to 3 read, version 3 written, OpenGL axes),
//! the same rules as the Python pack's `graft_3d.splat.ply` and `spz`: a PLY Graft wrote is written again byte for byte, by
//! either side. Files are untrusted: headers, counts and lengths are bounded and checked, a PLY that is no splat (a mesh, a
//! point cloud), an ASCII or big-endian one, or SuperSplat's compressed layout is refused with a sentence.

use std::{
    fs::File,
    io::{BufWriter, Read, Write},
    path::Path,
};

/// Files larger than this are refused.
pub const MAX_FILE_BYTES: u64 = 4 << 30;
/// Splats with more Gaussians than this are refused.
pub const MAX_COUNT: usize = 50_000_000;
const MAX_HEADER: usize = 64 * 1024;
const SPZ_MAGIC: u32 = 0x5053_474e;
const SPZ_WRITE_VERSION: u32 = 3;
const SPZ_COLOR_SCALE: f32 = 0.15;
const SPZ_ANTIALIASED: u8 = 0x1;
/// An SPZ that holds more than this is refused: 50 million Gaussians without higher bands, 16 million with all of them.
const SPZ_MAX_BYTES: usize = 1 << 30;
/// Past `SPZ_SMALL_BYTES` an SPZ may hold this many times its own size. Real scans hold 2 to 5 times it.
const SPZ_MAX_RATIO: usize = 200;
const SPZ_SMALL_BYTES: usize = 64 << 20;
/// How far from 1 a quaternion's length may be and still count as a unit one.
const UNIT_TOLERANCE: f32 = 1e-6;
/// The share of the Gaussians at either end of each axis that framing leaves out.
const FRAME_TAIL_PERCENT: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axes {
    /// x right, y down, z forward (3DGS training, Apple Sharp).
    OpenCv,
    /// x right, y up, z back (SPZ).
    OpenGl,
}

impl Axes {
    pub fn name(self) -> &'static str {
        match self {
            Axes::OpenCv => "opencv",
            Axes::OpenGl => "opengl",
        }
    }

    fn default_up(self) -> [f32; 3] {
        match self {
            Axes::OpenCv => [0.0, -1.0, 0.0],
            Axes::OpenGl => [0.0, 1.0, 0.0],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Ply,
    Spz,
}

/// The Gaussians as the file stores them (log scales, unit quaternions w x y z, logit opacities, SH coefficients), plus what
/// drawing needs ready: each world covariance (xx, xy, xz, yy, yz, zz) and the opacity after the sigmoid.
#[derive(Clone, Debug, Default)]
pub struct Splats {
    pub means: Vec<[f32; 3]>,
    pub log_scales: Vec<[f32; 3]>,
    pub quats: Vec<[f32; 4]>,
    pub opacities: Vec<f32>,
    pub dc: Vec<[f32; 3]>,
    /// The higher bands, `rest_k` coefficients per Gaussian with the colour innermost.
    pub rest: Vec<f32>,
    pub rest_k: usize,
    pub axes: Option<Axes>,
    pub up: [f32; 3],
    pub antialiased: bool,
    pub cov: Vec<[f32; 6]>,
    pub alpha: Vec<f32>,
    pub center: [f32; 3],
    pub radius: f32,
    /// The size of the file read.
    pub bytes: u64,
}

impl Splats {
    pub fn len(&self) -> usize {
        self.means.len()
    }

    pub fn axes(&self) -> Axes {
        self.axes.unwrap_or(Axes::OpenCv)
    }

    pub fn sh_degree(&self) -> usize {
        match self.rest_k {
            0 => 0,
            3 => 1,
            8 => 2,
            _ => 3,
        }
    }

    /// Fill what drawing needs: covariances, opacities and the framed centre and radius.
    pub fn finish(mut self) -> Result<Self, String> {
        if self.means.is_empty() {
            return Err("the file holds no Gaussians".into());
        }
        let n = self.len();
        self.cov = (0..n).map(|i| covariance(self.quats[i], self.log_scales[i])).collect();
        self.alpha = self.opacities.iter().map(|&o| sigmoid(o)).collect();
        let (center, radius) = frame(&self.means);
        (self.center, self.radius) = (center, radius);
        Ok(self)
    }

    /// The same Gaussians in `axes` (OpenCV and OpenGL differ by a half turn about x); `finish` it again before drawing.
    pub(crate) fn with_axes(&self, axes: Axes) -> Splats {
        if self.axes() == axes {
            return self.clone();
        }
        let mut s = self.clone();
        for m in &mut s.means {
            m[1] = -m[1];
            m[2] = -m[2];
        }
        for q in &mut s.quats {
            q[2] = -q[2];
            q[3] = -q[3];
        }
        let signs = sh_signs([1.0, -1.0, -1.0]);
        for (j, v) in s.rest.iter_mut().enumerate() {
            *v *= signs[(j / 3) % s.rest_k.max(1)];
        }
        s.up = [s.up[0], -s.up[1], -s.up[2]];
        s.axes = Some(axes);
        s
    }
}

/// The sign each higher SH coefficient takes when the axes flip by `flip` (3DGS basis order; see the Python `sh_signs`).
fn sh_signs(f: [f32; 3]) -> [f32; 15] {
    let [sx, sy, sz] = f;
    [sy, sz, sx, sx * sy, sy * sz, 1.0, sx * sz, 1.0, sy, sx * sy * sz, sy, sz, sx, sz, sx]
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn normalized(q: [f32; 4]) -> [f32; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 0.0 { q.map(|v| v / n) } else { [1.0, 0.0, 0.0, 0.0] }
}

/// R S Sᵀ Rᵀ from a quaternion (w x y z, normalised here) and log scales.
pub fn covariance(q: [f32; 4], log_scale: [f32; 3]) -> [f32; 6] {
    let [w, x, y, z] = normalized(q);
    let r = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ];
    let s = log_scale.map(f32::exp);
    let m: [[f32; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| r[i][j] * s[j]));
    let dot = |a: usize, b: usize| m[a][0] * m[b][0] + m[a][1] * m[b][1] + m[a][2] * m[b][2];
    [dot(0, 0), dot(0, 1), dot(0, 2), dot(1, 1), dot(1, 2), dot(2, 2)]
}

/// The centre and radius a camera frames: the box of the centres without 2 % of them at either end of each axis.
pub fn frame(means: &[[f32; 3]]) -> ([f32; 3], f32) {
    let n = means.len();
    if n == 0 {
        return ([0.0; 3], 1.0);
    }
    let lo = (n - 1) * FRAME_TAIL_PERCENT / 100;
    let mut a = [0.0f32; 3];
    let mut b = [0.0f32; 3];
    let mut column = Vec::with_capacity(n);
    for k in 0..3 {
        column.clear();
        column.extend(means.iter().map(|m| m[k]));
        let cmp = |x: &f32, y: &f32| x.total_cmp(y);
        a[k] = *column.select_nth_unstable_by(lo, cmp).1;
        b[k] = *column.select_nth_unstable_by(n - 1 - lo, cmp).1;
    }
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let radius = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() / 2.0;
    (std::array::from_fn(|k| (a[k] + b[k]) / 2.0), if radius > 0.0 { radius } else { 1.0 })
}

/// The format a file's first bytes name: a PLY whose header is a 3DGS splat's, or an SPZ (gzip with the SPZ magic inside).
pub fn sniff(path: &Path) -> Option<Format> {
    let mut head = vec![0u8; MAX_HEADER];
    let mut f = File::open(path).ok()?;
    let mut got = 0;
    while got < head.len() {
        match f.read(&mut head[got..]) {
            Ok(0) | Err(_) => break,
            Ok(k) => got += k,
        }
    }
    head.truncate(got);
    if head.starts_with(b"ply") {
        return ply_header(&head, "").ok().map(|_| Format::Ply);
    }
    if head.starts_with(&[0x1f, 0x8b]) {
        let mut inner = [0u8; 4];
        let mut gz = flate2::read::GzDecoder::new(&head[..]);
        return (gz.read_exact(&mut inner).is_ok() && u32::from_le_bytes(inner) == SPZ_MAGIC).then_some(Format::Spz);
    }
    None
}

/// Read a .ply or .spz splat (told apart by its first bytes).
pub fn load(path: &Path) -> Result<Splats, String> {
    let size = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if size > MAX_FILE_BYTES {
        return Err(format!("the file is larger than the viewer reads ({} GB)", MAX_FILE_BYTES >> 30));
    }
    let raw = std::fs::read(path).map_err(|e| e.to_string())?;
    let mut splats = if raw.starts_with(b"ply") {
        read_ply(&raw)?
    } else if raw.starts_with(&[0x1f, 0x8b]) {
        read_spz(&raw)?
    } else {
        return Err("it is neither a PLY nor an SPZ splat".into());
    };
    splats.bytes = size;
    splats.finish()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Scalar {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "char" | "int8" => Self::I8,
            "uchar" | "uint8" => Self::U8,
            "short" | "int16" => Self::I16,
            "ushort" | "uint16" => Self::U16,
            "int" | "int32" => Self::I32,
            "uint" | "uint32" => Self::U32,
            "float" | "float32" => Self::F32,
            "double" | "float64" => Self::F64,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    fn read(self, b: &[u8]) -> f32 {
        match self {
            Self::I8 => b[0] as i8 as f32,
            Self::U8 => b[0] as f32,
            Self::I16 => i16::from_le_bytes([b[0], b[1]]) as f32,
            Self::U16 => u16::from_le_bytes([b[0], b[1]]) as f32,
            Self::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            Self::U32 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            Self::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Self::F64 => f64::from_le_bytes(b[..8].try_into().unwrap_or([0; 8])) as f32,
        }
    }
}

struct Element {
    name: String,
    count: usize,
    /// Property names and types; `None` for a list.
    props: Vec<(String, Option<Scalar>)>,
}

/// What a splat PLY's header says: the Gaussians' properties and offsets in a row, their count, the higher SH coefficients,
/// where their rows start, and Graft's comment.
struct PlyHeader {
    count: usize,
    stride: usize,
    columns: std::collections::HashMap<String, (usize, Scalar)>,
    rest_k: usize,
    start: usize,
    comment: std::collections::HashMap<String, String>,
}

const REQUIRED: [&str; 14] =
    ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"];

fn ply_header(raw: &[u8], _name: &str) -> Result<PlyHeader, String> {
    if !raw.starts_with(b"ply\n") && !raw.starts_with(b"ply\r\n") {
        return Err("it is not a PLY file".into());
    }
    let window = &raw[..raw.len().min(MAX_HEADER)];
    let end = window
        .windows(11)
        .position(|w| w == b"end_header\n")
        .ok_or_else(|| format!("the PLY header does not end within {} KB", MAX_HEADER / 1024))?;
    let text = std::str::from_utf8(&raw[..end]).map_err(|_| "the PLY header is not plain text".to_owned())?;
    let lines: Vec<&str> = text.split('\n').map(|l| l.trim()).collect();
    let format = lines.iter().find_map(|l| l.strip_prefix("format ")).map(|f| f.split_whitespace().next().unwrap_or(""));
    if format != Some("binary_little_endian") {
        return Err(format!(
            "a {} PLY; Graft reads 3DGS splats from binary little-endian PLY files only",
            format.unwrap_or("no")
        ));
    }
    let mut elements: Vec<Element> = Vec::new();
    let mut comment = std::collections::HashMap::new();
    for line in lines.iter().skip(2) {
        let words: Vec<&str> = line.split_whitespace().collect();
        match words.as_slice() {
            ["comment", "graft", rest @ ..] => {
                for w in rest {
                    if let Some((k, v)) = w.split_once('=') {
                        comment.insert(k.to_owned(), v.to_owned());
                    }
                }
            }
            ["element", name, count] if count.bytes().all(|b| b.is_ascii_digit()) => elements.push(Element {
                name: (*name).to_owned(),
                count: count.parse().map_err(|_| format!("the element count {count} is too large"))?,
                props: Vec::new(),
            }),
            ["property", "list", .., name] if !elements.is_empty() => {
                if let Some(e) = elements.last_mut() {
                    e.props.push(((*name).to_owned(), None));
                }
            }
            ["property", ty, name] if !elements.is_empty() => {
                let ty = Scalar::parse(ty).ok_or_else(|| format!("the PLY property line \u{201c}{line}\u{201d} is not one Graft reads"))?;
                if let Some(e) = elements.last_mut() {
                    e.props.push(((*name).to_owned(), Some(ty)));
                }
            }
            _ => {}
        }
    }
    if elements.iter().any(|e| e.name == "chunk" || e.props.iter().any(|(p, _)| p.starts_with("packed_"))) {
        return Err("it is a compressed PLY (SuperSplat's packed layout); save it from there as an uncompressed PLY or as SPZ".into());
    }
    let Some(vi) = elements.iter().position(|e| e.name == "vertex") else {
        return Err("it is a PLY but not a 3D Gaussian splat: it has no vertex element (a mesh or a point cloud?)".into());
    };
    let vertex = &elements[vi];
    let missing: Vec<&str> = REQUIRED.into_iter().filter(|r| !vertex.props.iter().any(|(p, _)| p == r)).collect();
    if !missing.is_empty() {
        let more = if missing.len() > 4 { " and more" } else { "" };
        return Err(format!(
            "it is a PLY but not a 3D Gaussian splat: it has no {}{more} (a mesh or a point cloud?)",
            missing[..missing.len().min(4)].join(", ")
        ));
    }
    let mut start = end + 11;
    for e in &elements[..vi] {
        let mut row = 0;
        for (_, t) in &e.props {
            row += t.ok_or_else(|| format!("the element \u{201c}{}\u{201d} before the Gaussians has list properties; Graft cannot skip it", e.name))?.size();
        }
        let bytes = e.count.checked_mul(row).and_then(|b| start.checked_add(b));
        start = bytes.ok_or_else(|| format!("its header promises {} of \u{201c}{}\u{201d}, more than a file can hold", e.count, e.name))?;
    }
    let mut columns = std::collections::HashMap::new();
    let mut stride = 0;
    for (p, t) in &vertex.props {
        let t = t.ok_or("the Gaussians have a list property, which a 3DGS PLY does not")?;
        columns.insert(p.clone(), (stride, t));
        stride += t.size();
    }
    if vertex.count > MAX_COUNT {
        return Err(format!("it holds {} Gaussians; Graft reads up to {}", vertex.count, MAX_COUNT));
    }
    let rest = (0..).take_while(|i| columns.contains_key(&format!("f_rest_{i}"))).count();
    let all_rest = columns.keys().filter(|k| k.starts_with("f_rest_")).count();
    if rest != all_rest || rest % 3 != 0 || ![0, 3, 8, 15].contains(&(rest / 3)) {
        return Err(format!("it has {all_rest} f_rest properties; a 3DGS splat has 0, 9, 24 or 45 (SH degree 0 to 3)"));
    }
    Ok(PlyHeader { count: vertex.count, stride, columns, rest_k: rest / 3, start, comment })
}

fn read_ply(raw: &[u8]) -> Result<Splats, String> {
    let h = ply_header(raw, "")?;
    let n = h.count;
    let need = h.start as u128 + n as u128 * h.stride as u128;
    if need > raw.len() as u128 {
        let held = raw.len().saturating_sub(h.start) / h.stride.max(1);
        return Err(format!("it is cut short: its header promises {n} Gaussians, the file holds {held}"));
    }
    let col = |name: &str| h.columns[name];
    let get = |row: &[u8], (at, t): (usize, Scalar)| t.read(&row[at..]);
    let names3 = |a: &str| [0, 1, 2].map(|k| col(&format!("{a}{k}")));
    let (xyz, dc, scale) = ([col("x"), col("y"), col("z")], names3("f_dc_"), names3("scale_"));
    let rot = [0, 1, 2, 3].map(|k| col(&format!("rot_{k}")));
    let opacity = col("opacity");
    let k = h.rest_k;
    let rest: Vec<(usize, Scalar)> = (0..3 * k).map(|i| col(&format!("f_rest_{i}"))).collect();
    let mut s = Splats { rest_k: k, ..Default::default() };
    s.means.reserve(n);
    s.rest.reserve(n * k * 3);
    for row in raw[h.start..h.start + n * h.stride].chunks_exact(h.stride) {
        s.means.push(xyz.map(|c| get(row, c)));
        s.dc.push(dc.map(|c| get(row, c)));
        s.log_scales.push(scale.map(|c| get(row, c)));
        s.opacities.push(get(row, opacity));
        s.quats.push(unit(rot.map(|c| get(row, c))).ok_or("a rotation quaternion is zero")?);
        // PLY keeps the bands channel by channel; the value keeps them coefficient by coefficient.
        for j in 0..k {
            for c in 0..3 {
                s.rest.push(get(row, rest[c * k + j]));
            }
        }
    }
    let axes = match h.comment.get("axes").map(String::as_str) {
        None | Some("opencv") => Axes::OpenCv,
        Some("opengl") => Axes::OpenGl,
        Some(other) => return Err(format!("its Graft comment names the axes \u{201c}{other}\u{201d}; Graft knows opencv, opengl")),
    };
    s.axes = Some(axes);
    s.up = match h.comment.get("up") {
        Some(text) => parse_up(text).ok_or_else(|| format!("its Graft comment's up vector \u{201c}{text}\u{201d} is not three numbers"))?,
        None => axes.default_up(),
    };
    s.antialiased = h.comment.get("antialiased").is_some_and(|v| v == "1");
    Ok(s)
}

fn parse_up(text: &str) -> Option<[f32; 3]> {
    let v: Vec<f32> = text.split(',').map(|t| t.parse().ok()).collect::<Option<_>>()?;
    let v: [f32; 3] = v.try_into().ok()?;
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    (n > 0.0 && n.is_finite()).then(|| if (n - 1.0).abs() > UNIT_TOLERANCE { v.map(|x| x / n) } else { v })
}

/// `q` of unit length (kept as it is when already within the tolerance, so files round-trip bit for bit).
fn unit(q: [f32; 4]) -> Option<[f32; 4]> {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n == 0.0 {
        return None;
    }
    if !n.is_finite() {
        // Drawing skips it; saving keeps it as it was.
        return Some(q);
    }
    Some(if (n - 1.0).abs() > UNIT_TOLERANCE { q.map(|v| v / n) } else { q })
}

/// The header Graft writes; the Python pack writes the same.
fn ply_header_text(s: &Splats) -> String {
    let up = s.up.map(|u| format!("{u}")).join(",");
    let mut head = format!(
        "ply\nformat binary_little_endian 1.0\ncomment graft axes={} up={up} antialiased={}\nelement vertex {}\n",
        s.axes().name(),
        u8::from(s.antialiased),
        s.len()
    );
    let mut names: Vec<String> = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"].map(String::from).to_vec();
    names.extend((0..s.rest_k * 3).map(|i| format!("f_rest_{i}")));
    names.extend(["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"].map(String::from));
    for p in names {
        head.push_str(&format!("property float {p}\n"));
    }
    head.push_str("end_header\n");
    head
}

pub fn write_ply(s: &Splats, path: &Path) -> std::io::Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    out.write_all(ply_header_text(s).as_bytes())?;
    let k = s.rest_k;
    for i in 0..s.len() {
        let mut row: Vec<f32> = Vec::with_capacity(17 + 3 * k);
        row.extend(s.means[i]);
        row.extend([0.0; 3]);
        row.extend(s.dc[i]);
        for c in 0..3 {
            row.extend((0..k).map(|j| s.rest[(i * k + j) * 3 + c]));
        }
        row.push(s.opacities[i]);
        row.extend(s.log_scales[i]);
        row.extend(s.quats[i]);
        for v in row {
            out.write_all(&v.to_le_bytes())?;
        }
    }
    out.flush()
}

fn read_spz(raw: &[u8]) -> Result<Splats, String> {
    let mut gz = flate2::read::GzDecoder::new(raw);
    let mut head = [0u8; 16];
    gz.read_exact(&mut head).map_err(|_| "it is cut short before the end of its SPZ header".to_owned())?;
    let word = |at: usize| u32::from_le_bytes(head[at..at + 4].try_into().unwrap_or([0; 4]));
    let (magic, version, n) = (word(0), word(4), word(8) as usize);
    let (degree, bits, flags) = (head[12] as usize, head[13] as u32, head[14]);
    if magic != SPZ_MAGIC {
        return Err("it is a gzip file but not an SPZ splat".into());
    }
    if !(1..=3).contains(&version) {
        return Err(format!("it is SPZ version {version}; Graft reads versions 1 to 3"));
    }
    if degree > 3 {
        return Err(format!("it names SH degree {degree}; SPZ holds 0 to 3"));
    }
    if n > MAX_COUNT {
        return Err(format!("it holds {n} Gaussians; Graft reads up to {MAX_COUNT}"));
    }
    if n == 0 {
        return Err("the file holds no Gaussians".into());
    }
    let k = [0, 3, 8, 15][degree];
    let pos_bytes = if version == 1 { 6 } else { 9 };
    let rot_bytes = if version >= 3 { 4 } else { 3 };
    let sizes = [n * pos_bytes, n, n * 3, n * 3, n * rot_bytes, n * k * 3];
    let total: usize = sizes.iter().sum();
    if total > SPZ_MAX_BYTES || total > SPZ_SMALL_BYTES.max(raw.len().saturating_mul(SPZ_MAX_RATIO)) {
        return Err(format!("its header promises {n} Gaussians, {} MB, more than Graft reads from a file of this size", total >> 20));
    }
    let mut body = Vec::with_capacity(total);
    gz.take(total as u64).read_to_end(&mut body).map_err(|e| format!("the SPZ stream is damaged ({e})"))?;
    if body.len() < total {
        return Err(format!("it is cut short: its header promises {n} Gaussians"));
    }
    let mut parts = Vec::with_capacity(6);
    let mut at = 0;
    for size in sizes {
        parts.push(&body[at..at + size]);
        at += size;
    }
    let (pos, alpha, color, scale, rot, sh) = (parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]);
    let mut s = Splats { rest_k: k, axes: Some(Axes::OpenGl), up: Axes::OpenGl.default_up(), ..Default::default() };
    s.antialiased = flags & SPZ_ANTIALIASED != 0;
    let fixed_scale = (1u32 << bits.min(31)) as f32;
    for i in 0..n {
        s.means.push(std::array::from_fn(|c| {
            if version == 1 {
                let at = (i * 3 + c) * 2;
                half_to_f32(u16::from_le_bytes([pos[at], pos[at + 1]]))
            } else {
                let at = (i * 3 + c) * 3;
                let mut v = pos[at] as i32 | (pos[at + 1] as i32) << 8 | (pos[at + 2] as i32) << 16;
                if v & 0x80_0000 != 0 {
                    v |= !0xff_ffff;
                }
                v as f32 / fixed_scale
            }
        }));
        let a = (alpha[i] as f32 / 255.0).clamp(0.25 / 255.0, 254.75 / 255.0);
        s.opacities.push((a / (1.0 - a)).ln());
        s.dc.push(std::array::from_fn(|c| (color[i * 3 + c] as f32 / 255.0 - 0.5) / SPZ_COLOR_SCALE));
        s.log_scales.push(std::array::from_fn(|c| scale[i * 3 + c] as f32 / 16.0 - 10.0));
        let xyzw = if version >= 3 {
            smallest_three(rot[i * 4..i * 4 + 4].try_into().unwrap_or([0; 4]))
        } else {
            let xyz: [f32; 3] = std::array::from_fn(|c| rot[i * 3 + c] as f32 / 127.5 - 1.0);
            let w = (1.0 - xyz[0] * xyz[0] - xyz[1] * xyz[1] - xyz[2] * xyz[2]).max(0.0).sqrt();
            [xyz[0], xyz[1], xyz[2], w]
        };
        s.quats.push(normalized([xyzw[3], xyzw[0], xyzw[1], xyzw[2]]));
    }
    s.rest = sh.iter().map(|&b| (b as f32 - 128.0) / 128.0).collect();
    Ok(s)
}

fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x3ff) as f32;
    sign * match exp {
        0 => frac * 2f32.powi(-24),
        31 => if frac == 0.0 { f32::INFINITY } else { f32::NAN },
        e => (1.0 + frac / 1024.0) * 2f32.powi(e - 15),
    }
}

/// SPZ version 3's rotation: the index of the largest component, then the other three as sign and 9 bits (x y z w order).
fn smallest_three(r: [u8; 4]) -> [f32; 4] {
    let mut comp = u32::from_le_bytes(r);
    const MASK: u32 = (1 << 9) - 1;
    let largest = (comp >> 30) as usize;
    let mut q = [0.0f32; 4];
    let mut sum = 0.0;
    for i in (0..4).rev() {
        if i != largest {
            let mag = (comp & MASK) as f32;
            let neg = (comp >> 9) & 1;
            comp >>= 10;
            let v = std::f32::consts::FRAC_1_SQRT_2 * mag / MASK as f32;
            q[i] = if neg == 1 { -v } else { v };
            sum += q[i] * q[i];
        }
    }
    q[largest] = (1.0 - sum).max(0.0).sqrt();
    q
}

fn pack_smallest_three(q: [f32; 4]) -> [u8; 4] {
    let largest = (0..4).fold(0, |best, i| if q[i].abs() > q[best].abs() { i } else { best });
    let negate = q[largest] < 0.0;
    const MASK: u32 = (1 << 9) - 1;
    let mut comp = largest as u32;
    for (i, v) in q.iter().enumerate() {
        if i != largest {
            let negbit = u32::from((*v < 0.0) != negate);
            let mag = ((MASK as f32) * (v.abs() / std::f32::consts::FRAC_1_SQRT_2) + 0.5) as u32;
            comp = (comp << 10) | (negbit << 9) | mag.min(MASK);
        }
    }
    comp.to_le_bytes()
}

fn to_u8(x: f32) -> u8 {
    x.round().clamp(0.0, 255.0) as u8
}

fn quantize_sh(x: f32, bucket: i32) -> u8 {
    let q = (x * 128.0 + 128.0).round() as i32;
    let q = (q + bucket / 2) / bucket * bucket;
    q.clamp(0, 255) as u8
}

/// SPZ version 3 in OpenGL axes, with Niantic's quantisation (as the Python pack writes it).
pub fn write_spz(splats: &Splats, path: &Path) -> Result<(), String> {
    let s = splats.with_axes(Axes::OpenGl);
    let n = s.len();
    let reach = s.means.iter().flatten().fold(0.0f32, |m, v| m.max(v.abs()));
    let whole = if reach > 0.0 { ((reach as f64 + 1.0).log2().ceil() as i32) + 1 } else { 1 };
    let bits = (23 - whole).clamp(0, 12) as u32;
    let mut body: Vec<u8> = Vec::with_capacity(n * (9 + 1 + 3 + 3 + 4 + s.rest_k * 3) + 16);
    body.extend(SPZ_MAGIC.to_le_bytes());
    body.extend(SPZ_WRITE_VERSION.to_le_bytes());
    body.extend((n as u32).to_le_bytes());
    body.extend([s.sh_degree() as u8, bits as u8, if s.antialiased { SPZ_ANTIALIASED } else { 0 }, 0]);
    for m in &s.means {
        for v in m {
            let fixed = (*v as f64 * (1u64 << bits) as f64).round() as i64;
            if fixed.unsigned_abs() >= 1 << 23 {
                return Err(format!("the scene reaches {reach} units from its origin, more than SPZ's 24-bit positions hold"));
            }
            body.extend([(fixed & 0xff) as u8, ((fixed >> 8) & 0xff) as u8, ((fixed >> 16) & 0xff) as u8]);
        }
    }
    body.extend(s.opacities.iter().map(|&o| to_u8(sigmoid(o) * 255.0)));
    body.extend(s.dc.iter().flatten().map(|&c| to_u8(c * (SPZ_COLOR_SCALE * 255.0) + 0.5 * 255.0)));
    body.extend(s.log_scales.iter().flatten().map(|&l| to_u8((l + 10.0) * 16.0)));
    for q in &s.quats {
        body.extend(pack_smallest_three([q[1], q[2], q[3], q[0]]));
    }
    let per = s.rest_k * 3;
    for (j, &v) in s.rest.iter().enumerate() {
        body.push(quantize_sh(v, if j % per.max(1) < 9 { 8 } else { 16 }));
    }
    let file = File::create(path).map_err(|e| e.to_string())?;
    let mut gz = flate2::write::GzEncoder::new(BufWriter::new(file), flate2::Compression::default());
    gz.write_all(&body).and_then(|()| gz.finish()?.flush()).map_err(|e| e.to_string())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The tiny scene both renderers are held to (written by the Python pack, see fixtures/README.md).
    pub(crate) const SCENE: &[u8] = include_bytes!("fixtures/scene.ply");

    /// `n` random Gaussians of SH degree `degree` in a unit ball (a fixed seed).
    pub(crate) fn random(n: usize, degree: usize) -> Splats {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        let k = [0, 3, 8, 15][degree];
        let mut s = Splats { rest_k: k, axes: Some(Axes::OpenCv), up: [0.0, -1.0, 0.0], ..Default::default() };
        for _ in 0..n {
            s.means.push([next(), next(), next()]);
            s.log_scales.push([next() - 5.0, next() - 5.0, next() - 5.0]);
            s.quats.push(normalized([next(), next(), next(), next()]));
            s.opacities.push(next() * 3.0);
            s.dc.push([next(), next(), next()]);
            s.rest.extend((0..k * 3).map(|_| next() * 0.2));
        }
        s.finish().unwrap()
    }

    pub(crate) fn scene() -> Splats {
        let mut s = read_ply(SCENE).unwrap();
        s.bytes = SCENE.len() as u64;
        s.finish().unwrap()
    }

    fn temp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("graft-splat-load-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    /// A PLY the Python pack wrote is read and written again byte for byte.
    #[test]
    fn a_ply_round_trips_byte_for_byte() {
        let s = scene();
        assert_eq!((s.len(), s.sh_degree(), s.axes(), s.up), (120, 3, Axes::OpenCv, [0.0, -1.0, 0.0]));
        let path = temp("again.ply");
        write_ply(&s, &path).unwrap();
        assert!(std::fs::read(&path).unwrap() == SCENE, "the bytes differ");
        assert_eq!(sniff(&path), Some(Format::Ply));
        std::fs::remove_file(&path).unwrap();
    }

    /// SPZ keeps every value within its quantisation, and comes back in OpenGL axes: turned back, the same scene.
    #[test]
    fn an_spz_round_trips_within_its_quantisation() {
        let s = scene();
        let path = temp("scene.spz");
        write_spz(&s, &path).unwrap();
        assert_eq!(sniff(&path), Some(Format::Spz));
        let back = load(&path).unwrap();
        assert_eq!((back.len(), back.sh_degree(), back.axes()), (s.len(), 3, Axes::OpenGl));
        let back = back.with_axes(Axes::OpenCv);
        let worst = |a: &dyn Fn(&Splats, usize) -> Vec<f32>| {
            (0..s.len()).flat_map(|i| a(&s, i).into_iter().zip(a(&back, i))).fold(0.0f32, |m, (x, y)| m.max((x - y).abs()))
        };
        assert!(worst(&|t, i| t.means[i].to_vec()) <= 0.5 / 4096.0 + 1e-6);
        assert!(worst(&|t, i| t.log_scales[i].to_vec()) <= 0.5 / 16.0 + 1e-5);
        assert!(worst(&|t, i| t.dc[i].to_vec()) <= 0.5 / (0.15 * 255.0) + 1e-5);
        assert!(worst(&|t, i| vec![sigmoid(t.opacities[i])]) <= 0.5 / 255.0 + 1e-5);
        // SH: half a step of 1/128, then to a multiple of 8 (first band, 5 bits) or 16 (4 bits); values past ±1 are clipped.
        let sh = |t: &Splats, i: usize, band: std::ops::Range<usize>| -> Vec<f32> {
            band.map(|j| if s.rest[i * 45 + j].abs() < 0.95 { t.rest[i * 45 + j] } else { 0.0 }).collect()
        };
        assert!(worst(&|t, i| sh(t, i, 0..9)) <= 4.5 / 128.0 + 1e-5);
        assert!(worst(&|t, i| sh(t, i, 9..45)) <= 8.5 / 128.0 + 1e-5);
        for i in 0..s.len() {
            let (a, b) = (s.quats[i], back.quats[i]);
            let d = a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>().abs();
            assert!(d > 1.0 - 1e-4, "rotation {i}: {a:?} came back as {b:?}");
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// A small SPZ that unpacks to gigabytes is refused by its header, before anything is unpacked.
    #[test]
    fn an_spz_that_promises_too_much_is_refused() {
        for (count, degree) in [(50_000_000u32, 3u8), (50_000_000, 0), (4_000_000, 0)] {
            let mut head = [SPZ_MAGIC, 3, count].map(u32::to_le_bytes).concat();
            head.extend([degree, 12, 0, 0]);
            let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
            gz.write_all(&head).unwrap();
            gz.write_all(&vec![0; 1 << 20]).unwrap();
            let e = read_spz(&gz.finish().unwrap()).unwrap_err();
            assert!(e.contains("more than Graft reads"), "{e}");
        }
    }

    /// A mesh PLY, an ASCII one, a cut one and SuperSplat's compressed one are refused with a sentence; none is taken for a splat.
    #[test]
    fn other_plys_are_refused() {
        let mesh = "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n";
        let ascii = "ply\nformat ascii 1.0\nelement vertex 0\nend_header\n";
        let packed = "ply\nformat binary_little_endian 1.0\nelement chunk 1\nproperty float min_x\nelement vertex 1\nproperty uint packed_position\nend_header\n";
        for (text, says) in [(mesh, "not a 3D Gaussian splat"), (ascii, "a ascii PLY"), (packed, "compressed PLY")] {
            let path = temp("other.ply");
            std::fs::write(&path, text).unwrap();
            assert_eq!(sniff(&path), None, "{text}");
            let e = load(&path).unwrap_err();
            assert!(e.contains(says), "{e}");
        }
        // Counts whose bytes no number holds: before, adding them up ended the program.
        let body = std::str::from_utf8(&SCENE[..SCENE.windows(11).position(|w| w == b"end_header\n").unwrap() + 11]).unwrap();
        for count in ["18446744073709551615", "9223372036854775807", "1000000000000"] {
            let text = body.replacen("element vertex", &format!("element extra {count}\nproperty double a\nelement vertex"), 1);
            let path = temp("huge.ply");
            std::fs::write(&path, text).unwrap();
            sniff(&path);
            let e = load(&path).unwrap_err();
            assert!(e.contains("more than a file can hold") || e.contains("cut short"), "{e}");
            std::fs::remove_file(&path).unwrap();
        }
        let path = temp("cut.ply");
        std::fs::write(&path, &SCENE[..SCENE.len() - 100]).unwrap();
        assert!(load(&path).unwrap_err().contains("cut short"));
        std::fs::write(&path, [0x1f, 0x8b, 8, 0, 0, 0]).unwrap();
        assert!(load(&path).is_err());
        std::fs::remove_file(&path).unwrap();
    }
}
