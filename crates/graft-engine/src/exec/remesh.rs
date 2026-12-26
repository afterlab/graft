//! The Remesh node (`graft.std` Remesh, entry [`graft_std::REMESH`]): Instant Meshes in Rust (`graft-mesh`) on the
//! blocking pool, with progress and Cancel. The mesh is a file, or a `graft.mesh3d.mesh` value read from the worker that
//! made it; the new one is such a value on the host, plus a GLB and an OBJ in the outputs folder or the job's own.

use super::{Fail, Instance, Outs, pick, rust};
use crate::{
    jobs::NodeRunState,
    value::{Ident, Val, Value, sub_ident},
};
use graft_compile::PlanNode;
use graft_mesh::{Output, PolyMesh, Settings, Stop, Target, Watch, load, vec::V3, write};
use graft_protocol::ValueMeta;
use graft_types::{ConstValue, FileRef, OpaqueKind, PortName, Type};
use graft_workers::{HostData, HostTensor, HostValue, TensorBundle};
use serde_json::json;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
    sync::Mutex,
};

/// The mesh value of the 3D packs (`graft_3d.mesh.mesh.Mesh`).
const KIND: &str = "graft.mesh3d.mesh";
const WRONG: &str = "Remesh reads a mesh; wire one into its mesh input or pick a file";

/// The mesh to remesh, and what its value says besides the surface.
struct Source {
    mesh: load::Mesh,
    name: String,
    /// Whether z is up, as in TRELLIS meshes; files are y-up.
    z_up: bool,
    /// The material of a mesh without textures, kept.
    material: serde_json::Value,
}

/// The numbers of a tensor of `width` columns.
fn rows<const N: usize, T>(
    t: &HostTensor,
    dtype: &str,
    read: impl Fn([u8; 4]) -> T,
) -> Result<Vec<[T; N]>, String> {
    if t.dtype != dtype
        || t.shape.last() != Some(&(N as u64))
        || !t.data.len().is_multiple_of(4 * N)
    {
        return Err(format!(
            "the mesh's {} are {} {:?}",
            t.name, t.dtype, t.shape
        ));
    }
    let row = |r: &[u8]| std::array::from_fn(|k| read(std::array::from_fn(|b| r[4 * k + b])));
    Ok(t.data.chunks_exact(4 * N).map(row).collect())
}

/// A picture tensor (`[height, width, channels]`, 0 to 1) as a texture.
fn texture(t: &HostTensor) -> Result<load::Texture, String> {
    let [height, width, channels] = t.shape[..] else {
        return Err(format!("the mesh's {} is {:?}", t.name, t.shape));
    };
    let c = channels as usize;
    if t.dtype != "F32" || c == 0 || t.data.len() as u64 != height * width * channels * 4 {
        return Err(format!(
            "the mesh's {} is {} {:?}",
            t.name, t.dtype, t.shape
        ));
    }
    let bytes: Vec<u8> = (t.data.as_chunks::<4>().0.iter())
        .map(|&b| (f32::from_le_bytes(b).clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let rgba = bytes.chunks_exact(c).map(|p| match *p {
        [r, g, b, a, ..] => [r, g, b, a],
        [r, g, b] => [r, g, b, 255],
        [grey, ..] => [grey, grey, grey, 255],
        [] => [255; 4],
    });
    Ok(load::Texture {
        width: width as u32,
        height: height as u32,
        rgba: rgba.collect(),
    })
}

/// The mesh of a `graft.mesh3d.mesh` bundle.
fn from_bundle(bundle: &TensorBundle) -> Result<Source, String> {
    let find = |name: &str| bundle.tensors.iter().find(|t| t.name == name);
    let need = |name: &str| find(name).ok_or_else(|| WRONG.to_owned());
    let meta = &bundle.meta["bundle"];
    let mut mesh = load::Mesh::default();
    mesh.positions = rows(need("vertices")?, "F32", f32::from_le_bytes)?;
    mesh.triangles = rows(need("faces")?, "I32", |b| i32::from_le_bytes(b) as u32)?;
    let count = mesh.positions.len();
    if mesh
        .triangles
        .iter()
        .flatten()
        .any(|&i| i as usize >= count)
    {
        return Err("a face of the mesh names a vertex it does not have".into());
    }
    if let Some(t) = find("uvs") {
        mesh.uvs = rows(t, "F32", f32::from_le_bytes)?;
    }
    if let Some(t) = find("colors") {
        mesh.colors = rows(t, "F32", f32::from_le_bytes)?;
    }
    if (!mesh.uvs.is_empty() && mesh.uvs.len() != count)
        || (!mesh.colors.is_empty() && mesh.colors.len() != count)
    {
        return Err("the mesh has colours for only some of its vertices".into());
    }
    if let Some(t) = find("texture.base_color") {
        mesh.textures.push(texture(t)?);
    }
    let factor = meta["material"]["base_color_factor"].as_array();
    let base = factor.map_or([1.0; 4], |f| {
        std::array::from_fn(|k| f.get(k).and_then(serde_json::Value::as_f64).unwrap_or(1.0) as f32)
    });
    let mut material = load::Material {
        base,
        texture: (!mesh.textures.is_empty()).then_some(0),
    };
    // A white mesh without a texture or vertex colours has no colour to carry.
    if base == [1.0; 4] && mesh.textures.is_empty() && mesh.colors.is_empty() {
        material = load::Material::default();
    }
    mesh.materials.push(material);
    mesh.own_materials = 1;
    mesh.tri_material = vec![0; mesh.triangles.len()];
    let textured = bundle
        .tensors
        .iter()
        .any(|t| t.name.starts_with("texture."));
    Ok(Source {
        mesh,
        name: meta["name"].as_str().unwrap_or("mesh").to_owned(),
        z_up: meta["up"] == "z",
        // The factors of a textured material mean nothing without its textures.
        material: if textured {
            json!({})
        } else {
            meta["material"].clone()
        },
    })
}

/// The mesh of a file.
fn from_file(path: &Path) -> Result<Source, String> {
    let stem = path
        .file_stem()
        .map_or("mesh".into(), |s| s.to_string_lossy().into_owned());
    let mesh = load::load(path, "").map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Source {
        mesh,
        name: stem,
        z_up: false,
        material: json!({}),
    })
}

/// A new mesh as the value the 3D nodes read; `polygons` says which face each triangle is of.
fn to_value(mesh: &PolyMesh, source: &Source) -> HostValue {
    let (triangles, of) = mesh.triangles();
    let tensor = |name: &str, dtype: &str, shape: Vec<usize>, data: Vec<u8>| HostTensor {
        name: name.into(),
        dtype: dtype.into(),
        shape: shape.into_iter().map(|n| n as u64).collect(),
        data,
    };
    let corners = mesh
        .vertices
        .iter()
        .flat_map(|v| v.array())
        .flat_map(f32::to_le_bytes);
    let indices = triangles
        .iter()
        .flatten()
        .flat_map(|&i| (i as i32).to_le_bytes());
    let mut tensors = vec![
        tensor(
            "vertices",
            "F32",
            vec![mesh.vertices.len(), 3],
            corners.collect(),
        ),
        tensor("faces", "I32", vec![triangles.len(), 3], indices.collect()),
    ];
    if triangles.len() != mesh.faces.len() {
        let of = of.iter().flat_map(|&f| (f as i32).to_le_bytes()).collect();
        tensors.push(tensor("polygons", "I32", vec![triangles.len()], of));
    }
    let mut material = source.material.clone();
    if !mesh.colors.is_empty() {
        let colors = mesh.colors.iter().flatten().flat_map(|c| c.to_le_bytes());
        tensors.push(tensor(
            "colors",
            "F32",
            vec![mesh.colors.len(), 4],
            colors.collect(),
        ));
        // The vertex colours hold the material's colour already.
        if let Some(m) = material.as_object_mut() {
            m.remove("base_color_factor");
        }
    }
    let kind = OpaqueKind::new(KIND);
    HostValue {
        ty: Type::Opaque(kind.clone()),
        meta: ValueMeta::Opaque {
            kind,
            summary: format!(
                "{} vertices, {} faces",
                mesh.vertices.len(),
                mesh.faces.len()
            ),
        },
        data: HostData::Bundle(TensorBundle {
            tensors,
            meta: json!({
                "format": 1, "value": "opaque", "kind": KIND,
                "bundle": {"material": material, "up": if source.z_up { "z" } else { "y" }, "name": source.name},
            }),
        }),
    }
}

fn settings(inputs: &BTreeMap<PortName, Value>) -> Result<(Settings, bool), String> {
    let get = |name: &str| inputs.get(&PortName::new(name)).and_then(Value::as_const);
    let text = |name: &str| match get(name) {
        Some(ConstValue::String(s)) => s.as_str(),
        _ => "",
    };
    let number = |name: &str, default: f64| match get(name) {
        Some(ConstValue::Float(x)) => *x,
        Some(ConstValue::Int(i)) => *i as f64,
        _ => default,
    };
    let yes = |name: &str| matches!(get(name), Some(ConstValue::Bool(true)));
    let count = number("count", 0.0).clamp(0.0, graft_mesh::remesh::MAX_FACES) as u32;
    let target = match (text("target"), count) {
        ("edge length", _) => {
            let edge = number("edge_length", 0.0) as f32;
            if edge <= 0.0 {
                return Err("Size by is edge length: set Edge length to more than 0".into());
            }
            Target::EdgeLength(edge)
        }
        (_, 0) => Target::Auto,
        ("faces", n) => Target::Faces(n),
        (_, n) => Target::Vertices(n),
    };
    let crease = number("crease_angle", 0.0) as f32;
    let settings = Settings {
        output: match text("output") {
            "triangles" => Output::Triangles,
            "quad-dominant" => Output::QuadDominant,
            _ => Output::Quads,
        },
        target,
        crease_angle: (crease > 0.0).then_some(crease),
        align_to_boundaries: yes("align_to_boundaries"),
        intrinsic: text("smoothness") == "intrinsic",
        smooth_iterations: number("smooth_iterations", 2.0).max(0.0) as u32,
        deterministic: yes("deterministic"),
        seed: number("seed", 0.0) as u64,
        min_piece_area: number("min_part_area", 1e-5) as f32,
    };
    Ok((settings, yes("carry_colours")))
}

/// What the run says in the log: what came in, what went, what came out.
fn report(source: &Source, out: &graft_mesh::Remeshed) -> String {
    let (m, c) = (&out.mesh, &out.cleaned);
    let quads = m.with_corners(4);
    let triangles = m.with_corners(3);
    let mut text = format!(
        "{} vertices and {} triangles in {} remeshed to {} vertices and {} faces ({quads} quads, {triangles} triangles, {} others), \
         edges about {:.4} long, {} singularities",
        source.mesh.positions.len(),
        source.mesh.triangles.len(),
        if out.pieces == 1 {
            "1 piece".to_owned()
        } else {
            format!("{} pieces", out.pieces)
        },
        m.vertices.len(),
        m.faces.len(),
        m.faces.len() - quads - triangles,
        out.edge_length,
        out.singularities,
    );
    let cleaned = [
        (c.welded, "doubled vertices welded"),
        (c.collapsed, "faces without area dropped"),
        (c.repeated, "doubled faces dropped"),
        (c.flipped, "faces turned round"),
        (
            c.crowded_edges,
            "edges with more than two faces taken apart",
        ),
        (c.small_pieces, "small pieces dropped"),
        (
            out.kept,
            "pieces too thin for faces of this size kept as they were",
        ),
    ];
    let cleaned: Vec<String> = (cleaned.iter().filter(|(n, _)| *n > 0))
        .map(|(n, what)| format!("{n} {what}"))
        .collect();
    if !cleaned.is_empty() {
        text += &format!("; {}", cleaned.join(", "));
    }
    text
}

struct Done {
    value: HostValue,
    files: [PathBuf; 2],
    faces: usize,
    vertices: usize,
    report: String,
    colourless: bool,
}

/// Where the two files go: beside each other under one name.
enum Files {
    /// `<stem>_NNNNN` in a folder, the first number neither file has.
    Numbered(PathBuf, String),
    /// This path with the extension of each.
    At(PathBuf),
}

impl Files {
    fn write(self, glb: &[u8], obj: &[u8]) -> std::io::Result<[PathBuf; 2]> {
        let both = |stem: &Path| ["glb", "obj"].map(|ext| stem.with_added_extension(ext));
        let files = match self {
            Self::At(stem) => {
                std::fs::create_dir_all(stem.parent().unwrap_or(Path::new(".")))?;
                both(&stem)
            }
            Self::Numbered(dir, stem) => {
                let mut n = 1;
                loop {
                    let files = both(&dir.join(format!("{stem}_{n:05}")));
                    n += 1;
                    if files[1].exists() {
                        continue;
                    }
                    // Made at once, so that nobody else takes the name.
                    match std::fs::File::create_new(&files[0]) {
                        Ok(_) => break files,
                        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                        Err(e) => return Err(e),
                    }
                }
            }
        };
        std::fs::write(&files[0], glb)?;
        std::fs::write(&files[1], obj)?;
        Ok(files)
    }
}

/// The folder and the plain file name of a prefix such as `robots/red`: nothing in it leads out of `dir`.
fn safe_prefix(dir: &Path, prefix: &str) -> (PathBuf, String) {
    let plain = |c: char| {
        if c.is_control() || "<>:\"|?*".contains(c) {
            '_'
        } else {
            c
        }
    };
    let mut parts: Vec<String> = (prefix.split(['/', '\\']))
        .map(|p| {
            p.chars()
                .map(plain)
                .collect::<String>()
                .trim_matches([' ', '.'])
                .to_owned()
        })
        .filter(|p| !p.is_empty())
        .collect();
    let stem = parts.pop().unwrap_or_else(|| "remesh".into());
    (dir.join(parts.iter().collect::<PathBuf>()), stem)
}

pub(crate) async fn run(
    inst: &Arc<Instance>,
    n: &PlanNode,
    inputs: BTreeMap<PortName, Value>,
    path: &str,
    ident: Ident,
) -> Result<Outs, Fail> {
    let job = inst.job.clone();
    let invalid = |m: String| Fail::error(path, "invalid_input", m);
    let (settings, carry) = settings(&inputs).map_err(invalid)?;
    let given = |name: &str| {
        let v = inputs.get(&PortName::new(name))?;
        (!matches!(v.as_const(), Some(ConstValue::Null))).then(|| v.clone())
    };
    let host = match given("mesh") {
        Some(v) => Some(pick::host_value(inst, &v, path, "the mesh", WRONG).await?),
        None => None,
    };
    let file = given("file").map(|v| rust::host_file(v, job.input_dir.as_deref()));
    let file = match file.as_ref().and_then(Value::as_const) {
        Some(ConstValue::File(f)) => Some(f.path.clone()),
        _ => None,
    };
    let save = !matches!(
        given("save").as_ref().and_then(Value::as_const),
        Some(ConstValue::Bool(false))
    );
    let files = if save {
        let dir = job.save_folder(n, &inputs).map_err(invalid)?;
        let prefix = match given("filename_prefix").as_ref().and_then(Value::as_const) {
            Some(ConstValue::String(s)) => s.clone(),
            _ => String::new(),
        };
        let (dir, stem) = safe_prefix(&dir, &prefix);
        graft_types::folder::ready(&dir).map_err(invalid)?;
        Files::Numbered(dir, stem)
    } else {
        Files::At(
            job.temp_dir()
                .join(format!("remesh-{}", pick::file_name(path))),
        )
    };
    let (job2, path2) = (job.clone(), path.to_owned());
    let work = move || -> Result<Done, Stop> {
        let failed =
            |e: std::io::Error| Stop::Invalid(format!("the new mesh could not be saved: {e}"));
        let shown = Mutex::new((u32::MAX, String::new()));
        let progress = |share: f32, activity: &str| {
            let step = (share * 100.0) as u32;
            let mut last = crate::lock(&shown);
            if (last.0, last.1.as_str()) != (step, activity) {
                *last = (step, activity.to_owned());
                let (total, activity) = (100, activity.to_owned());
                job2.set_node(
                    &path2,
                    NodeRunState::Running {
                        step,
                        total,
                        activity,
                    },
                );
            }
        };
        progress(0.0, "reading");
        let source = match (&host, &file) {
            (Some(h), _) => h
                .bundle()
                .ok_or_else(|| WRONG.to_owned())
                .and_then(from_bundle),
            (None, Some(f)) => from_file(Path::new(f)),
            (None, None) => Err(WRONG.to_owned()),
        }
        .map_err(Stop::Invalid)?;
        let vertices: Vec<V3> = source.mesh.positions.iter().map(|&p| p.into()).collect();
        let watch = Watch {
            cancelled: &|| job2.state.cancel.is_set(),
            progress: &progress,
        };
        let mut out = graft_mesh::remesh(&vertices, &source.mesh.triangles, &settings, &watch)?;
        let colourless = carry && !graft_mesh::remesh::carry_colours(&source.mesh, &mut out.mesh);
        if job2.state.cancel.is_set() {
            return Err(Stop::Cancelled);
        }
        let value = to_value(&out.mesh, &source);
        let report = report(&source, &out);
        let mut mesh = out.mesh;
        if source.z_up {
            for v in &mut mesh.vertices {
                *v = V3(v.0, v.2, -v.1);
            }
        }
        let saved = files.write(
            &write::glb(&mesh, &source.name),
            write::obj(&mesh, &source.name).as_bytes(),
        );
        let files = saved.map_err(failed)?;
        Ok(Done {
            value,
            files,
            faces: mesh.faces.len(),
            vertices: mesh.vertices.len(),
            report,
            colourless,
        })
    };
    let done = tokio::task::spawn_blocking(move || graft_mesh::on_most_cores(work))
        .await
        .map_err(|e| Fail::error(path, "internal", format!("Remesh panicked: {e}")))?
        .map_err(|stop| match stop {
            Stop::Cancelled => Fail::Cancelled,
            Stop::Invalid(m) => invalid(m),
        })?;
    job.log("info", path, done.report);
    if done.colourless {
        job.warn(
            path,
            "Carry colours: the mesh has no colours to carry".into(),
        );
    }
    let file = |p: &Path| {
        Val::Const(ConstValue::File(FileRef {
            path: p.to_string_lossy().into_owned(),
            sha256: None,
        }))
    };
    let outs = [
        ("mesh", Val::Host(Arc::new(done.value))),
        ("glb", file(&done.files[0])),
        ("obj", file(&done.files[1])),
        (
            "vertices",
            Val::Const(ConstValue::Int(done.vertices as i64)),
        ),
        ("faces", Val::Const(ConstValue::Int(done.faces as i64))),
    ];
    let value = |(name, v)| {
        (
            PortName::new(name),
            Value {
                v,
                id: sub_ident(&ident, name, 0),
            },
        )
    };
    Ok(outs.into_iter().map(value).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A red plate of 8 by 8 squares, lying in x and y with z up, as a worker sends it.
    fn plate() -> TensorBundle {
        let at = |i: usize, j: usize| (i * 9 + j) as i32;
        let (mut points, mut faces) = (Vec::new(), Vec::new());
        for (i, j) in (0..9).flat_map(|i| (0..9).map(move |j| (i, j))) {
            points.extend([i as f32, j as f32, 0.0]);
            if i < 8 && j < 8 {
                faces.extend([at(i, j), at(i + 1, j), at(i + 1, j + 1)]);
                faces.extend([at(i, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
        let tensor = |name: &str, dtype: &str, shape: [u64; 2], data: Vec<u8>| HostTensor {
            name: name.into(),
            dtype: dtype.into(),
            shape: shape.into(),
            data,
        };
        TensorBundle {
            tensors: vec![
                tensor(
                    "vertices",
                    "F32",
                    [81, 3],
                    points.iter().flat_map(|x: &f32| x.to_le_bytes()).collect(),
                ),
                tensor(
                    "faces",
                    "I32",
                    [128, 3],
                    faces.iter().flat_map(|x| x.to_le_bytes()).collect(),
                ),
            ],
            meta: json!({"format": 1, "value": "opaque", "kind": KIND, "bundle": {
                "material": {"base_color_factor": [1.0, 0.0, 0.0, 1.0], "metallic_factor": 0.5}, "up": "z", "name": "plate"}}),
        }
    }

    #[test]
    fn a_mesh_value_goes_in_and_comes_out_with_its_quads() {
        let source = from_bundle(&plate()).unwrap();
        assert!(source.z_up && source.mesh.has_own_colours());
        let points: Vec<V3> = source.mesh.positions.iter().map(|&p| p.into()).collect();
        let settings = Settings {
            target: Target::Faces(64),
            align_to_boundaries: true,
            deterministic: true,
            ..Settings::default()
        };
        let watch = Watch {
            cancelled: &|| false,
            progress: &|_, _| {},
        };
        let mut out =
            graft_mesh::remesh(&points, &source.mesh.triangles, &settings, &watch).unwrap();
        assert!(graft_mesh::remesh::carry_colours(
            &source.mesh,
            &mut out.mesh
        ));
        let value = to_value(&out.mesh, &source);
        let bundle = value.bundle().unwrap();
        let shape = |name: &str| {
            bundle
                .tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap()
                .shape
                .clone()
        };
        let (v, f) = (out.mesh.vertices.len() as u64, out.mesh.faces.len() as u64);
        assert_eq!(out.mesh.with_corners(4) as u64, f);
        assert_eq!(
            (shape("vertices"), shape("colors")),
            (vec![v, 3], vec![v, 4])
        );
        assert_eq!(
            (shape("faces"), shape("polygons")),
            (vec![2 * f, 3], vec![2 * f])
        );
        assert_eq!(
            bundle.meta["bundle"],
            json!({"material": {"metallic_factor": 0.5}, "up": "z", "name": "plate"})
        );
        // What came out goes in again, its colours now on the vertices.
        let again = from_bundle(bundle).unwrap();
        assert_eq!(again.mesh.colors[0], [1.0, 0.0, 0.0, 1.0]);
        assert!(
            report(&source, &out).contains("81 vertices and 128 triangles in 1 piece remeshed to")
        );
    }

    #[test]
    fn files_get_a_free_number_inside_the_folder() {
        let dir = std::env::temp_dir().join(format!("graft-remesh-files-{}", std::process::id()));
        let at = |prefix: &str| safe_prefix(&dir, prefix);
        assert_eq!(at("robots/red"), (dir.join("robots"), "red".into()));
        assert_eq!(at("../../a:b"), (dir.clone(), "a_b".into()));
        assert_eq!(at(" / "), (dir.clone(), "remesh".into()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("red_00002.obj"), "mine").unwrap();
        let save = || {
            Files::Numbered(dir.clone(), "red".into())
                .write(b"g", b"o")
                .unwrap()
        };
        assert_eq!(
            save(),
            ["glb", "obj"].map(|x| dir.join(format!("red_00001.{x}")))
        );
        assert_eq!(save()[0], dir.join("red_00003.glb"));
        assert_eq!(std::fs::read(dir.join("red_00002.obj")).unwrap(), b"mine");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_broken_value_is_refused() {
        let refused = |change: &dyn Fn(&mut TensorBundle)| {
            let mut b = plate();
            change(&mut b);
            from_bundle(&b).err().unwrap()
        };
        assert_eq!(refused(&|b| b.tensors.clear()), WRONG);
        assert!(refused(&|b| b.tensors[0].dtype = "F16".into()).contains("F16"));
        assert!(refused(&|b| b.tensors[1].data[0] = 200).contains("a vertex it does not have"));
    }
}
