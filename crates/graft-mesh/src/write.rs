//! Writers that keep polygon faces: OBJ (a face line per polygon) and GLB (triangles for every viewer, with
//! glTF's `FB_ngon_encoding`, by which Blender and Graft's own viewer put the polygons together again).

use crate::remesh::PolyMesh;
use crate::vec::V3;
use serde_json::json;
use std::fmt::Write;

/// Linear 0..1 to sRGB-encoded.
fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * libm::powf(c, 1.0 / 2.4) - 0.055
    }
}

/// The mesh as OBJ text; vertex colours as `v x y z r g b` in sRGB.
pub fn obj(mesh: &PolyMesh, name: &str) -> String {
    let mut out = String::with_capacity(mesh.vertices.len() * 40 + mesh.faces.len() * 28);
    let _ = writeln!(
        out,
        "# Graft: {} vertices, {} faces\no {name}",
        mesh.vertices.len(),
        mesh.faces.len()
    );
    for (i, V3(x, y, z)) in mesh.vertices.iter().enumerate() {
        let _ = write!(out, "v {x} {y} {z}");
        if let Some(c) = mesh.colors.get(i) {
            let [r, g, b] = [0, 1, 2].map(|k| linear_to_srgb(c[k]));
            let _ = write!(out, " {r:.4} {g:.4} {b:.4}");
        }
        out.push('\n');
    }
    for f in mesh.faces.iter() {
        out.push('f');
        for i in f {
            let _ = write!(out, " {}", i + 1);
        }
        out.push('\n');
    }
    out
}

/// The mesh as a GLB, without normals (viewers shade it flat or smooth as they like).
pub fn glb(mesh: &PolyMesh, name: &str) -> Vec<u8> {
    let (triangles, _) = mesh.triangles();
    let count = mesh.vertices.len();
    let mut bin: Vec<u8> = Vec::with_capacity(count * 28 + triangles.len() * 12);
    let zero = mesh.vertices.first().copied().unwrap_or_default();
    let (lo, hi) = mesh
        .vertices
        .iter()
        .fold((zero, zero), |(l, h), &p| (l.min(p), h.max(p)));
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut attributes = json!({"POSITION": 0});
    let view = |bin: &Vec<u8>, from: usize, target: u32| json!({"buffer": 0, "byteOffset": from, "byteLength": bin.len() - from, "target": target});
    bin.extend(
        mesh.vertices
            .iter()
            .flat_map(|p| p.array())
            .flat_map(f32::to_le_bytes),
    );
    views.push(view(&bin, 0, 34962));
    accessors.push(
        json!({"bufferView": 0, "componentType": 5126, "count": count, "type": "VEC3",
        "min": lo.array(), "max": hi.array()}),
    );
    if !mesh.colors.is_empty() {
        let from = bin.len();
        bin.extend(mesh.colors.iter().flatten().flat_map(|c| c.to_le_bytes()));
        attributes["COLOR_0"] = json!(accessors.len());
        accessors.push(json!({"bufferView": views.len(), "componentType": 5126, "count": count, "type": "VEC4"}));
        views.push(view(&bin, from, 34962));
    }
    let from = bin.len();
    bin.extend(triangles.iter().flatten().flat_map(|i| i.to_le_bytes()));
    let indices = accessors.len();
    accessors.push(json!({"bufferView": views.len(), "componentType": 5125, "count": triangles.len() * 3, "type": "SCALAR"}));
    views.push(view(&bin, from, 34963));
    let polygons = triangles.len() != mesh.faces.len();
    let mut primitive =
        json!({"attributes": attributes, "indices": indices, "material": 0, "mode": 4});
    if polygons {
        primitive["extensions"] = json!({"FB_ngon_encoding": {}});
    }
    let mut doc = json!({
        "asset": {"version": "2.0", "generator": "Graft"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": [primitive]}],
        "materials": [{"name": format!("{name}_material"), "doubleSided": true, "pbrMetallicRoughness":
            {"baseColorFactor": if mesh.colors.is_empty() { [0.8, 0.8, 0.8, 1.0] } else { [1.0; 4] },
             "metallicFactor": 0.0, "roughnessFactor": 1.0}}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": bin.len()}],
    });
    if polygons {
        doc["extensionsUsed"] = json!(["FB_ngon_encoding"]);
    }
    let mut text = doc.to_string().into_bytes();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut out = Vec::with_capacity(28 + text.len() + bin.len());
    out.extend(b"glTF");
    for n in [2, 28 + text.len() + bin.len(), text.len(), 0x4E4F_534A] {
        out.extend((n as u32).to_le_bytes());
    }
    out.extend(text);
    for n in [bin.len(), 0x004E_4942] {
        out.extend((n as u32).to_le_bytes());
    }
    out.extend(bin);
    out
}
