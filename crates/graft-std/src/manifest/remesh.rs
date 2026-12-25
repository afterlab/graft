//! The Remesh node: a mesh into quads or triangles after Instant Meshes, run by the engine itself (it reads the mesh from
//! its worker, or a file without any worker).

use super::{input, node, output, with};
use serde_json::{Value, json};

pub const REMESH: &str = "std.remesh";

pub(super) fn nodes() -> Vec<Value> {
    let mut remesh = node(
        "Remesh",
        "Remesh (Instant Meshes)",
        "3d/mesh",
        "Makes a new mesh of even quads or triangles that follow the shape of the old one. Meshes made by models work as they \
         are: doubled vertices are welded, broken faces dropped, and every separate piece is remeshed. Wire a mesh, or pick a GLB, glTF, \
         OBJ or PLY file. The new mesh has no UVs or textures; Carry colours puts the old colours on its vertices. Runs on the \
         processor.",
        REMESH,
        vec![
            with(
                input("mesh", "Opaque<graft.mesh3d.mesh>"),
                json!({"optional": true, "link_only": true, "description": "The mesh to remesh; it goes before the file."}),
            ),
            with(
                input("file", "File<model/*>"),
                json!({
                    "optional": true,
                    "widget": {"file": {"extensions": [".glb", ".gltf", ".obj", ".ply"]}},
                    "description": "A GLB, glTF, OBJ or PLY file, when no mesh is wired in."
                }),
            ),
            with(
                input("output", "String"),
                json!({
                    "default": "quads",
                    "constraints": {"choices": ["quads", "quad-dominant", "triangles"]},
                    "label": "Faces",
                    "description": "quads: nothing but quads. quad-dominant: quads with a few triangles and pentagons, closer to even squares. triangles: even triangles."
                }),
            ),
            with(
                input("target", "String"),
                json!({
                    "default": "vertices",
                    "constraints": {"choices": ["vertices", "faces", "edge length"]},
                    "label": "Size by",
                    "description": "What sets how fine the mesh is: Count as vertices or as faces, or Edge length."
                }),
            ),
            with(
                input("count", "Int"),
                json!({
                    "default": 0, "constraints": {"min": 0, "max": 4_000_000}, "widget": {"number": {}},
                    "description": "About how many vertices or faces to make. 0: a sixteenth of the vertices the mesh has now."
                }),
            ),
            with(
                input("edge_length", "Float"),
                json!({
                    "default": 0.0, "constraints": {"min": 0.0, "max": 1e6, "step": 0.001}, "widget": {"number": {}},
                    "description": "The length of an edge in the mesh's own units, when Size by is edge length."
                }),
            ),
            with(
                input("crease_angle", "Float"),
                json!({
                    "default": 0.0, "constraints": {"min": 0.0, "max": 180.0, "step": 1.0}, "widget": {"number": {}},
                    "description": "Edges that turn by more than this many degrees stay sharp; 30 suits hard surfaces. 0: off."
                }),
            ),
            with(
                input("align_to_boundaries", "Bool"),
                json!({"default": false, "description": "On an open mesh, the faces run along its open edges."}),
            ),
            with(
                input("carry_colours", "Bool"),
                json!({
                    "default": false,
                    "description": "Colours the new vertices with the base colour of the old mesh's texture, vertex colours or material."
                }),
            ),
            with(
                input("save", "Bool"),
                json!({
                    "default": true,
                    "description": "Save the new mesh as a GLB and an OBJ in the output folder. Off: both are kept for this session only."
                }),
            ),
            with(
                input("filename_prefix", "String"),
                json!({"default": "remesh", "description": "May name sub-folders (a/b/name); only plain names are used."}),
            ),
            with(
                input("folder", "String"),
                json!({
                    "default": "", "widget": {"folder": {}}, "advanced": true,
                    "description": "Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. Files that are there are never replaced."
                }),
            ),
            with(
                input("smoothness", "String"),
                json!({
                    "default": "extrinsic", "constraints": {"choices": ["extrinsic", "intrinsic"]}, "advanced": true,
                    "description": "extrinsic: the faces line up with the shape's features. intrinsic: they only follow the surface, more evenly."
                }),
            ),
            with(
                input("smooth_iterations", "Int"),
                json!({
                    "default": 2, "constraints": {"min": 0, "max": 100}, "widget": {"number": {}}, "advanced": true,
                    "label": "Smoothing steps",
                    "description": "How often the vertices are evened out and put back on the old surface."
                }),
            ),
            with(
                input("min_part_area", "Float"),
                json!({
                    "default": 0.00001, "constraints": {"min": 0.0, "max": 0.5, "step": 0.00001}, "widget": {"number": {}}, "advanced": true,
                    "label": "Smallest piece",
                    "description": "Loose pieces with a smaller area are dropped, as a share of the squared bounding-box diagonal; 0 = keep all."
                }),
            ),
            with(
                input("deterministic", "Bool"),
                json!({
                    "default": false, "advanced": true,
                    "description": "The same mesh on every run and every computer; a little slower."
                }),
            ),
            with(
                input("seed", "Int"),
                json!({
                    "default": 0, "constraints": {"min": 0}, "widget": {"number": {}}, "advanced": true,
                    "description": "Another number gives another layout of the faces."
                }),
            ),
        ],
        vec![
            with(
                output("mesh", "Opaque<graft.mesh3d.mesh>"),
                json!({"description": "The new mesh, for the other 3D nodes; Save mesh keeps its quads."}),
            ),
            with(
                output("glb", "File<model/gltf-binary>"),
                json!({"label": "GLB", "description": "The new mesh to look at."}),
            ),
            with(
                output("obj", "File<model/obj>"),
                json!({"label": "OBJ", "description": "The same with quads as quads, for modelling programs."}),
            ),
            output("vertices", "Int"),
            output("faces", "Int"),
        ],
    );
    remesh["pure"] = json!(false);
    remesh["output_node"] = json!(true);
    remesh["require_any"] = json!([["mesh", "file"]]);
    vec![remesh]
}
