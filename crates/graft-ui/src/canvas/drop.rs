//! The canvas drop hook (C0-ui, SM21; lane UIQ fills it): files dropped on the window reach the canvas
//! before the outputs panel. Images dropped on the canvas become Load Image nodes at the drop point
//! (the file copied into the inputs folder); an image carrying A1111 / Forge / Civitai settings opens
//! them as a new workflow, and so does a ComfyUI image (its workflow converted). A clip, a sound, an SVG drawing, a splat,
//! a material or a text becomes the node that loads it. Files the canvas does not take, and drops outside it, go on to the
//! outputs panel.

use gpui_kit::*;
use graft_graph::{EditOp, Input, Transaction};
use graft_types::{NodeTypeRef, PortName};
use std::path::{Path, PathBuf};

use super::view::CanvasView;
use crate::import::{self, Found};
use crate::viewer::{item::mime_for, route::MediaKind};

/// The node that loads a file of this kind, by its input `file`.
fn loader_of(path: &Path) -> Option<&'static str> {
    match MediaKind::for_mime(mime_for(path)) {
        MediaKind::Video => Some("LoadVideoClip"),
        MediaKind::Audio => Some("LoadAudioClip"),
        MediaKind::Svg => Some("LoadSVG"),
        MediaKind::Splat => Some("LoadSplat"),
        MediaKind::Material => Some("LoadMaterial"),
        MediaKind::Text => Some("LoadText"),
        _ => None,
    }
}

impl CanvasView {
    /// Take the dropped 'paths' the canvas handles (at 'at', window coordinates) and return the others.
    pub fn drop_files(
        &mut self,
        paths: Vec<PathBuf>,
        at: Point<Pixels>,
        cx: &mut Context<Self>,
    ) -> Vec<PathBuf> {
        if !self.shared.bounds.get().is_some_and(|b| b.contains(&at)) {
            return paths;
        }
        let (images, rest): (Vec<PathBuf>, Vec<PathBuf>) =
            paths.into_iter().partition(|p| import::is_image_path(p));
        self.take_images(images, at, cx);
        let (media, rest): (Vec<PathBuf>, Vec<PathBuf>) = rest.into_iter().partition(|p| loader_of(p).is_some());
        let media: Vec<_> = media.into_iter().filter_map(|p| loader_of(&p).map(|node| (p, node))).collect();
        if !media.is_empty() {
            self.add_loaders(&media, at, cx);
        }
        if let Some(first) = rest.first() {
            self.notice(format!("No node loads {}: it is open in Outputs.", import::file_label(first)));
        }
        rest
    }

    /// Images from a drop or the clipboard: settings images open as workflows, the rest become Load
    /// Image nodes around 'at'.
    pub(super) fn take_images(
        &mut self,
        paths: Vec<PathBuf>,
        at: Point<Pixels>,
        cx: &mut Context<Self>,
    ) {
        let mut loads = Vec::new();
        for path in paths {
            match import::inspect_file(&path) {
                Found::Settings(p) => self.open_settings(&p, &import::file_label(&path), cx),
                Found::Comfy(doc) => self.open_comfy(&doc, &import::file_label(&path), cx),
                Found::Graft | Found::Plain => loads.push(path),
            }
        }
        if !loads.is_empty() {
            self.add_load_images(&loads, at, cx);
        }
        cx.notify();
    }

    /// File > Import Workflow from PNG with a PNG that has no Graft graph (seam in docops): its
    /// A1111 / Forge / Civitai settings, else what it is.
    pub fn import_image_settings(&mut self, path: &Path, cx: &mut Context<Self>) {
        let label = import::file_label(path);
        match import::inspect_file(path) {
            Found::Settings(p) => self.open_settings(&p, &label, cx),
            Found::Comfy(doc) => self.open_comfy(&doc, &label, cx),
            Found::Graft | Found::Plain => self.notice(format!(
                "{label} carries no Graft workflow and no generation settings."
            )),
        }
        cx.notify();
    }

    /// Imported settings as a new workflow tab, with what was not carried over in the notice.
    pub(super) fn open_settings(
        &mut self,
        p: &import::a1111::Params,
        source: &str,
        cx: &mut Context<Self>,
    ) {
        self.import_settings_as(p, source, None, cx);
    }

    /// [`Self::open_settings`]; 'lead' (a ComfyUI file) starts the notice instead of "Opened the settings of".
    fn import_settings_as(
        &mut self,
        p: &import::a1111::Params,
        source: &str,
        lead: Option<String>,
        cx: &mut Context<Self>,
    ) {
        let models = self.engine.as_ref().map(|e| e.models());
        let catalog = self.editor.catalog().clone();
        match import::import_settings(p, source, &catalog, models.as_deref()) {
            Ok(imported) => {
                self.open_workflow(stack_by_height(imported.doc, &catalog), None, cx);
                let mut msg = match lead {
                    Some(lead) => format!("{lead} opened as a new {} workflow.", imported.family),
                    None => format!(
                        "Opened the {} settings of {source} as a new workflow.",
                        imported.family
                    ),
                };
                for n in imported.notes.iter().take(2) {
                    msg.push(' ');
                    msg.push_str(n);
                }
                if imported.notes.len() > 2 {
                    msg.push_str(" More in the workflow's description.");
                }
                self.notice(msg);
            }
            Err(e) => self.notice(format!("Could not import the settings of {source}: {e}.")),
        }
    }

    /// A ComfyUI workflow converted into a new workflow tab; the notice says how much was carried
    /// over (the note at the top of the graph lists the rest).
    pub(super) fn open_comfy(
        &mut self,
        doc: &import::comfy::ComfyDoc,
        source: &str,
        cx: &mut Context<Self>,
    ) {
        let models = self.engine.as_ref().map(|e| e.models());
        let catalog = self.editor.catalog().clone();
        match import::import_comfy(doc, source, &catalog, models.as_deref()) {
            Ok(imported) => {
                self.open_workflow(imported.doc, None, cx);
                let mut msg = format!(
                    "Opened the ComfyUI workflow of {source}: {} of {} nodes converted.",
                    imported.converted, imported.total
                );
                if let Some(first) = imported.report.first() {
                    msg.push(' ');
                    msg.push_str(first);
                    msg.push_str(
                        " The note at the top of the workflow lists what was not carried over.",
                    );
                }
                self.notice(msg);
            }
            Err(e) => self.notice(format!(
                "Could not convert the ComfyUI workflow of {source}: {e}."
            )),
        }
    }

    /// File > Open and dropped .json files (seam in canvas/workflows.rs): 'true' when 'path' is a
    /// ComfyUI workflow, which is then converted and opened.
    pub fn open_comfy_file(&mut self, path: &Path, cx: &mut Context<Self>) -> bool {
        let Some(doc) = import::comfy::recognise_file(path) else {
            return false;
        };
        self.open_comfy(&doc, &import::file_label(path), cx);
        true
    }

    /// The inputs folder new image files are copied into.
    pub(super) fn inputs_dir(&self) -> PathBuf {
        let data = self.engine.as_ref().map_or_else(
            || crate::layout_store::resolve_data_dir(None),
            |e| e.config.data_dir.clone(),
        );
        data.join("inputs")
    }

    /// One Load Image node per file, stacked from 'at', in one undo step.
    pub(super) fn add_load_images(
        &mut self,
        paths: &[PathBuf],
        at: Point<Pixels>,
        cx: &mut Context<Self>,
    ) {
        let files: Vec<_> = paths.iter().map(|p| (p.clone(), "LoadImage")).collect();
        self.add_loaders(&files, at, cx);
    }

    /// The node named beside each file with that file in it, stacked from 'at', in one undo step. A picture is copied into
    /// the inputs folder; clips, splats and the like, which can be very large, are read where they are.
    fn add_loaders(&mut self, files: &[(PathBuf, &'static str)], at: Point<Pixels>, cx: &mut Context<Self>) {
        let dir = self.inputs_dir();
        let origin = self.graph_point(at);
        let mut ops = Vec::new();
        let mut failed = Vec::new();
        let mut added = Vec::new();
        for (path, node) in files {
            let name = import::file_label(path);
            let known = self.editor.catalog().entries().iter().find(|e| {
                let own = matches!(&e.ty, NodeTypeRef::Plugin { plugin, .. } if plugin.as_str() == "graft.core");
                e.spec.id == *node && (own || *node != "LoadImage")
            });
            let Some((ty, title)) = known.map(|e| (e.ty.clone(), e.spec.title.clone())) else {
                self.notice(format!("{name} needs the node {node}, which is not installed"));
                continue;
            };
            let file = if *node == "LoadImage" { copy_into(path, &dir) } else { graft_types::fs_util::canonicalize(path) };
            let file = match file {
                Ok(f) => f,
                Err(e) => {
                    failed.push(format!("{name}: {e}"));
                    continue;
                }
            };
            let mut inputs = std::collections::BTreeMap::new();
            inputs.insert(
                PortName::new("file"),
                Input::Const {
                    value: serde_json::json!({ "path": file.to_string_lossy() }),
                },
            );
            let step = 40.0 * added.len() as f32;
            ops.push(EditOp::AddNode {
                scope: self.editor.scope().clone(),
                id: None,
                ty,
                inputs,
                pos: Some([origin.x + step, origin.y + step]),
                title: None,
                props: Default::default(),
            });
            added.push(title);
        }
        if let Some(first) = added.first() {
            let label = match added.len() {
                1 => format!("Add {first}"),
                n if added.iter().all(|t| t == first) => format!("Add {n} {first} nodes"),
                n => format!("Add {n} nodes"),
            };
            self.end_coalescing();
            self.transact(
                Transaction {
                    ops,
                    label: Some(label),
                    coalesce: None,
                },
                cx,
            );
        }
        if !failed.is_empty() {
            self.notice(format!("Could not add {}", failed.join("; ")));
        }
    }
}

/// Room between two cards of a column of an imported graph (graph units).
const STACK_GAP: f32 = 40.0;

/// An imported graph with each column (the nodes at one x) stacked by the heights the canvas draws its cards at,
/// [`STACK_GAP`] apart, so a tall card (a long prompt, a LoRA loader) never runs into the one below it.
fn stack_by_height(
    doc: graft_graph::GraphDoc,
    catalog: &std::sync::Arc<crate::editor::Catalog>,
) -> graft_graph::GraphDoc {
    let editor = crate::editor::Editor::new(doc, catalog.clone());
    let graph = super::project::project(&editor, &Default::default(), &Default::default(), &[]);
    let mut doc = (*editor.doc()).clone();
    let Some(layout) = doc.layout.0.get_mut("root") else {
        return doc;
    };
    let mut columns: std::collections::BTreeMap<i64, Vec<(f32, f32, &str)>> = Default::default();
    for n in &graph.nodes {
        columns.entry(n.pos.x.round() as i64).or_default().push((
            n.pos.y,
            super::geometry::node_height(n),
            n.id.as_ref(),
        ));
    }
    for column in columns.values_mut() {
        column.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut bottom = f32::NEG_INFINITY;
        for (y, height, id) in column.iter() {
            let top = y.max(bottom + STACK_GAP);
            if let Some(l) = layout.nodes.get_mut(&graft_types::NodeId::new(*id)) {
                l.pos[1] = top;
            }
            bottom = top + height;
        }
    }
    doc
}

/// 'src' copied into 'dir' (kept where it is when it already lies there); a different file of the
/// same name gets "-2", "-3", ... and the same bytes are reused.
pub(super) fn copy_into(src: &Path, dir: &Path) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let dir = std::fs::canonicalize(dir)?;
    let src_abs = std::fs::canonicalize(src)?;
    if src_abs.parent() == Some(dir.as_path()) {
        return Ok(src_abs);
    }
    let name = src
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "image".into());
    let (base, ext) = match name.rsplit_once('.') {
        Some((b, e)) => (b.to_owned(), format!(".{e}")),
        None => (name.clone(), String::new()),
    };
    let len = std::fs::metadata(&src_abs)?.len();
    for n in 1.. {
        let candidate = if n == 1 {
            dir.join(&name)
        } else {
            dir.join(format!("{base}-{n}{ext}"))
        };
        match std::fs::metadata(&candidate) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                std::fs::copy(&src_abs, &candidate)?;
                return Ok(candidate);
            }
            Ok(m) if m.len() == len && std::fs::read(&candidate)? == std::fs::read(&src_abs)? => {
                return Ok(candidate);
            }
            Ok(_) => {}
            Err(e) => return Err(e),
        }
    }
    unreachable!("an unused name is always found")
}

/// Bytes written into 'dir' as a new file "<stem>-<n>.<ext>".
pub(super) fn write_new(
    bytes: &[u8],
    dir: &Path,
    stem: &str,
    ext: &str,
) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let dir = std::fs::canonicalize(dir)?;
    for n in 1.. {
        let candidate = dir.join(format!("{stem}-{n}.{ext}"));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(mut f) => {
                std::io::Write::write_all(&mut f, bytes)?;
                return Ok(candidate);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
    unreachable!("an unused name is always found")
}

#[cfg(test)]
mod tests {
    use super::super::controls::WidgetSet;
    use super::super::untouched_tests::{Dir, frames, open};
    use gpui_kit::TestAppContext;
    use serde_json::json;

    /// Clips, sounds and drawings dropped on the canvas become the nodes that load them, in one step to undo and read
    /// where they are; what no node loads is said and goes on to Outputs.
    #[gpui_kit::test]
    fn dropped_media_become_their_loaders(cx: &mut TestAppContext) {
        let dir = Dir::new("drop-media");
        let doc = json!({
            "format": "graft.graph", "version": 1, "id": "0190a000-0000-7000-8000-000000000003", "meta": {"title": "Drop"},
            "nodes": {}, "layout": {"root": {"nodes": {}}}
        });
        let graph = dir.write("drop.graft", &doc);
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/plugins/graft-media/graft-plugin.json");
        let files = ["clip.mp4", "tone.wav", "mark.svg", "note.txt", "cup.glb"].map(|name| dir.write(name, &json!({})));
        let (canvas, cx) = open(graph, manifest, WidgetSet::Rem, cx);
        frames(&canvas, cx);
        let rest = canvas.update(cx, |v, cx| {
            let at = v.shared.bounds.get().unwrap().center();
            v.drop_files(files.to_vec(), at, cx)
        });
        assert_eq!(rest, files[4..], "a model goes on to Outputs");
        canvas.read_with(cx, |v, _| {
            let notice = v.notice.as_ref().map(|n| n.to_string()).unwrap_or_default();
            assert!(notice.contains("No node loads cup.glb"), "{notice}");
            let doc = serde_json::to_value(&*v.editor.doc()).unwrap();
            let mut nodes: Vec<(String, String)> = doc["nodes"]
                .as_object()
                .unwrap()
                .values()
                .map(|n| (n["type"].as_str().unwrap().rsplit('/').next().unwrap().to_owned(), n["inputs"]["file"]["value"]["path"].as_str().unwrap().to_owned()))
                .collect();
            nodes.sort();
            let real = |i: usize| graft_types::fs_util::canonicalize(&files[i]).unwrap().to_string_lossy().into_owned();
            assert_eq!(nodes, [("LoadAudioClip".to_owned(), real(1)), ("LoadSVG".to_owned(), real(2)), ("LoadText".to_owned(), real(3)), ("LoadVideoClip".to_owned(), real(0))]);
        });
    }
}
