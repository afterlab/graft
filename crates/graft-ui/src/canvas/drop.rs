//! The canvas drop hook (C0-ui, SM21; lane UIQ fills it): files dropped on the window reach the canvas
//! before the outputs panel. Images dropped on the canvas become Load Image nodes at the drop point
//! (the file copied into the inputs folder); an image carrying A1111 / Forge / Civitai settings opens
//! them as a new workflow, and so does a ComfyUI image (its workflow converted). A clip, a sound, an SVG drawing, a splat,
//! a material or a text becomes the node that loads it. Files the canvas does not take, and drops outside it, go on to the
//! outputs panel.

use gpui_kit::*;
use graft_graph::{EditOp, Input, SpecSource as _, Transaction};
use graft_tokens as tk;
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
        if !images.is_empty() {
            self.take_images(images, at, cx);
        }
        let (media, rest): (Vec<PathBuf>, Vec<PathBuf>) = rest.into_iter().partition(|p| loader_of(p).is_some());
        let media: Vec<_> = media.into_iter().filter_map(|p| loader_of(&p).map(|node| (p, node))).collect();
        if !media.is_empty() {
            self.add_loaders(media, at, cx);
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
        let files = paths.into_iter().map(Incoming::Image).collect();
        self.take_in(files, self.graph_point(at), None, cx);
    }

    /// The node that loads `file`, left of the node of input `key` and wired into it. False when no node loads it or
    /// its output does not fit.
    pub(super) fn wire_file(&mut self, file: &Path, key: super::controls::Key, cx: &mut Context<Self>) -> bool {
        let picture = import::is_image_path(file);
        let Some(node) = loader_of(file).or(picture.then_some("LoadImage")) else { return false };
        let to = {
            let graph = self.shared.graph.borrow();
            let Some((card, row)) = graph.nodes.get(key.0 as usize).and_then(|n| Some((n, n.inputs.get(key.1 as usize)?))) else { return false };
            let versions = self.editor.catalog().versions(&graft_types::PluginName::new("graft.core"), node);
            let output = versions.last().zip(row.port.ty.as_ref()).and_then(|(spec, ty)| super::palette::producing(spec, ty));
            let Some(output) = output else { return false };
            let port = graft_types::InPortRef { node: graft_types::NodeId::new(card.id.as_ref()), port: PortName::new(row.port.name.as_ref()) };
            let beside = tk::size(tk::Size::NodeCardWidth) + tk::size(tk::Size::NodeColumnGap);
            (port, output, point(card.pos.x - beside, card.pos.y))
        };
        // Settings in the picture do not matter here: it is dropped to be used.
        self.take_in(vec![Incoming::Load(file.to_path_buf(), node)], to.2, Some((to.0, to.1)), cx);
        true
    }

    /// File > Import Workflow from PNG with a PNG that has no Graft graph (seam in docops): its
    /// A1111 / Forge / Civitai settings, else what it is.
    pub fn import_image_settings(&mut self, path: &Path, cx: &mut Context<Self>) {
        let label = import::file_label(path);
        match import::inspect_file(path) {
            Found::Settings(p) => self.open_settings(&p, &label, cx),
            Found::Comfy(doc) => self.open_comfy(&doc, &label, Some(path), cx),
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
        file: Option<&Path>,
        cx: &mut Context<Self>,
    ) {
        let models = self.engine.as_ref().map(|e| e.models());
        let catalog = self.editor.catalog().clone();
        match import::import_comfy(doc, source, &catalog, models.as_deref()) {
            Ok(imported) => {
                if let Some(file) = file {
                    self.flag_outside(&imported.doc, file);
                }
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
        self.open_comfy(&doc, &import::file_label(path), Some(path), cx);
        true
    }

    /// The inputs folder new image files are copied into.
    pub(super) fn inputs_dir(&self) -> PathBuf {
        #[cfg(test)]
        if let Some(dir) = &self.inputs_for_test {
            return dir.clone();
        }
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
        self.add_loaders(paths.iter().map(|p| (p.clone(), "LoadImage")).collect(), at, cx);
    }

    fn add_loaders(&mut self, files: Vec<(PathBuf, &'static str)>, at: Point<Pixels>, cx: &mut Context<Self>) {
        self.take_in(files.into_iter().map(|(path, node)| Incoming::Load(path, node)).collect(), self.graph_point(at), None, cx);
    }

    /// Reads and copies files in the background, however large they are and however slow their disk is, and adds their
    /// nodes, stacked from `at`, to the workflow they were dropped on.
    fn take_in(&mut self, files: Vec<Incoming>, origin: Point<f32>, wire: Wire, cx: &mut Context<Self>) {
        let (dir, count) = (self.inputs_dir(), files.len());
        let to = (self.editor.uid(), self.editor.scope().clone());
        let work = cx.background_executor().spawn(async move { files.into_iter().map(|f| read_in(f, &dir)).collect::<Vec<_>>() });
        self.incoming += 1;
        // Only a wait that can be noticed is told about.
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(tk::timing::BUSY_AFTER).await;
            this.update(cx, |v, cx| {
                if v.incoming > 0 {
                    v.notice(format!("Adding {}…", super::labels::plural(count, "file")));
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
        cx.spawn(async move |this, cx| {
            let read = work.await;
            this.update(cx, |v, cx| {
                v.incoming -= 1;
                v.place_loaders(read, origin, to, wire, cx);
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// The nodes of files that were read, in one undo step; pictures with settings open as workflows of their own.
    fn place_loaders(&mut self, read: Vec<Read>, origin: Point<f32>, to: (u64, graft_graph::Scope), wire: Wire, cx: &mut Context<Self>) {
        let mut ops = Vec::new();
        let (mut failed, mut added, mut opened) = (Vec::new(), Vec::new(), Vec::new());
        for file in read {
            let (name, node, file) = match file {
                Read::File { name, node, file } => (name, node, file),
                other => {
                    opened.push(other);
                    continue;
                }
            };
            let known = self.editor.catalog().entries().iter().find(|e| {
                let own = matches!(&e.ty, NodeTypeRef::Plugin { plugin, .. } if plugin.as_str() == "graft.core");
                e.spec.id == node && (own || node != "LoadImage")
            });
            let Some((ty, title)) = known.map(|e| (e.ty.clone(), e.spec.title.clone())) else {
                self.notice(format!("{name} needs the node {node}, which is not installed"));
                continue;
            };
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
            let doc = self.doc_of(to.0);
            let id = wire.as_ref().and(doc).map(|doc| doc.fresh_node_id(&to.1));
            ops.push(EditOp::AddNode {
                scope: to.1.clone(),
                id: id.clone(),
                ty,
                inputs,
                pos: Some([origin.x + step, origin.y + step]),
                title: None,
                props: Default::default(),
            });
            if let Some(((input, port), node)) = wire.clone().zip(id) {
                ops.push(EditOp::Connect { scope: to.1.clone(), from: graft_types::OutPortRef { node, port }, to: input });
            }
            added.push(title);
        }
        if let Some(first) = added.first() {
            let label = match added.len() {
                1 => format!("Add {first}"),
                n if added.iter().all(|t| t == first) => format!("Add {n} {first} nodes"),
                n => format!("Add {n} nodes"),
            };
            let tx = Transaction { ops, label: Some(label), coalesce: None };
            if self.editor.uid() == to.0 {
                self.end_coalescing();
                self.transact(tx, cx);
            } else {
                // Another workflow came to the front meanwhile: the nodes go where the files were dropped.
                match self.parked_editor(to.0).map(|editor| editor.apply(tx)) {
                    Some(Ok(_)) => {}
                    Some(Err(e)) => failed.push(e.to_string()),
                    None => failed.push("the files: their workflow is closed".into()),
                }
            }
        }
        for read in opened {
            match read {
                Read::Settings(p, label) => self.open_settings(&p, &label, cx),
                Read::Comfy(doc, label, file) => self.open_comfy(&doc, &label, Some(&file), cx),
                Read::File { .. } => {}
            }
        }
        if !failed.is_empty() {
            self.notice(format!("Could not add {}", failed.join("; ")));
        }
    }
}

/// The input a new loader is wired into, and its output for it.
type Wire = Option<(graft_types::InPortRef, PortName)>;

/// A file on its way to the canvas.
enum Incoming {
    /// A picture: its settings open as a workflow when it carries some.
    Image(PathBuf),
    /// A file for this node.
    Load(PathBuf, &'static str),
}

/// What a file turned out to be.
enum Read {
    Settings(Box<import::a1111::Params>, String),
    Comfy(Box<import::comfy::ComfyDoc>, String, PathBuf),
    /// Where the file for this node is.
    File { name: String, node: &'static str, file: std::io::Result<PathBuf> },
}

/// Reads one file. A picture is copied into the inputs folder `dir`; clips, splats and the like, which can be very
/// large, are read where they are.
fn read_in(file: Incoming, dir: &Path) -> Read {
    let (path, node) = match file {
        Incoming::Load(path, node) => (path, node),
        Incoming::Image(path) => match import::inspect_file(&path) {
            Found::Settings(p) => return Read::Settings(Box::new(p), import::file_label(&path)),
            Found::Comfy(doc) => return Read::Comfy(Box::new(doc), import::file_label(&path), path),
            Found::Graft | Found::Plain => (path, "LoadImage"),
        },
    };
    let file = if node == "LoadImage" { copy_into(&path, dir) } else { graft_types::fs_util::canonicalize(&path) };
    Read::File { name: import::file_label(&path), node, file }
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
pub(crate) fn write_new(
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
    use super::super::parts_tests::catalog;
    use super::super::stage::Stage;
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
        frames(&canvas, cx);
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

    /// Pictures are read and copied in the background, and their nodes go to the workflow they were dropped on, also
    /// when another one is in front by then.
    #[gpui_kit::test]
    fn dropped_pictures_are_copied_in_the_background(cx: &mut TestAppContext) {
        let dir = Dir::new("drop-pictures");
        let files = ["a.png", "b.png", "gone.png"].map(|name| dir.write(name, &json!({ "picture": name })));
        std::fs::remove_file(&files[2]).unwrap();
        let mut stage = Stage::open(graft_graph::GraphDoc::new("First"), Some(catalog()), cx);
        stage.act(|v, _, cx| {
            v.inputs_for_test = Some(dir.0.join("inputs"));
            v.add_a_text_for_test(cx);
        });
        let before = stage.doc();
        let rest = stage.view.update(stage.cx, |v, cx| {
            let at = v.shared.bounds.get().unwrap().center();
            v.drop_files(files.to_vec(), at, cx)
        });
        assert!(rest.is_empty());
        assert_eq!(stage.doc(), before, "nothing is read while the drop is handled");
        // Another workflow comes to the front before the files are copied.
        let first = stage.view.read_with(stage.cx, |v, _| v.editor.uid());
        stage.view.update(stage.cx, |v, cx| v.open_workflow(graft_graph::GraphDoc::new("Second"), None, cx));
        stage.settle();
        assert!(stage.doc().nodes.is_empty());
        let notice = stage.view.read_with(stage.cx, |v, _| v.notice.as_ref().map(|n| n.to_string()));
        assert!(notice.as_ref().is_some_and(|n| n.contains("gone.png")), "{notice:?}");
        stage.act(|v, _, cx| {
            let tab = v.tab_of(first).unwrap();
            v.activate_workflow(tab, cx);
        });
        let nodes = stage.doc().nodes;
        let paths: Vec<String> = nodes.values().filter_map(|n| serde_json::to_value(n).unwrap()["inputs"]["file"]["value"]["path"].as_str().map(str::to_owned)).collect();
        assert_eq!(paths.len(), 2);
        for path in &paths {
            assert!(std::path::Path::new(path).parent().unwrap().ends_with("inputs") && std::path::Path::new(path).is_file(), "{path}");
        }
        stage.undo();
        assert_eq!(stage.doc().nodes, before.nodes, "one step");
    }
}
