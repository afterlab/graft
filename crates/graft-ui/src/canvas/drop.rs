//! The canvas drop hook (C0-ui, SM21; lane UIQ fills it): files dropped on the window reach the canvas
//! before the outputs panel. Images dropped on the canvas become Load Image nodes at the drop point
//! (the file copied into the inputs folder); an image carrying A1111 / Forge / Civitai settings opens
//! them as a new workflow, and so does a ComfyUI image (its workflow converted). Files the canvas does
//! not take, and drops outside it, go on to the outputs panel.

use gpui_kit::*;
use graft_graph::{EditOp, Input, Transaction};
use graft_types::{NodeTypeRef, PortName};
use std::path::{Path, PathBuf};

use super::view::CanvasView;
use crate::import::{self, Found};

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

    /// A ComfyUI document ('source' names it): its prompt and settings open as a new workflow when it has them,
    /// else what it is and which of its nodes Graft has.
    pub(super) fn open_comfy(
        &mut self,
        doc: &import::comfy::ComfyDoc,
        source: &str,
        cx: &mut Context<Self>,
    ) {
        if doc.settings.is_some() {
            self.open_comfy_settings(doc, source, cx);
        } else {
            let msg = import::explain_comfy(source, doc, self.editor.catalog());
            self.notice(msg);
        }
    }

    /// The prompt and settings of a ComfyUI document's sampler through the A1111 import (the graph itself is not
    /// converted).
    pub(super) fn open_comfy_settings(
        &mut self,
        doc: &import::comfy::ComfyDoc,
        source: &str,
        cx: &mut Context<Self>,
    ) {
        if let Some(p) = &doc.settings {
            let format = if doc.api_format {
                "API file"
            } else {
                "workflow"
            };
            let lead = format!(
                "{source} holds a ComfyUI {format}; Graft does not convert ComfyUI graphs yet, so its prompt and sampler settings"
            );
            self.import_settings_as(p, source, Some(lead), cx);
        }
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
                        " The note at the top of the graph lists what was not carried over.",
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

    /// One Load Image node per file (copied into the inputs folder), stacked from 'at', in one undo step.
    pub(super) fn add_load_images(
        &mut self,
        paths: &[PathBuf],
        at: Point<Pixels>,
        cx: &mut Context<Self>,
    ) {
        let Some(ty) = self
            .editor
            .catalog()
            .entries()
            .iter()
            .find(|e| e.spec.id == "LoadImage" && matches!(&e.ty, NodeTypeRef::Plugin { plugin, .. } if plugin.as_str() == "graft.core"))
            .map(|e| e.ty.clone())
        else {
            self.notice("Images need the Load Image node of graft.core, which is not installed");
            return;
        };
        let dir = self.inputs_dir();
        let origin = self.graph_point(at);
        let mut ops = Vec::new();
        let mut failed = Vec::new();
        for (i, path) in paths.iter().enumerate() {
            let file = match copy_into(path, &dir) {
                Ok(f) => f,
                Err(e) => {
                    failed.push(format!("{}: {e}", import::file_label(path)));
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
            let step = 40.0 * i as f32;
            ops.push(EditOp::AddNode {
                scope: self.editor.scope().clone(),
                id: None,
                ty: ty.clone(),
                inputs,
                pos: Some([origin.x + step, origin.y + step]),
                title: None,
                props: Default::default(),
            });
        }
        if !ops.is_empty() {
            let label = if ops.len() == 1 {
                "Add Load Image".to_owned()
            } else {
                format!("Add {} Load Image nodes", ops.len())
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
            self.notice(format!(
                "Could not copy into the inputs folder: {}",
                failed.join("; ")
            ));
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
