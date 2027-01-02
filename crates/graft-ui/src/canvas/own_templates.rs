//! A workflow as it becomes a template of the user's own, and the tabs that hold the file of one.

use gpui_kit::*;
use graft_core::EngineApi as _;
use graft_core::templates::own;
use graft_graph::{EditOp, GraphDoc, Transaction};
use graft_types::docfile;
use std::path::{Path, PathBuf};

use super::view::CanvasView;
use super::workflows::title_of;
use crate::editor::Editor;

/// What a template is made of.
pub(crate) struct TemplateSource {
    pub graph: GraphDoc,
    /// What the workflow is called.
    pub name: String,
    /// The newest picture it made since Graft was started.
    pub picture: Option<PathBuf>,
}

impl CanvasView {
    /// The folder of the user's own templates.
    pub(crate) fn templates_folder(&self) -> Option<PathBuf> {
        self.engine.as_ref()?.templates_folder()
    }

    /// Whether `path` is the file of a template of the user's own.
    pub(crate) fn is_template(&self, path: &Path) -> bool {
        self.templates_folder().is_some_and(|dir| own::is_in(&dir, path))
    }

    /// Workflow `uid` as it is now, unsaved changes included. The workflow stays as it is.
    pub(crate) fn for_template(&mut self, uid: u64, cx: &mut Context<Self>) -> Option<TemplateSource> {
        if uid == self.editor.uid() {
            self.keep_typed(cx);
        }
        let editor = self.editor_of(uid)?;
        let (graph, name, path) = ((*editor.doc()).clone(), title_of(editor), editor.path());
        let picture = self.flows.made.get(&uid).filter(|p| p.is_file()).cloned();
        Some(TemplateSource { graph: self.to_take_away(graph, path.as_deref()), name, picture })
    }

    /// The same of a workflow file: of its tab when it is open.
    pub(crate) fn file_for_template(&mut self, path: &Path, cx: &mut Context<Self>) -> Result<TemplateSource, String> {
        let path = docfile::canonical(path);
        if let Some(uid) = self.position_of(&path).and_then(|i| self.uid_at(i))
            && let Some(source) = self.for_template(uid, cx)
        {
            return Ok(source);
        }
        let graph = Self::read_graph(&path)?;
        self.flag_outside(&graph, &path);
        let name = docfile::stem(&path).unwrap_or_default();
        Ok(TemplateSource { graph: self.to_take_away(graph, Some(&path)), name, picture: None })
    }

    /// `graph`, whose file is `path`, so that it runs from another folder: what it names relative to its own is named in
    /// full. The plugins and models it uses are recorded as installed now, as at every save.
    fn to_take_away(&self, mut graph: GraphDoc, path: Option<&Path>) -> GraphDoc {
        if let Some(dir) = path.and_then(Path::parent) {
            self.name_inputs_in_full(&mut graph, dir);
            own::bound_in_full(&mut graph, dir);
        }
        if let Some(engine) = &self.engine {
            engine.stamp_requires(&mut graph);
            crate::models::downloads::stamp_models(engine, &mut graph);
        }
        graph
    }

    /// The file of a template got another description: the tab that holds it says the same, saved or not as it was.
    pub(crate) fn template_described(&mut self, path: &Path, description: &str, cx: &mut Context<Self>) {
        let Some(uid) = self.position_of(path).and_then(|i| self.uid_at(i)) else { return };
        let Some(editor) = self.editor_of(uid) else { return };
        let (clean, mut meta) = (!editor.is_dirty(), editor.doc().meta.clone());
        meta.title = docfile::stem(path).unwrap_or_default();
        meta.description = description.to_owned();
        let tx = Transaction { ops: vec![EditOp::SetMeta { meta }], label: Some("Describe the template".into()), coalesce: None };
        if let Err(e) = self.apply_to(uid, tx, cx) {
            tracing::warn!("the open template was not described: {e}");
        } else if clean && let Some(editor) = self.editor_of(uid) {
            editor.with(|s| s.mark_saved(path.to_path_buf()));
        }
        self.changed(cx);
    }

    /// The folder of a workflow's own file, where its dialogs start; none for a template, so that no copy lands among them
    /// unasked.
    pub(super) fn home_of(&self, editor: &Editor) -> Option<PathBuf> {
        let path = editor.path().filter(|p| !self.is_template(p))?;
        path.parent().map(Path::to_path_buf)
    }
}
