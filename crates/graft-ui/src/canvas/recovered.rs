//! Unsaved work of the last session: after a crash its tabs open again with what the engine kept of them, and one
//! quiet line over the canvas says so. It asks nothing: the tabs are ordinary unsaved ones, the line leaves with
//! them or with its close button, and Discard gives back what the files hold.

use gpui_kit::*;
use graft_graph::Origin;
use graft_tokens::{ColorRole, Size, Space, TypeRole};
use std::sync::Arc;

use super::panes::panel;
use super::tab_book::{Closed, ClosedWork};
use super::view::CanvasView;
use super::workflows::title_of;
use crate::editor::Editor;
use crate::icons::{Icon, icon};
use crate::theme::{StyledExt, px_size, px_space};

/// Names the line spells out.
const NAMES: usize = 3;

/// A tab that came back with unsaved work.
pub(super) struct Recovered {
    uid: u64,
    /// Its file was saved later and stays as it is: the name of that file. The work is in a tab beside it.
    newer: Option<String>,
}

/// Nothing was done in it since it came back (filling open model slots is the engine's doing).
fn untouched(editor: &Editor) -> bool {
    editor.with(|s| {
        let h = s.history();
        s.is_dirty() && h.undo.iter().chain(&h.redo).all(|e| e.origin == Origin::System)
    })
}

/// What the line says about these workflows: the title of each, and the file that is newer than its work.
fn line(tabs: &[(String, Option<String>)]) -> String {
    let mut names: Vec<&str> = tabs.iter().take(NAMES).map(|(title, _)| title.as_str()).collect();
    let more = format!("{} more", tabs.len().saturating_sub(NAMES));
    if tabs.len() > NAMES {
        names.push(&more);
    }
    let mut text = format!("Unsaved work from last time is open again: {}.", names.join(", "));
    for (title, file) in tabs.iter().filter_map(|(title, newer)| Some((title, newer.as_ref()?))) {
        text += &format!(" {file} was saved later and stays as it is; the unsaved work is in “{title}”.");
    }
    text
}

impl CanvasView {
    /// Opens what the recovery folder holds, each in a tab that is not on screen yet: the id of the document and
    /// the number of its workflow.
    pub(super) fn open_recovered(&mut self) -> Vec<(String, u64)> {
        let Some(engine) = self.engine.clone() else { return Vec::new() };
        let mut opened = Vec::new();
        for info in engine.list_recovery() {
            let editor = engine.restore_recovery(&info.id).map(|doc| Editor::attach(&engine, doc, self.editor.catalog().clone()));
            let editor = match editor {
                Ok(Some(editor)) => editor,
                Ok(None) => continue,
                Err(e) => {
                    tracing::warn!("recovery: {:?} was not opened: {e}", info.title);
                    continue;
                }
            };
            let newer = info.path.filter(|_| editor.path().is_none());
            let newer = newer.and_then(|p| Some(p.file_name()?.to_string_lossy().into_owned()));
            self.recovered.push(Recovered { uid: editor.uid(), newer });
            opened.push((info.id, editor.uid()));
            self.flows.parked.push(Some(Self::parked(editor)));
        }
        opened
    }

    /// The tabs the line is about: the ones that came back and were not edited, saved or closed since.
    fn recovered_tabs(&self) -> impl Iterator<Item = (&Recovered, &Editor)> {
        let tabs = (0..self.flows.parked.len()).filter_map(|i| self.editor_at(i)).filter(|e| untouched(e));
        tabs.filter_map(|e| Some((self.recovered.iter().find(|r| r.uid == e.uid())?, e)))
    }

    /// What the line says; none when there is nothing to say.
    pub(crate) fn recovered_line(&self) -> Option<String> {
        let tabs: Vec<_> = self.recovered_tabs().map(|(r, e)| (title_of(e), r.newer.clone())).collect();
        (!tabs.is_empty()).then(|| line(&tabs))
    }

    pub(crate) fn close_recovered_line(&mut self, cx: &mut Context<Self>) {
        self.recovered.clear();
        cx.notify();
    }

    /// Discard: each tab shows its file again, or closes when it has none. Reopen Closed Workflow still finds the work.
    pub(crate) fn discard_recovered(&mut self, cx: &mut Context<Self>) {
        self.keep_typed(cx);
        let uids: Vec<u64> = self.recovered_tabs().map(|(r, _)| r.uid).collect();
        self.recovered.clear();
        let mut close = Vec::new();
        for uid in &uids {
            let (Some(at), Some(editor)) = (self.tab_of(*uid), self.editor_of(*uid)) else { continue };
            let file = editor.path().and_then(|p| Some((Self::read_graph(&p).ok()?, p)));
            let Some((saved, path)) = file else {
                close.push(*uid);
                continue;
            };
            let mut doc = (*editor.doc()).clone();
            doc.meta.title = title_of(editor);
            editor.forget_recovery();
            if let Some(dir) = path.parent() {
                self.name_inputs_in_full(&mut doc, dir);
            }
            let pinned = self.flows.book.is_pinned(*uid);
            self.flows.book.closed(Closed { what: ClosedWork::Doc { doc: Arc::new(doc), unsaved: true }, at, pinned });
            let editor = self.make_editor(saved, Some(path));
            self.flows.book.set_pinned(editor.uid(), pinned);
            self.put_in_place(at, editor, cx);
        }
        self.close_forced(&close, cx);
        if !uids.is_empty() {
            self.notice("Discarded. Reopen Closed Workflow in the File menu brings the work back.");
        }
        self.changed(cx);
    }

    /// `editor` takes the place of the workflow in tab `at`.
    fn put_in_place(&mut self, at: usize, editor: Editor, cx: &mut Context<Self>) {
        if at == self.flows.active {
            self.replace_active(editor, cx);
            self.pending_fit = true;
            return;
        }
        self.flows.book.add(editor.uid());
        if let Some(old) = self.flows.parked[at].replace(Self::parked(editor)) {
            self.flows.book.forget(old.editor.uid());
            self.forget_runs(old.runs);
        }
    }

    /// The user quits, and chose to lose what is unsaved: it does not come back.
    pub(crate) fn give_up_unsaved(&self) {
        let uids: Vec<u64> = self.open_uids().collect();
        for editor in uids.into_iter().filter_map(|uid| self.editor_of(uid)) {
            editor.forget_recovery();
        }
    }

    pub(super) fn recovered_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let text: SharedString = self.recovered_line()?.into();
        let discard = crate::widgets::text_button("recovered-discard", "Discard", false, true).on_click(cx.listener(|this, _, _, cx| this.discard_recovered(cx)));
        let close = crate::chrome::icon_button("recovered-close", Icon::Close, false, true).on_click(cx.listener(|this, _, _, cx| this.close_recovered_line(cx)));
        let row = panel()
            .id("recovered")
            .role(Role::Status)
            .aria_label(text.clone())
            .max_w_full()
            .pl(px_space(Space::M))
            .flex()
            .items_center()
            .gap(px_space(Space::S))
            .type_role(TypeRole::Ui)
            .child(div().flex_none().child(icon(Icon::Info, Size::Icon, ColorRole::Muted)))
            .child(div().min_w_0().child(text))
            .child(div().flex_none().flex().items_center().h(px_size(Size::Control)).child(discard).child(close));
        Some(div().absolute().top(px_space(Space::S)).left_0().right_0().px(px_space(Space::M)).flex().justify_center().child(row).into_any_element())
    }
}
