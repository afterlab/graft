//! What the buttons do on the selected output: notices, restore graph, open with the
//! system app, and the mask painter's save.

use gpui_kit::*;
use graft_graph::GraphDoc;
use std::sync::Arc;

use super::item::ItemId;
use super::mask::MaskEditor;
use super::panel::{Notice, OutputsPanel, ViewMode, ViewerEvent};
use super::png_meta;
use crate::bridge::Severity;

impl OutputsPanel {
    pub(super) fn say(&mut self, severity: Severity, text: impl Into<String>, cx: &mut Context<Self>) {
        self.notice = Some(Notice { severity, text: text.into() });
        self.notice_generation += 1;
        let generation = self.notice_generation;
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(graft_tokens::timing::TOAST).await;
            this.update(cx, |panel, cx| {
                if panel.notice_generation == generation {
                    panel.notice = None;
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
        cx.notify();
    }

    /// Open recipe `ix` as a new workflow with this output wired in.
    pub(super) fn open_recipe(&mut self, id: ItemId, ix: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(path) = self.item(id).map(|i| i.path.clone()) else { return };
        let models = self._bridge.read(cx).engine().map(|e| e.models().list(&graft_registry::ModelQuery::default())).unwrap_or_default();
        match crate::recipes::open(ix, &path, &models) {
            Some(graph) => window.dispatch_action(Box::new(crate::actions::OpenGraph { graph: Arc::new(graph) }), cx),
            None => self.say(Severity::Error, format!("The recipe {} has no image input", crate::recipes::title(ix)), cx),
        }
    }

    pub(super) fn restore_graph(&mut self, id: ItemId, cx: &mut Context<Self>) {
        let Some(item) = self.item(id) else { return };
        let (name, text, file) = (item.name.clone(), item.graph.clone(), item.path.clone());
        let Some(text) = text else {
            self.say(Severity::Warn, format!("{name} carries no workflow"), cx);
            return;
        };
        match GraphDoc::load(&text) {
            Ok(doc) => {
                let links = serde_json::from_str::<serde_json::Value>(&text)
                    .ok()
                    .and_then(|v| v.get("nodes").and_then(|n| n.as_object()).cloned())
                    .map_or(0, |nodes| {
                        nodes.values().filter_map(|n| n.get("inputs")?.as_object()).flat_map(|i| i.values()).filter(|i| i.get("from").is_some()).count()
                    });
                let title = Some(doc.meta.title.clone()).filter(|t| !t.is_empty()).unwrap_or_else(|| "untitled".into());
                let summary = format!("Restored workflow \u{201c}{title}\u{201d} from {name}: {} nodes, {links} links", doc.nodes.len());
                cx.emit(ViewerEvent::RestoreGraph { graph: Arc::new(doc), file });
                self.say(Severity::Info, summary, cx);
            }
            Err(e) => self.say(Severity::Error, format!("The workflow in {name} cannot be read: {e}"), cx),
        }
    }

    /// Opens the output in the system's app for it.
    pub(super) fn open_external(&mut self, id: ItemId, cx: &mut Context<Self>) {
        if let Some(path) = self.item(id).map(|i| i.path.clone()) {
            crate::opener::open(&path, cx);
        }
    }

    /// "Show in folder": the file manager at the output, selected where the platform can.
    pub(super) fn show_in_folder(&mut self, id: ItemId, cx: &mut Context<Self>) {
        // Plain form: Explorer's /select does not understand `\\?\C:\…`.
        if let Some(path) = self.item(id).and_then(|i| graft_types::fs_util::canonicalize(&i.path).ok()) {
            cx.reveal_path(&path);
        }
    }

    /// The mask of the selected output while it is painted.
    pub(super) fn mask(&self) -> Option<&MaskEditor> {
        self.masks.get(&self.selected(self.a)?.path).filter(|_| self.mode == ViewMode::Mask)
    }

    pub(super) fn mask_mut(&mut self) -> Option<&mut MaskEditor> {
        let path = &self.items.iter().find(|i| Some(i.id) == self.a)?.path;
        self.masks.get_mut(path).filter(|_| self.mode == ViewMode::Mask)
    }

    /// The mask painter opens: with the mask left here before, else with an empty one.
    pub(super) fn start_mask(&mut self, cx: &mut Context<Self>) {
        let (Some(l), Some(path)) = (self.pixels_of(self.a), self.selected(self.a).map(|i| i.path.clone())) else { return };
        let dims = l.dims;
        let mask = self.masks.entry(path).or_insert_with(|| MaskEditor::new(dims));
        // The file was written anew in another size: its old mask fits nothing.
        if mask.size != dims {
            *mask = MaskEditor::new(dims);
        }
        cx.notify();
    }

    /// The mask painter closes on this output: a mask that is not saved stays, to go on with.
    pub(super) fn leave_mask(&mut self) {
        let Some(path) = self.selected(self.a).map(|i| i.path.clone()) else { return };
        if let Some(mask) = self.masks.get_mut(&path) {
            mask.rest();
            if !mask.unsaved() {
                self.masks.remove(&path);
            }
        }
    }

    pub(super) fn save_mask(&mut self, cx: &mut Context<Self>) {
        let (Some(mask), Some(source)) = (self.mask(), self.selected(self.a).map(|i| i.path.clone())) else { return };
        if mask.is_empty() {
            self.say(Severity::Warn, "The mask is empty: paint something first", cx);
            return;
        }
        let dir = source.parent().unwrap_or(std::path::Path::new(".")).join("masks");
        let stem = source.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "mask".into());
        let result = std::fs::create_dir_all(&dir).and_then(|()| {
            let n = (1..).find(|n| !dir.join(format!("{stem}-mask-{n}.png")).exists()).unwrap_or(1);
            let path = dir.join(format!("{stem}-mask-{n}.png"));
            png_meta::write_gray_png(&path, mask.size, mask.pixels()).map(|()| path)
        });
        match result {
            Ok(path) => {
                let text = format!("Mask saved as {} ({:.1} % masked)", path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), mask.coverage_percent());
                if let Some(mask) = self.mask_mut() {
                    mask.mark_saved();
                }
                cx.emit(ViewerEvent::MaskSaved { path });
                self.say(Severity::Info, text, cx);
            }
            Err(e) => self.say(Severity::Error, format!("Could not save the mask: {e}"), cx),
        }
    }

    pub(super) fn mask_edit(&mut self, edit: impl FnOnce(&mut MaskEditor), cx: &mut Context<Self>) {
        if let Some(mask) = self.mask_mut() {
            edit(mask);
            cx.notify();
        }
    }

    /// Ctrl+Z: the last stroke while a mask is painted, else the last change to the outputs. False when there is neither.
    pub(super) fn undo(&mut self, cx: &mut Context<Self>) -> bool {
        if self.mode != ViewMode::Mask {
            return self.undo_change(cx);
        }
        self.mask_edit(MaskEditor::undo, cx);
        true
    }

    pub(super) fn redo(&mut self, cx: &mut Context<Self>) -> bool {
        self.mask_edit(MaskEditor::redo, cx);
        self.mode == ViewMode::Mask
    }

    /// Space: plays or pauses the clip or sound shown. False when there is none.
    pub(super) fn play_pause(&mut self, cx: &mut Context<Self>) -> bool {
        self.media.update(cx, |m, cx| m.toggle_play(cx))
    }
}
