//! What the buttons do on the selected output: notices, reuse seed, restore graph, open with the
//! system app, and the mask painter's save.

use gpui_kit::*;
use graft_graph::GraphDoc;
use std::sync::Arc;

use super::item::ItemId;
use super::mask::MaskEditor;
use super::panel::{Notice, OutputsPanel, ViewerEvent};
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

    pub(super) fn reuse_seed(&mut self, id: ItemId, node: String, seed: u64, cx: &mut Context<Self>) {
        let Some(title) = self.item(id).map(|i| i.node_title(&node)) else { return };
        cx.write_to_clipboard(ClipboardItem::new_string(seed.to_string()));
        cx.emit(ViewerEvent::ReuseSeed { node, seed });
        self.say(Severity::Info, format!("Seed {seed} of {title} sent to the graph and copied"), cx);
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
        let (name, text) = (item.name.clone(), item.graph.clone());
        let Some(text) = text else {
            self.say(Severity::Warn, format!("{name} carries no embedded graph"), cx);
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
                let summary = format!("Restored graph \u{201c}{title}\u{201d} from {name}: {} nodes, {links} links", doc.nodes.len());
                cx.emit(ViewerEvent::RestoreGraph { graph: Arc::new(doc) });
                self.say(Severity::Info, summary, cx);
            }
            Err(e) => self.say(Severity::Error, format!("The graph embedded in {name} is not valid: {e}"), cx),
        }
    }

    pub(super) fn open_external(&mut self, id: ItemId, cx: &mut Context<Self>) {
        let Some(item) = self.item(id) else { return };
        // An absolute path, so a file name can never be read as an option by the opener; the plain form,
        // since the Windows shell does not open a `\\?\C:\…` path.
        match graft_types::fs_util::canonicalize(&item.path) {
            Ok(path) => cx.open_with_system(&path),
            Err(e) => {
                let text = format!("Cannot open {}: {e}", item.name);
                self.say(Severity::Error, text, cx);
            }
        }
    }

    /// "Show in folder": the file manager at the output, selected where the platform can.
    pub(super) fn show_in_folder(&mut self, id: ItemId, cx: &mut Context<Self>) {
        // Plain form: Explorer's /select does not understand `\\?\C:\…`.
        if let Some(path) = self.item(id).and_then(|i| graft_types::fs_util::canonicalize(&i.path).ok()) {
            cx.reveal_path(&path);
        }
    }

    pub(super) fn start_mask(&mut self, cx: &mut Context<Self>) {
        let Some(l) = self.pixels_of(self.a) else { return };
        let dims = l.rgba.dimensions();
        if self.mask.as_ref().is_none_or(|m| m.size != dims) {
            self.mask = Some(MaskEditor::new(dims));
        }
        cx.notify();
    }

    pub(super) fn save_mask(&mut self, cx: &mut Context<Self>) {
        let (Some(mask), Some(source)) = (self.mask.as_ref(), self.selected(self.a).map(|i| i.path.clone())) else { return };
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
                cx.emit(ViewerEvent::MaskSaved { path });
                self.say(Severity::Info, text, cx);
            }
            Err(e) => self.say(Severity::Error, format!("Could not save the mask: {e}"), cx),
        }
    }

    pub(super) fn mask_edit(&mut self, edit: impl FnOnce(&mut MaskEditor), cx: &mut Context<Self>) {
        if let Some(mask) = self.mask.as_mut() {
            edit(mask);
            cx.notify();
        }
    }

}
