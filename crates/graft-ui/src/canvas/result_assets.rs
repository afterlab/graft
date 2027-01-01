//! Assets on a node: what it showed can be saved as one, and its file fields can take a file of one.

use std::path::PathBuf;

use gpui_kit::*;
use graft_types::{AssetId, FileKind};

use super::context::Command;
use super::model::{FileKind as Field, Value, WidgetKind};
use super::controls::Key;
use super::view::CanvasView;

/// The kind of asset file a field of this kind takes; none: any.
fn holds(kind: Field) -> Option<FileKind> {
    match kind {
        Field::Image => Some(FileKind::Picture),
        Field::Video => Some(FileKind::Video),
        Field::Audio => Some(FileKind::Sound),
        // A material is a text file that says where its pictures are.
        Field::Text | Field::Material => Some(FileKind::Text),
        Field::Svg => Some(FileKind::Other),
        Field::Any => None,
    }
}

#[cfg(test)]
impl CanvasView {
    /// The workflow on screen as it would be written.
    pub(crate) fn written_now(&self) -> String {
        serde_json::to_string(&*self.editor.doc()).expect("JSON")
    }

    /// Opens the menu of node `id` as a right click does, and says its rows.
    pub(crate) fn node_menu_on(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) -> Vec<String> {
        let ix = self.shared.graph.borrow().find(id).expect("the node");
        let items = self.node_menu_for_test(ix);
        self.open_menu_at(point(px(200.0), px(200.0)), items, window, cx);
        self.menu_rows(0)
    }

    fn menu_rows(&self, depth: usize) -> Vec<String> {
        let menu = self.context.as_ref();
        let level = menu.and_then(|m| Some((m, m.levels.get(depth)?)));
        level.map_or_else(Vec::new, |(m, l)| l.items.iter().map(|c| self.command_label(*c, &m.tree)).collect())
    }

    /// Presses the row `label` of the innermost menu; its rows when it opens another.
    pub(crate) fn press_row(&mut self, label: &str, window: &mut Window, cx: &mut Context<Self>) -> Vec<String> {
        let depth = self.context.as_ref().expect("a menu").levels.len() - 1;
        let row = self.menu_rows(depth).iter().position(|l| l == label);
        let row = row.unwrap_or_else(|| panic!("no {label} in {:?}", self.menu_rows(depth)));
        self.run_row(depth, row, window, cx);
        let now = self.context.as_ref().map_or(0, |m| m.levels.len());
        if now > depth + 1 { self.menu_rows(depth + 1) } else { Vec::new() }
    }
}

impl CanvasView {
    /// The result files node `ix` showed last and that are still there.
    pub(super) fn result_files(&self, ix: u32) -> Vec<PathBuf> {
        let graph = self.shared.graph.borrow();
        let Some(id) = graph.nodes.get(ix as usize).map(|n| n.id.clone()) else {
            return Vec::new();
        };
        let prefixes = super::runpaths::scope_prefixes(&self.editor.doc(), self.editor.scope());
        let paths: Vec<String> = prefixes
            .iter()
            .map(|p| if p.is_empty() { id.to_string() } else { format!("{p}/{id}") })
            .collect();
        let records = self.runs.files_any(&paths).map(|f| f.records.clone());
        let files = records.unwrap_or_default().into_iter().map(|r| r.path);
        files.filter(|p| p.is_file()).collect()
    }

    /// The one the card shows large, else the first.
    fn shown_result(&self, ix: u32, cx: &App) -> Option<PathBuf> {
        let shown = self.media_slots.host(ix).and_then(|h| h.read(cx).shown_path(cx));
        let files = self.result_files(ix);
        shown.filter(|p| files.contains(p)).or_else(|| files.into_iter().next())
    }

    /// The rows of a node's menu about its results.
    pub(super) fn result_rows(&self, ix: u32) -> Vec<Command> {
        match self.result_files(ix).len() {
            0 => Vec::new(),
            1 => vec![Command::SaveResult(ix), Command::AddResult(ix)],
            n => vec![
                Command::SaveResult(ix),
                Command::SaveResults(ix, n),
                Command::AddResult(ix),
            ],
        }
    }

    /// The rows under "Add to Asset": the assets used last, then "Choose…". `n` in [`Command::AddResultTo`] counts
    /// those the menu was opened with.
    pub(super) fn add_result_rows(&self, ix: u32) -> Vec<Command> {
        let n = self.context.as_ref().map_or(0, |m| m.assets.len());
        let mut rows: Vec<Command> = (0..n).map(|n| Command::AddResultTo(ix, n)).collect();
        if n > 0 {
            rows.push(Command::Separator);
        }
        rows.push(Command::AddResultChoose(ix));
        rows
    }

    pub(super) fn save_result(&mut self, ix: u32, all: bool, window: &mut Window, cx: &mut Context<Self>) {
        let files = match all {
            true => self.result_files(ix),
            false => self.shown_result(ix, cx).into_iter().collect(),
        };
        // After this update: the dialog and what it says read the canvas.
        window.defer(cx, move |window, cx| crate::assets_tab::from::save(files, window, cx));
    }

    /// `to`: an asset, or none for one to be chosen.
    pub(super) fn add_result(&mut self, ix: u32, to: Option<AssetId>, window: &mut Window, cx: &mut Context<Self>) {
        let files: Vec<PathBuf> = self.shown_result(ix, cx).into_iter().collect();
        window.defer(cx, move |window, cx| match to {
            Some(id) => crate::assets_tab::from::add_to(id, files, window, cx),
            None => crate::assets_tab::from::add_to_chosen(files, window, cx),
        });
    }

    /// The file inputs of node `ix` that are typed here: each has "From Assets…".
    pub(super) fn file_inputs(&self, ix: u32) -> Vec<u16> {
        let graph = self.shared.graph.borrow();
        let inputs = graph.nodes.get(ix as usize).map(|n| n.inputs.as_slice());
        let file = |(i, r): (usize, &super::model::InputRow)| {
            (!r.linked && matches!(r.widget, Some(WidgetKind::File { .. }))).then_some(i as u16)
        };
        inputs.unwrap_or_default().iter().enumerate().filter_map(file).collect()
    }

    /// The file of asset `id` for a file field, as if it had been chosen there.
    pub(super) fn take_file(&mut self, target: super::events::InputTarget, id: AssetId, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let widget = self.key_of(&target).and_then(|key| self.input_row(key)).and_then(|r| r.widget);
        let Some(WidgetKind::File { kind, extensions }) = widget else { return };
        let (view, extensions) = (cx.weak_entity(), extensions.to_vec());
        let then: crate::assets_tab::from::Chosen = std::rc::Rc::new(move |path, _, cx| {
            let value = Value::Text(path.to_string_lossy().into_owned().into());
            view.update(cx, |view, cx| {
                if let Some(key) = view.key_of(&target) {
                    view.commit_value(key, value, false, cx);
                }
            })
            .ok();
        });
        window.defer(cx, move |window, cx| crate::assets_tab::from::take(id, holds(kind), &extensions, at, then, window, cx));
    }

    /// "From Assets…" of a file field: the chosen file's path becomes the input, one edit.
    pub(super) fn take_from_assets(&mut self, key: Key, window: &mut Window, cx: &mut Context<Self>) {
        let Some(target) = self.target_of(key) else {
            return;
        };
        let field = {
            let graph = self.shared.graph.borrow();
            let row = graph.nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize));
            row.and_then(|r| match &r.widget {
                Some(WidgetKind::File { kind, extensions }) => Some((*kind, extensions.to_vec())),
                _ => None,
            })
        };
        let Some((kind, extensions)) = field else {
            return;
        };
        let view = cx.weak_entity();
        window.defer(cx, move |window, cx| {
            crate::assets_tab::from::choose_file(holds(kind), extensions, window, cx, move |path, _, cx| {
                let value = Value::Text(path.to_string_lossy().into_owned().into());
                view.update(cx, |view, cx| {
                    if let Some(key) = view.key_of(&target) {
                        view.commit_value(key, value.clone(), false, cx);
                    }
                })
                .ok();
            });
        });
    }
}
