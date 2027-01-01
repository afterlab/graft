//! Context menus: a right press selects what it hit (when it was not selected) and opens the
//! commands for it: nodes (Run to Here, or Run This Output on an output node; rename, colour, collapse, lock, Reset to Defaults, clipboard, bypass,
//! mute, group, frame, dissolve, delete), a widget (Reset on top), links (insert a node, add a
//! reroute, delete), reroutes (delete), frames (rename, colour, fit to contents, select contents,
//! lock, convert to subgraph, remove the frame, delete it with its contents) or the canvas (Add Node with the category
//! cascade, paste, select all, wire style, minimap, fit). Submenus open beside their parent
//! (`context_menu`). Arrows move, Left and Right change level, Enter runs, Escape closes a level.
//! Paste with nothing to paste, Select All and Zoom to Fit on an empty graph and Reset to Defaults
//! with nothing changed are greyed, as the menu bar's rows are (`menu_enabled`). An output node that has shown an
//! image also lists the recipes (`crate::recipes`), each opening a new workflow with that image wired in. A Pick node
//! that has shown its candidates lists them under Pick and Run (`crate::pick`).

use gpui_kit::*;
use graft_graph::{NodeMode, SelectOp};
use graft_tokens as tk;

use super::context_menu::ContextMenu;
use super::controls::Key;
use super::hit::Hit;
use super::menu_tree::CatTree;
use super::model::{RowEdit, Side, Socket, Value, WidgetKind};
use super::project::is_fixed;
use super::view::CanvasView;
use super::wires::WireStyle;
use crate::actions::SHORTCUTS;
use crate::menu::{Mark, Nav, Stack};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Command {
    /// Run the selected nodes and what they read (`true`: the node is an output, "Run This Output").
    RunTo(bool),
    /// The Recipes submenu of an output node (card index) that has shown an image (`crate::recipes`).
    Recipes(u32),
    /// Open recipe `n` with the image of output node `ix`.
    Recipe(u32, usize),
    /// "Save as Asset…" on the result node `ix` shows.
    SaveResult(u32),
    /// The same with all `n` results of the node.
    SaveResults(u32, usize),
    /// The "Add to Asset" submenu of node `ix`, one of the assets in it, and "Choose…".
    AddResult(u32),
    AddResultTo(u32, usize),
    AddResultChoose(u32),
    /// An asset for the input of a row: its name into the text (true), or a node with a wire.
    AssetFor(Key, bool),
    /// "From Assets…" for file input `row` of node `ix`.
    FromAssets(u32, u16),
    /// The Pick and Run submenu of a Pick node (card index) that has shown its candidates (`crate::pick`).
    Picks(u32),
    /// Pick candidate `n` (1 = the first) of Pick node `ix` and run; 0 clears the pick.
    Pick(u32, u32),
    Rename,
    /// Reset every changed constant input of the selected nodes to its default.
    ResetDefaults,
    /// Reset one input to its default.
    ResetInput(Key),
    /// A Sampler (card index) takes the settings that fit the model wired into it.
    ModelSettings(u32),
    ColourMenu,
    /// A label colour 1..=8, or none.
    Colour(Option<u8>),
    /// Collapse (true) or expand the selection.
    Collapse(bool),
    /// Lock (true) or unlock the selection.
    Lock(bool),
    Copy,
    Cut,
    Paste,
    Duplicate,
    Delete,
    Dissolve,
    Bypass,
    Mute,
    Group,
    Ungroup,
    OpenGroup(u32),
    /// The Models panel on the model input `row` of node `ix` holds.
    ModelInfo(u32, u32),
    /// The selected node's help page / publish the subgraph to the user's node pack.
    NodeHelp,
    /// Opens the Assistant with a question about this node (card index), or about its error.
    AskAssistant(u32),
    Publish,
    FrameSelection,
    SelectAll,
    /// The "Add Node" cascade: category `id` of the menu's tree (0 is the root).
    Category(usize),
    /// A node type of the catalog (an entry index) in the cascade.
    Entry(usize),
    InsertNode(u32),
    AddReroute(u32, Point<f32>),
    /// A sticky note at a graph point.
    AddNote(Point<f32>),
    DeleteLink(u32),
    /// Named wires: a link becomes a Set and a Get; a Get's Set is shown; a Set's Gets are selected.
    ConvertToNamed(u32),
    GoToSet(u32),
    ShowGets(u32),
    WireStyleMenu,
    WireStyle(WireStyle),
    Minimap,
    Snap,
    FitView,
    /// The zoom controls' menu (the percentage's chevron).
    ZoomIn,
    ZoomOut,
    ZoomReset,
    /// The one-click fix of a node's run failure (node, issue index).
    ApplyFix(u32, usize),
    /// The frame menu: its colour submenu (the eight node label colours) and its commands.
    FrameColourMenu,
    FrameColour(u32, u8),
    FitFrame(u32),
    SelectFrame(u32),
    LockFrame(u32, bool),
    ConvertFrame(u32),
    RemoveFrame(u32),
    DeleteFrameAll(u32),
    /// The "+" row of a list input: another part.
    AddPart(Socket),
    /// Remove a part, or a subgraph socket.
    RowRemove(Socket),
    /// A subgraph socket: rename it, move it up (true) or down.
    SocketRename(Socket),
    SocketMove(Socket, bool),
    /// How a String input is shown: text, or a dropdown and its options.
    SocketControl(Socket),
    /// "Add Input" (true) and "Add Output": the submenu of what it can be (`sockets::Choices`), by node, or
    /// a type.
    SocketAdd(bool),
    SocketNode(bool, u16),
    SocketPort(bool, u16, u16),
    SocketTypes(bool),
    SocketType(bool, u8),
    Separator,
}

impl Command {
    pub(super) fn label(self) -> String {
        let s = match self {
            Command::RunTo(false) => "Run to Here",
            Command::RunTo(true) => "Run This Output",
            Command::Recipes(_) => "Recipes",
            Command::Recipe(_, n) => return crate::recipes::title(n),
            Command::Picks(_) => "Pick and Run",
            Command::SaveResult(_) => "Save as Asset…",
            Command::SaveResults(_, n) => return format!("Save All {n} as Assets…"),
            Command::AddResult(_) => "Add to Asset",
            Command::AddResultTo(..) => "",
            Command::AddResultChoose(_) => "Choose…",
            Command::AssetFor(_, true) => "Insert Asset…",
            Command::AssetFor(_, false) => "From Assets…",
            Command::FromAssets(..) => "From Assets…",
            Command::Pick(_, n) => return crate::pick::label(n),
            Command::Rename => "Rename…",
            Command::ResetDefaults => "Reset to Defaults",
            Command::ResetInput(_) => "Reset",
            Command::ModelSettings(_) => "Use the Model's Settings",
            Command::ColourMenu => "Colour",
            Command::Colour(None) => "No Colour",
            Command::Colour(Some(n)) => return tk::canvas::LABEL_NAMES[(n.clamp(1, 8) - 1) as usize].to_owned(),
            Command::Collapse(true) => "Collapse",
            Command::Collapse(false) => "Expand",
            Command::Lock(true) => "Lock",
            Command::Lock(false) => "Unlock",
            Command::Copy => "Copy",
            Command::Cut => "Cut",
            Command::Paste => "Paste",
            Command::Duplicate => "Duplicate",
            Command::Delete => "Delete",
            Command::Dissolve => "Dissolve",
            Command::Bypass => "Bypass",
            Command::Mute => "Mute",
            Command::Group => "Convert to Subgraph",
            Command::Ungroup => "Unpack Subgraph",
            Command::OpenGroup(_) => "Open Subgraph",
            Command::ModelInfo(..) => "Model Info",
            Command::NodeHelp => "Node Help",
            Command::AskAssistant(_) => "Ask the Assistant",
            Command::Publish => "Publish to My Nodes",
            Command::FrameSelection => "Frame Selection",
            Command::SelectAll => "Select All",
            Command::Category(_) | Command::Entry(_) => "",
            Command::InsertNode(_) => "Insert Node…",
            Command::AddReroute(..) => "Add Reroute",
            Command::AddNote(_) => "Add Note",
            Command::DeleteLink(_) => "Delete Link",
            Command::ConvertToNamed(_) => "Convert to Set/Get",
            Command::GoToSet(_) => "Go to Set",
            Command::ShowGets(_) => "Show Gets",
            Command::WireStyleMenu => "Wire Style",
            Command::WireStyle(w) => w.label(),
            Command::Minimap => "Minimap",
            Command::Snap => "Snap to Grid",
            Command::FitView => "Zoom to Fit",
            Command::ZoomIn => "Zoom In",
            Command::ZoomOut => "Zoom Out",
            Command::ZoomReset => "Zoom to 100%",
            Command::ApplyFix(..) => "Apply Fix",
            Command::FrameColourMenu => "Colour",
            Command::FrameColour(_, n) => return tk::canvas::LABEL_NAMES[(n.clamp(1, 8) - 1) as usize].to_owned(),
            Command::FitFrame(_) => "Fit to Contents",
            Command::SelectFrame(_) => "Select Contents",
            Command::LockFrame(_, true) => "Lock",
            Command::LockFrame(_, false) => "Unlock",
            Command::ConvertFrame(_) => "Convert to Subgraph",
            Command::RemoveFrame(_) => "Remove Frame",
            Command::DeleteFrameAll(_) => "Delete Frame and Contents",
            Command::AddPart(_) => "Add Part",
            Command::RowRemove(_) => "Remove",
            Command::SocketRename(_) => "Rename Socket…",
            Command::SocketControl(_) => "Text or Dropdown…",
            Command::SocketMove(_, true) => "Move Up",
            Command::SocketMove(_, false) => "Move Down",
            Command::SocketAdd(true) => "Add Input",
            Command::SocketAdd(false) => "Add Output",
            Command::SocketNode(..) | Command::SocketPort(..) => "",
            Command::SocketTypes(_) => "Choose a Type",
            Command::SocketType(_, n) => return super::sockets::type_label(usize::from(n)),
            Command::Separator => "",
        };
        s.to_owned()
    }

    /// The keymap row the command runs, as the menu shows it ("Ctrl+C", "Del"). Only commands that
    /// run the shortcut's own action have one, and it never repeats the label.
    pub(super) fn shortcut(self) -> Option<String> {
        if matches!(
            self,
            Command::FrameColourMenu
                | Command::FrameColour(..)
                | Command::FitFrame(_)
                | Command::SelectFrame(_)
                | Command::LockFrame(..)
                | Command::ConvertFrame(_)
                | Command::RemoveFrame(_)
                | Command::DeleteFrameAll(_)
                | Command::ApplyFix(..)
                | Command::Recipes(_)
                | Command::Recipe(..)
                | Command::Picks(_)
                | Command::Pick(..)
                | Command::SaveResult(_)
                | Command::SaveResults(..)
                | Command::AddResult(_)
                | Command::AddResultTo(..)
                | Command::AddResultChoose(_)
                | Command::AssetFor(..)
                | Command::FromAssets(..)
                | Command::ConvertToNamed(_)
                | Command::GoToSet(_)
                | Command::ShowGets(_)
                | Command::RowRemove(_)
                | Command::SocketRename(_)
                | Command::SocketMove(..)
                | Command::SocketControl(_)
                | Command::SocketAdd(_)
                | Command::SocketNode(..)
                | Command::SocketPort(..)
                | Command::SocketTypes(_)
                | Command::SocketType(..)
        ) {
            return None;
        }
        let label = match self {
            Command::Category(0) => "Add node".to_owned(),
            Command::RunTo(_) => "Run to selected".to_owned(),
            Command::Rename => "Rename".to_owned(),
            Command::Collapse(_) => "Collapse".to_owned(),
            Command::Lock(_) => "Lock".to_owned(),
            Command::FitView => "Fit view".to_owned(),
            other => other.label(),
        };
        // Menus write labels in title case; the keymap table may not.
        // The keys as they are now, which the user may have changed.
        let keys = SHORTCUTS.iter().filter(|s| s.label.eq_ignore_ascii_case(&label)).map(crate::prefs::keymap::effective).find(|k| !k.is_empty())?;
        let keys = crate::actions::keys_text(&keys);
        (keys != self.label()).then_some(keys)
    }

    /// Opens a submenu beside the menu instead of running.
    pub(super) fn opens_submenu(self) -> bool {
        matches!(self, Command::ColourMenu | Command::FrameColourMenu | Command::WireStyleMenu | Command::Category(_) | Command::Recipes(_) | Command::Picks(_) | Command::AddResult(_) | Command::SocketAdd(_) | Command::SocketNode(..) | Command::SocketTypes(_))
    }
}

impl CanvasView {
    pub(super) fn open_context(&mut self, at: Point<Pixels>, canvas: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        self.close_palette(window, cx);
        self.close_menu(window, cx);
        let hit = self.hit_at(at, canvas);
        let graph_at = self.viewport.to_graph(at, canvas);
        let item = match hit {
            Hit::Node(ix) | Hit::Widget((ix, _)) | Hit::NodeSize(ix, _) => self.node_item(ix),
            Hit::Reroute(r) => self.reroute_item(r),
            Hit::FrameTitle(f) | Hit::FrameCorner(f) => self.frame_item(f),
            Hit::Wire(w) => self.link_item(w),
            _ => None,
        };
        if let Some(item) = item.filter(|i| !self.editor.selection().items.contains(i)) {
            self.select(SelectOp::Set(vec![item]), cx);
        }
        use Command as C;
        let canvas_menu = matches!(hit, Hit::Canvas | Hit::Socket(_));
        // The row under the pointer, when it is a part or a subgraph socket, and the card it is on.
        let on_card = match hit {
            Hit::Node(ix) | Hit::Widget((ix, _)) | Hit::NodeSize(ix, _) => Some(ix),
            Hit::Socket(s) => Some(s.node),
            _ => None,
        };
        let row = match hit {
            Hit::Socket(s) => Some(s),
            _ => on_card.and_then(|ix| self.row_under(ix, graph_at)),
        };
        let mut rows = on_card.map(|ix| self.row_menu(ix, row)).unwrap_or_default();
        let assets = self.asset_rows(row);
        if !assets.is_empty() {
            let gap = (!rows.is_empty()).then_some(C::Separator);
            rows.splice(0..0, assets.into_iter().chain(gap));
        }
        let fixed = on_card.is_some_and(|ix| is_fixed(&self.shared.graph.borrow().nodes[ix as usize].id));
        self.load_choices(on_card.and_then(|ix| self.subgraph_of(ix)).as_ref());
        let items = match hit {
            _ if fixed => rows,
            Hit::Socket(_) if !rows.is_empty() => rows,
            Hit::Node(ix) | Hit::Widget((ix, _)) | Hit::NodeSize(ix, _) if !is_fixed(&self.shared.graph.borrow().nodes[ix as usize].id) => {
                let mut items = self.node_menu(ix, self.reset_target(hit, at, canvas));
                // A node that holds a model: the one under the pointer, else its first.
                let on = match hit {
                    Hit::Widget((_, row)) => Some(u32::from(row)),
                    _ => None,
                };
                if let Some(row) = self.model_row(ix, on) {
                    items.splice(0..0, [C::ModelInfo(ix, row), C::Separator]);
                }
                if !rows.is_empty() {
                    items.splice(0..0, rows.into_iter().chain([C::Separator]));
                }
                items
            }
            Hit::Wire(w) => vec![C::InsertNode(w), C::AddReroute(w, graph_at), C::ConvertToNamed(w), C::DeleteLink(w)],
            Hit::FrameTitle(f) | Hit::FrameCorner(f) => self.frame_menu(f),
            Hit::Reroute(_) => vec![C::Delete],
            _ => vec![C::Category(0), C::AddNote(graph_at), C::Paste, C::SelectAll, C::Separator, C::WireStyleMenu, C::Minimap, C::Snap, C::FitView],
        };
        let tree = if canvas_menu || matches!(hit, Hit::Canvas) { self.add_tree() } else { CatTree { cats: vec![Default::default()] } };
        self.show_menu(at, items, tree, window, cx);
    }

    /// A menu of `items` at a window point.
    pub(super) fn open_menu_at(&mut self, at: Point<Pixels>, items: Vec<Command>, window: &mut Window, cx: &mut Context<Self>) {
        self.close_palette(window, cx);
        self.close_menu(window, cx);
        self.show_menu(at, items, CatTree { cats: vec![Default::default()] }, window, cx);
    }

    fn show_menu(&mut self, at: Point<Pixels>, items: Vec<Command>, tree: CatTree, window: &mut Window, cx: &mut Context<Self>) {
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let win = window.viewport_size();
        let paste = self.can_paste(cx);
        let assets = crate::assets_tab::from::latest(cx);
        let mut menu = ContextMenu { stack: Stack::new(at, focus, win), tree, paste, assets };
        let root = self.layout_level(items, at, None, false, win, &menu.tree);
        menu.levels.push(root);
        self.context = Some(menu);
        self.log_menu();
        cx.notify();
    }

    /// What the row does with an asset, as dropping one there does. A file field has its own row in the node's menu.
    pub(super) fn asset_rows(&self, row: Option<Socket>) -> Vec<Command> {
        use super::asset_drop::Takes;
        let key = row.filter(|s| s.side == Side::Input).map(|s| (s.node, s.index));
        let takes = key.and_then(|k| Some((k, self.takes(k)?)));
        match takes {
            Some((_, Takes::File)) | None => Vec::new(),
            Some((key, takes)) => vec![Command::AssetFor(key, takes == Takes::Name)],
        }
    }

    /// The row of card `ix` at graph point `p`, its control included.
    pub(super) fn row_under(&self, ix: u32, p: Point<f32>) -> Option<Socket> {
        let graph = self.shared.graph.borrow();
        let node = graph.nodes.get(ix as usize)?;
        let y = p.y - node.pos.y;
        let field = || (0..node.inputs.len()).find(|i| super::geometry::input_span(node, *i).is_some_and(|s| y >= s.top && y < s.top + s.height)).map(|i| (Side::Input, i));
        let (side, i) = super::geometry::row_at(node, p).or_else(field)?;
        Some(Socket { node: ix, side, index: i as u16 })
    }

    /// The commands of the parts and subgraph sockets of card `ix`: those of `row`, then what can be added.
    fn row_menu(&self, ix: u32, row: Option<Socket>) -> Vec<Command> {
        use Command as C;
        let mut items = Vec::new();
        if let Some(s) = row {
            items.extend(self.socket_items(s));
            if self.row_edit(s) == (RowEdit::Part { removable: true }) {
                items.push(C::RowRemove(s));
            }
        }
        if self.subgraph_of(ix).is_some() {
            if !items.is_empty() {
                items.push(C::Separator);
            }
            // The inputs card adds inputs, the outputs card outputs, a call card both.
            let only = self.add_rows(ix).first().map(|s| s.side == Side::Output);
            items.extend([true, false].into_iter().filter(|input| only.is_none_or(|o| o == *input)).map(C::SocketAdd));
        } else {
            items.extend(self.add_rows(ix).into_iter().map(C::AddPart));
        }
        items
    }

    /// The menu of the zoom percentage: zoom steps, 100 %, Fit, Snap to Grid and the minimap. It stands beyond the
    /// minimap `card` in the `corner` it is in and covers nothing of it.
    pub(super) fn open_zoom_menu(&mut self, card: Bounds<Pixels>, corner: (i8, i8), window: &mut Window, cx: &mut Context<Self>) {
        use Command as C;
        self.close_palette(window, cx);
        self.close_menu(window, cx);
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        let (win, at) = (window.viewport_size(), card.origin);
        let mut menu = ContextMenu { stack: Stack::new(at, focus, win), tree: CatTree { cats: vec![Default::default()] }, paste: false, assets: Vec::new() };
        let items = vec![C::ZoomIn, C::ZoomOut, C::ZoomReset, C::FitView, C::Separator, C::Snap, C::Minimap];
        let mut root = self.layout_level(items, at, None, true, win, &menu.tree);
        let gap = crate::theme::px_space(graft_tokens::Space::Xs);
        root.origin.x = if corner.0 > 0 { card.right() - root.size.width } else { card.left() };
        let beyond = if corner.1 > 0 { card.top() - gap - root.size.height } else { card.bottom() + gap };
        root.origin.y = beyond.min(win.height - root.size.height).max(Pixels::ZERO);
        menu.levels.push(root);
        self.context = Some(menu);
        cx.notify();
    }

    /// The node types the Add Node cascade lists, as a category tree.
    fn add_tree(&self) -> CatTree {
        let entries = self.editor.catalog().entries();
        CatTree::build(entries, 0..entries.len())
    }

    /// The input a right press means to reset: the widget it is on, or the label it is on.
    fn reset_target(&self, hit: Hit, at: Point<Pixels>, canvas: Bounds<Pixels>) -> Option<Key> {
        let p = self.viewport.to_graph(at, canvas);
        let key = match hit {
            Hit::Widget(key) if self.shared.graph.borrow().nodes.get(key.0 as usize).is_some_and(|n| super::geometry::control_rect(n, key.1 as usize).contains(&p)) => Some(key),
            _ => self.label_at(at, canvas),
        };
        key.filter(|k| self.input_changed(*k))
    }

    #[cfg(test)]
    pub(super) fn node_menu_for_test(&self, ix: u32) -> Vec<Command> {
        self.node_menu(ix, None)
    }

    fn node_menu(&self, ix: u32, reset: Option<Key>) -> Vec<Command> {
        use Command as C;
        let ids = self.selected_nodes();
        let collapse = !self.all_selected(&ids, |n| n.collapsed);
        let lock = !self.all_selected(&ids, |n| n.locked);
        let call = self.shared.graph.borrow().nodes[ix as usize].call.is_some();
        let mut items = Vec::new();
        // Issues show calmly (the hover card); the one-click fix of the first one that has one (a lower memory
        // mode, the found copy of a moved file, ...) is offered here.
        let fix = self.shared.graph.borrow().nodes[ix as usize].issues.iter().position(|i| i.fix.is_some());
        if let Some(n) = fix {
            items.extend([C::ApplyFix(ix, n), C::Separator]);
        }
        if let Some(key) = reset {
            items.extend([C::ResetInput(key), C::Separator]);
        }
        if self.model_settings_of(ix).is_some() {
            items.extend([C::ModelSettings(ix), C::Separator]);
        }
        let output = self.is_output_node(ix);
        items.push(C::RunTo(output));
        if output && !crate::recipes::recipes().is_empty() && self.output_image(ix).is_some() {
            items.push(C::Recipes(ix));
        }
        if self.pick_candidates(ix) > 0 {
            items.push(C::Picks(ix));
        }
        let results = self.result_rows(ix);
        if !results.is_empty() {
            items.push(C::Separator);
            items.extend(results);
        }
        let files = self.file_inputs(ix);
        if !files.is_empty() {
            items.push(C::Separator);
            items.extend(files.into_iter().map(|row| C::FromAssets(ix, row)));
        }
        items.push(C::Separator);
        match self.named_kind(ix) {
            Some((super::wires::NamedKind::Set, _)) => items.extend([C::ShowGets(ix), C::Separator]),
            Some((super::wires::NamedKind::Get, _)) => items.extend([C::GoToSet(ix), C::Separator]),
            None => {}
        }
        items.extend([C::Rename, C::ColourMenu, C::Collapse(collapse), C::Lock(lock), C::ResetDefaults, C::Separator, C::Copy, C::Cut, C::Paste, C::Duplicate]);
        items.extend([C::Separator, C::Bypass, C::Mute, C::Group]);
        if call {
            items.extend([C::OpenGroup(ix), C::Ungroup, C::Publish]);
        }
        if self.has_node_help() {
            items.extend([C::Separator, C::NodeHelp]);
        }
        if crate::panels::PanelKind::Assistant.enabled() {
            items.push(C::AskAssistant(ix));
        }
        items.extend([C::FrameSelection, C::Separator, C::Dissolve, C::Delete]);
        items
    }

    /// The model an input holds: a model field's file, or the first file of a list of models.
    fn model_name(&self, ix: u32, row: u32) -> Option<String> {
        let graph = self.shared.graph.borrow();
        let input = graph.nodes.get(ix as usize)?.inputs.get(row as usize)?;
        match (&input.widget, &input.value) {
            (Some(WidgetKind::Model { .. }), Value::Text(name)) if !input.linked => Some(name.to_string()).filter(|n| !n.is_empty()),
            (Some(WidgetKind::Rows { .. }), _) => crate::models::picker::row_request(input, 0).and_then(|(_, name)| name),
            _ => None,
        }
    }

    /// The input of node `ix` whose model "Model Info" is about: `on` when it holds one, else the first that does.
    fn model_row(&self, ix: u32, on: Option<u32>) -> Option<u32> {
        let rows = self.shared.graph.borrow().nodes.get(ix as usize)?.inputs.len() as u32;
        on.into_iter().chain(0..rows).find(|row| self.model_name(ix, *row).is_some())
    }

    /// Whether the card `ix` is an output node (Save, Preview): its Run to Here reads "Run This Output".
    fn is_output_node(&self, ix: u32) -> bool {
        let Some(id) = self.shared.graph.borrow().nodes.get(ix as usize).map(|n| graft_types::NodeId::new(&*n.id)) else { return false };
        let doc = self.editor.doc();
        let node = doc.scope_nodes(self.editor.scope()).and_then(|nodes| nodes.get(&id).cloned());
        node.is_some_and(|n| self.editor.catalog().resolve(&n.ty).is_some_and(|s| s.output_node))
    }

    /// The image output node `ix` showed last (its run records), for the Recipes submenu.
    fn output_image(&self, ix: u32) -> Option<std::path::PathBuf> {
        let id = self.shared.graph.borrow().nodes.get(ix as usize)?.id.clone();
        let prefixes = super::runpaths::scope_prefixes(&self.editor.doc(), self.editor.scope());
        let paths: Vec<String> = prefixes.iter().map(|p| if p.is_empty() { id.to_string() } else { format!("{p}/{id}") }).collect();
        crate::recipes::pick_image(&self.runs.files_any(&paths)?.records)
    }

    /// How many candidates Pick node `ix` showed last (0: not a Pick node, or it has not run).
    fn pick_candidates(&self, ix: u32) -> u32 {
        let Some(id) = self.shared.graph.borrow().nodes.get(ix as usize).map(|n| n.id.clone()) else { return 0 };
        let doc = self.editor.doc();
        let node = doc.scope_nodes(self.editor.scope()).and_then(|nodes| nodes.get(&graft_types::NodeId::new(&*id)).cloned());
        if !node.is_some_and(|n| crate::pick::is_pick(&n.ty)) {
            return 0;
        }
        let prefixes = super::runpaths::scope_prefixes(&doc, self.editor.scope());
        let paths: Vec<String> = prefixes.iter().map(|p| if p.is_empty() { id.to_string() } else { format!("{p}/{id}") }).collect();
        self.runs.files_any(&paths).map_or(0, |f| crate::pick::candidates(&f.records))
    }

    /// Sets Pick node `ix` to candidate `n` and runs the graph again (the upstream comes from the cache); 0
    /// clears the pick without running.
    fn pick_candidate(&mut self, ix: u32, n: u32, window: &mut Window, cx: &mut Context<Self>) {
        let Some(id) = self.shared.graph.borrow().nodes.get(ix as usize).map(|n| n.id.clone()) else { return };
        let linked = self.editor.doc().node(self.editor.scope(), &graft_types::NodeId::new(&*id)).and_then(|node| node.inputs.get(&graft_types::PortName::new(crate::pick::INPUT)).cloned());
        if matches!(linked, Some(graft_graph::Input::Link { .. })) {
            self.notice("The pick input is linked: its value comes from the wire");
            return;
        }
        self.end_coalescing();
        self.transact(crate::pick::set(self.editor.scope().clone(), &id, n), cx);
        if n > 0 {
            window.dispatch_action(Box::new(crate::actions::RunOnce), cx);
        }
    }

    /// Opens recipe `n` as a new workflow tab with the image of output node `ix` wired in.
    fn open_recipe(&mut self, ix: u32, n: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(image) = self.output_image(ix) else {
            self.notice("The output's image file is gone; run the node again.");
            return;
        };
        let models = self.engine.as_ref().map(|e| e.models().list(&graft_registry::ModelQuery::default())).unwrap_or_default();
        match crate::recipes::open(n, &image, &models) {
            Some(graph) => window.dispatch_action(Box::new(crate::actions::OpenGraph { graph: std::sync::Arc::new(graph) }), cx),
            None => self.notice(format!("The recipe {} has no image input.", crate::recipes::title(n))),
        }
    }

    /// The frame menu: rename, colour, fit, select, lock, bypass, mute, convert, remove, delete with contents.
    fn frame_menu(&self, f: u32) -> Vec<Command> {
        use Command as C;
        let locked = self.shared.graph.borrow().frames.get(f as usize).is_some_and(|fr| fr.locked);
        vec![
            C::Rename,
            C::FrameColourMenu,
            C::Separator,
            C::FitFrame(f),
            C::SelectFrame(f),
            C::LockFrame(f, !locked),
            C::Separator,
            C::Bypass,
            C::Mute,
            C::Separator,
            C::ConvertFrame(f),
            C::Separator,
            C::RemoveFrame(f),
            C::DeleteFrameAll(f),
        ]
    }

    pub(super) fn command_label(&self, cmd: Command, tree: &CatTree) -> String {
        match cmd {
            Command::FitView if self.fits_selection() => "Zoom to Selection".to_owned(),
            Command::Category(0) => "Add Node".to_owned(),
            Command::AddResultTo(_, n) => {
                let asset = self.context.as_ref().and_then(|m| m.assets.get(n));
                asset.map(|(_, name)| format!("@{name}")).unwrap_or_default()
            }
            // With several, each says which input it fills.
            Command::FromAssets(ix, row) if self.file_inputs(ix).len() > 1 => {
                let graph = self.shared.graph.borrow();
                let input = graph.nodes.get(ix as usize).and_then(|n| n.inputs.get(usize::from(row)));
                let name = input.map(|r| crate::display::port(&r.port.name, None)).unwrap_or_default();
                format!("From Assets: {name}…")
            }
            Command::Category(id) => tree.cats.get(id).map(|c| c.label.to_string()).unwrap_or_default(),
            Command::Entry(ix) => self.editor.catalog().entries().get(ix).map(|e| crate::display::title(&e.spec.title)).unwrap_or_default(),
            Command::ApplyFix(ix, n) => {
                let graph = self.shared.graph.borrow();
                let label = graph.nodes.get(ix as usize).and_then(|node| node.issues.get(n)).and_then(|i| i.fix.as_ref()).map(|(l, _)| l.to_string());
                label.map_or_else(|| cmd.label(), |l| format!("Fix: {l}"))
            }
            Command::AddPart(s) => match self.row_edit(s) {
                RowEdit::Add(text) => crate::display::title(&text),
                _ => cmd.label(),
            },
            Command::RowRemove(s) => format!("Remove {}", self.row_names(s).1),
            Command::SocketNode(input, n) => self.choices[usize::from(input)].as_ref().and_then(|c| c.nodes.get(usize::from(n))).map(|n| n.title.clone()).unwrap_or_default(),
            Command::SocketPort(input, n, p) => {
                let node = self.choices[usize::from(input)].as_ref().and_then(|c| c.nodes.get(usize::from(n)));
                let port = node.and_then(|n| n.ports.get(usize::from(p))).map(|p| p.label.clone()).unwrap_or_default();
                // Under its node's own submenu the port is enough.
                let nested = self.context.as_ref().is_some_and(|m| m.levels.iter().any(|l| l.highlight.is_some_and(|h| l.items.get(h) == Some(&Command::SocketNode(input, n)))));
                if nested { port } else { format!("{} · {port}", node.map(|n| n.title.as_str()).unwrap_or_default()) }
            }
            other => other.label(),
        }
    }

    /// The rows of the submenu a command opens.
    pub(super) fn submenu_items(&self, cmd: Command) -> Vec<Command> {
        match cmd {
            Command::ColourMenu => std::iter::once(Command::Colour(None)).chain((1..=8).map(|n| Command::Colour(Some(n)))).collect(),
            Command::FrameColourMenu => {
                let f = self.selected_frame().unwrap_or_default();
                (1..=8).map(|n| Command::FrameColour(f, n)).collect()
            }
            Command::Category(id) => {
                let Some(menu) = self.context.as_ref() else { return Vec::new() };
                let Some(cat) = menu.tree.cats.get(id) else { return Vec::new() };
                cat.children.iter().map(|&c| Command::Category(c)).chain(cat.entries.iter().map(|&e| Command::Entry(e))).collect()
            }
            Command::Recipes(ix) => (0..crate::recipes::recipes().len()).map(|n| Command::Recipe(ix, n)).collect(),
            Command::Picks(ix) => (1..=self.pick_candidates(ix)).map(|n| Command::Pick(ix, n)).chain([Command::Separator, Command::Pick(ix, 0)]).collect(),
            Command::AddResult(ix) => self.add_result_rows(ix),
            Command::SocketAdd(input) => self.add_socket_items(input),
            Command::SocketNode(input, n) => {
                let ports = self.choices[usize::from(input)].as_ref().and_then(|c| c.nodes.get(usize::from(n))).map_or(0, |n| n.ports.len());
                (0..ports).map(|p| Command::SocketPort(input, n, p as u16)).collect()
            }
            Command::SocketTypes(input) => (0..super::sockets::TYPES.len()).map(|n| Command::SocketType(input, n as u8)).collect(),
            _ => WireStyle::ALL.into_iter().map(Command::WireStyle).collect(),
        }
    }

    pub(super) fn log_menu(&self) {
        let Some(menu) = self.context.as_ref() else { return };
        let Some(level) = menu.levels.last() else { return };
        let labels: Vec<String> = level.items.iter().filter(|c| **c != Command::Separator).map(|c| self.command_label(*c, &menu.tree)).collect();
        let at = menu.levels.len() - 1;
        let beside = menu.levels.get(at.wrapping_sub(1)).map(|p| if level.origin.x >= p.origin.x { "right" } else { "left" });
        self.log(format_args!("context menu level={at}{} [{}]", beside.map(|s| format!(" beside={s}")).unwrap_or_default(), labels.join(", ")));
    }

    /// "Ask the Assistant" on a node: what it does, or why it failed. The words go into the box; nothing is sent.
    pub(super) fn ask_assistant_about(&self, ix: u32, window: &mut Window, cx: &mut Context<Self>) {
        let graph = self.shared.graph.borrow();
        let Some(node) = graph.nodes.get(ix as usize) else { return };
        let (id, title) = (node.id.to_string(), node.title.to_string());
        let failed = node.issues.iter().find(|i| i.kind == super::model::IssueKind::Runtime);
        let ask = match failed {
            Some(issue) => crate::assistant::Ask::about_error(Some(&id), &title, &issue.message),
            None => crate::assistant::Ask::about_node(&id),
        };
        drop(graph);
        crate::assistant::ask(ask, window, cx);
    }

    pub(super) fn close_context(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.context.take().is_some() {
            window.focus(&self.focus, cx);
            cx.notify();
        }
    }

    pub(super) fn context_key(&mut self, e: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let Some(menu) = self.context.as_mut() else { return };
        let depth = menu.levels.len() - 1;
        match menu.stack.nav(e.keystroke.key.as_str()) {
            Nav::Pass => return,
            Nav::Open(row) => self.open_submenu(depth, row, true, cx),
            Nav::Run(row) => self.run_row(depth, row, window, cx),
            Nav::Close => self.close_context(window, cx),
            Nav::Moved => self.log_menu(),
            Nav::Side(_) => {}
        }
        cx.stop_propagation();
        cx.notify();
    }

    /// A row was clicked or entered: a submenu row opens its submenu, any other runs its command.
    pub(super) fn run_row(&mut self, depth: usize, row: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(cmd) = self.context.as_ref().and_then(|m| m.levels.get(depth)).and_then(|l| l.items.get(row)).copied() else { return };
        if cmd == Command::Separator || !self.command_enabled(cmd) {
            return;
        }
        if cmd.opens_submenu() {
            self.open_submenu(depth, row, true, cx);
            return;
        }
        self.run_command(cmd, window, cx);
    }

    fn run_command(&mut self, cmd: Command, window: &mut Window, cx: &mut Context<Self>) {
        let at = self.context.as_ref().map(|m| m.at);
        let label = self.context.as_ref().map_or_else(|| cmd.label(), |m| self.command_label(cmd, &m.tree));
        let picked = self.context.as_ref().map(|m| m.assets.clone()).unwrap_or_default();
        self.close_context(window, cx);
        self.log(format_args!("command {label}"));
        match cmd {
            Command::RunTo(_) => window.dispatch_action(Box::new(crate::actions::RunToSelected), cx),
            Command::Recipe(ix, n) => self.open_recipe(ix, n, window, cx),
            Command::Pick(ix, n) => self.pick_candidate(ix, n, window, cx),
            Command::SaveResult(ix) => self.save_result(ix, false, window, cx),
            Command::SaveResults(ix, _) => self.save_result(ix, true, window, cx),
            Command::AddResultTo(ix, n) => {
                // The list of the menu that has just closed.
                if let Some((id, _)) = picked.get(n) {
                    self.add_result(ix, Some(id.clone()), window, cx)
                }
            }
            Command::AddResultChoose(ix) => self.add_result(ix, None, window, cx),
            Command::AssetFor(key, _) => self.asset_for(key, window, cx),
            Command::FromAssets(ix, row) => self.take_from_assets((ix, row), window, cx),
            Command::Rename => self.open_rename(window, cx),
            Command::ResetDefaults => self.reset_to_defaults(cx),
            Command::ResetInput(key) => self.reset_input(key, cx),
            Command::ModelSettings(ix) => self.use_model_settings(ix, cx),
            Command::Colour(label) => self.set_colour(label, cx),
            Command::Collapse(_) => self.toggle_collapse(cx),
            Command::Lock(_) => self.toggle_lock(cx),
            Command::Copy => {
                self.copy(cx);
            }
            Command::Cut => self.cut(cx),
            Command::Paste => self.paste(cx),
            Command::Duplicate => self.duplicate(cx),
            Command::Delete => self.delete(false, "Delete", cx),
            Command::Dissolve => self.dissolve(cx),
            Command::Bypass => self.toggle_mode(NodeMode::Bypass, cx),
            Command::Mute => self.toggle_mode(NodeMode::Muted, cx),
            Command::Group => self.group(cx),
            Command::Ungroup => self.ungroup(cx),
            Command::OpenGroup(ix) => self.open_group(ix, cx),
            Command::ModelInfo(ix, row) => {
                if let Some(name) = self.model_name(ix, row) {
                    cx.emit(super::CanvasEvent::ModelInfo { model: super::ModelName::Name(name) });
                }
            }
            Command::NodeHelp => self.node_help(cx),
            Command::AskAssistant(ix) => self.ask_assistant_about(ix, window, cx),
            Command::Publish => self.publish_subgraph(cx),
            Command::FrameSelection => self.frame_selection(cx),
            Command::SelectAll => self.select_all(cx),
            Command::Entry(ix) => self.add_entry(ix, at.unwrap_or_else(|| self.drop_point()), cx),
            Command::InsertNode(w) => {
                let link = self.link_pending(w);
                self.open_palette(at.unwrap_or_else(|| self.drop_point()), link, window, cx);
            }
            Command::AddReroute(w, p) => self.add_reroute(w, p, cx),
            Command::AddNote(p) => self.add_note(p, window, cx),
            Command::DeleteLink(w) => self.delete_link(w, cx),
            Command::ConvertToNamed(w) => self.convert_to_named(w, cx),
            Command::GoToSet(ix) => self.go_to_set(ix, cx),
            Command::ShowGets(ix) => self.show_gets(ix, cx),
            Command::WireStyle(style) => self.set_wire_style(style, cx),
            Command::Minimap => self.toggle_minimap(cx),
            Command::Snap => self.toggle_snap(cx),
            Command::FitView => self.fit(cx),
            Command::ZoomIn => self.zoom_step(true, cx),
            Command::ZoomOut => self.zoom_step(false, cx),
            Command::ZoomReset => self.zoom_reset(cx),
            Command::ApplyFix(ix, n) => self.apply_fix(ix, n, cx),
            Command::FrameColour(f, n) => self.colour_frame(f, n, cx),
            Command::FitFrame(f) => self.fit_frame(f, cx),
            Command::SelectFrame(f) => self.select_frame_contents(f, cx),
            Command::LockFrame(f, lock) => self.lock_frame(f, lock, cx),
            Command::ConvertFrame(f) => self.convert_frame(f, cx),
            Command::RemoveFrame(f) => self.remove_frame(f, cx),
            Command::DeleteFrameAll(f) => self.delete_frame_and_contents(f, cx),
            Command::AddPart(s) => self.add_at(s, window, cx),
            Command::RowRemove(s) => self.remove_at(s, window, cx),
            Command::SocketRename(s) => self.open_socket_rename(s, window, cx),
            Command::SocketControl(s) => {
                if let Some(at) = self.text_socket(s) {
                    self.open_control(at, window, cx);
                }
            }
            Command::SocketMove(s, up) => {
                if let Some(socket) = self.subgraph_socket(s) {
                    self.move_socket(&socket, if up { -1 } else { 1 }, cx);
                }
            }
            Command::SocketPort(input, node, port) => self.add_socket_for(input, node, port, cx),
            Command::SocketType(input, n) => self.add_socket_of_type(input, usize::from(n), cx),
            Command::ColourMenu | Command::FrameColourMenu | Command::WireStyleMenu | Command::Category(_) | Command::Recipes(_) | Command::Picks(_) | Command::AddResult(_) | Command::SocketAdd(_) | Command::SocketNode(..) | Command::SocketTypes(_) | Command::Separator => {}
        }
    }

    /// A node chosen in the cascade is added where the menu was opened.
    fn add_entry(&mut self, ix: usize, at: Point<Pixels>, cx: &mut Context<Self>) {
        let Some(canvas) = self.shared.bounds.get() else { return };
        let Some(entry) = self.editor.catalog().entries().get(ix).cloned() else { return };
        let graph_at = self.viewport.to_graph(at, canvas);
        self.add_from_palette(&entry, graph_at, None, cx);
    }

    /// Whether a context menu row would do anything now (Paste reads the clipboard when the menu opens).
    pub(super) fn command_enabled(&self, cmd: Command) -> bool {
        match cmd {
            Command::Paste => self.context.as_ref().is_none_or(|m| m.paste),
            Command::SelectAll | Command::FitView => !self.is_empty(),
            Command::ResetDefaults => self.can_reset(),
            Command::ModelSettings(ix) => self.model_settings_of(ix).is_some_and(|f| !f.ops.is_empty()),
            Command::SocketMove(s, up) => self.can_move_socket(s, up),
            _ => true,
        }
    }

    /// Whether Paste has Graft nodes to paste (the system clipboard, else the last copy).
    fn can_paste(&self, cx: &App) -> bool {
        if Self::clipboard_has_media(cx) {
            return true;
        }
        let system = cx.read_from_clipboard().and_then(|c| c.text()).is_some_and(|t| graft_graph::Fragment::from_json(&t).is_ok());
        system || self.clipboard.as_deref().is_some_and(|t| graft_graph::Fragment::from_json(t).is_ok())
    }

    fn selected_indices(&self) -> Vec<u32> {
        let graph = self.shared.graph.borrow();
        self.selected_nodes().iter().filter_map(|id| graph.find(id.as_str())).collect()
    }

    /// Whether node `ix` has a part of a list that can be taken away.
    fn has_removable_part(&self, ix: u32) -> bool {
        let rows = self.shared.graph.borrow().nodes[ix as usize].inputs.len() as u16;
        (0..rows).any(|index| self.row_edit(Socket { node: ix, side: Side::Input, index }) == RowEdit::Part { removable: true })
    }

    /// Whether a selected node has an input changed from its default.
    fn can_reset(&self) -> bool {
        let indices: Vec<u32> = {
            let graph = self.shared.graph.borrow();
            self.selected_nodes().iter().filter_map(|id| graph.find(id.as_str())).collect()
        };
        indices.into_iter().any(|ix| !self.reset_ops(ix).is_empty())
    }

    /// Whether the menu bar's item for `action` would do anything now: Undo and Redo need history, the
    /// clipboard commands a selection, Paste something to paste, Save unsaved changes.
    pub fn menu_enabled(&self, action: &dyn Action, cx: &App) -> bool {
        use crate::actions as a;
        let is = |other: &dyn Action| action.partial_eq(other);
        let nodes = || !self.selected_nodes().is_empty();
        let needs_nodes: [&dyn Action; 12] =
            [&a::RunToSelected, &a::Cut, &a::Copy, &a::Duplicate, &a::GroupNodes, &a::FrameSelection, &a::BypassNodes, &a::MuteNodes, &a::LockNodes, &a::CollapseNodes, &a::DissolveNodes, &a::RenameNode];
        match () {
            _ if is(&a::Undo) => self.editor.with(|s| !s.history().undo.is_empty()),
            _ if is(&a::Redo) => self.editor.with(|s| !s.history().redo.is_empty()),
            _ if is(&a::Paste) => self.can_paste(cx),
            _ if is(&a::Delete) => self.editor.selection().items.iter().any(|i| !matches!(i, graft_graph::Item::Node(_, id) if super::project::is_fixed(id.as_str()))),
            _ if needs_nodes.iter().any(|n| is(*n)) => nodes(),
            _ if is(&a::UngroupNodes) => {
                let graph = self.shared.graph.borrow();
                self.selected_nodes().iter().filter_map(|id| graph.find(id.as_str())).any(|i| graph.nodes[i as usize].call.is_some())
            }
            _ if is(&a::ResetNodeDefaults) => self.can_reset(),
            _ if is(&a::TidyUp) => !self.is_empty(),
            _ if is(&a::LargePrompt) => {
                let graph = self.shared.graph.borrow();
                self.selected_nodes().iter().filter_map(|id| graph.find(id.as_str())).any(|ix| !super::prompt_panel::prompts_of(&graph, ix).is_empty())
            }
            _ if action.as_any().downcast_ref::<a::AlignNodes>().is_some() => action.as_any().downcast_ref::<a::AlignNodes>().is_some_and(|a| self.selected_nodes().len() >= super::arranging::needs(a.how)),
            _ if is(&a::AddPart) => self.selected_indices().into_iter().any(|ix| !self.add_rows(ix).is_empty()),
            _ if is(&a::RemovePart) => self.selected_indices().into_iter().any(|ix| self.has_removable_part(ix)),
            _ if is(&crate::help::PublishSubgraph) => !self.editor.scope().is_root() || matches!(self.selected_type(), Some(graft_types::NodeTypeRef::Subgraph(_))),
            _ if is(&a::SelectAll) || is(&a::FitView) || is(&a::FindNode) => !self.is_empty(),
            _ if is(&a::SaveDocument) => self.editor.is_dirty(),
            _ => true,
        }
    }

    /// Whether the menu bar's item for `action` is a checked toggle: `None` for a plain command.
    pub fn menu_checked(&self, action: &dyn Action) -> Option<bool> {
        use crate::actions as a;
        let is = |other: &dyn Action| action.partial_eq(other);
        let wire = |style: WireStyle| self.settings.wire_style == style;
        match () {
            _ if is(&a::ToggleSnap) => Some(self.settings.snap_to_grid),
            _ if is(&a::ToggleGrid) => Some(self.settings.show_grid),
            _ if is(&a::ToggleMinimap) => Some(self.map_shown()),
            _ if is(&a::ToggleRunWidget) => Some(self.run_widget_shown()),
            _ if is(&a::ToggleZoomControls) => Some(self.controls_shown()),
            _ if action.as_any().downcast_ref::<a::SetMinimapPlace>().is_some() => action.as_any().downcast_ref::<a::SetMinimapPlace>().map(|p| p.place == self.settings.minimap_place),
            _ if is(&a::ToggleHistory) => Some(self.history_open),
            _ if is(&a::WireStyleSpline) => Some(wire(WireStyle::Spline)),
            _ if is(&a::WireStyleAngled) => Some(wire(WireStyle::Angled)),
            _ if is(&a::WireStyleStraight) => Some(wire(WireStyle::Straight)),
            _ => None,
        }
    }

    pub(super) fn mark(&self, cmd: Command) -> Mark {
        match cmd {
            Command::Colour(label) => Mark::Swatch(label),
            Command::FrameColour(_, n) => Mark::Swatch(Some(n)),
            Command::WireStyle(w) => Mark::Check(w == self.settings.wire_style),
            Command::Minimap => Mark::Check(self.map_shown()),
            Command::Snap => Mark::Check(self.settings.snap_to_grid),
            Command::SaveResult(_) | Command::SaveResults(..) | Command::AssetFor(..) | Command::FromAssets(..) => Mark::Icon(crate::pages::PageKind::Assets.icon()),
            Command::AddResult(_) => Mark::Icon(crate::icons::Icon::Plus),
            _ => Mark::None,
        }
    }
}
