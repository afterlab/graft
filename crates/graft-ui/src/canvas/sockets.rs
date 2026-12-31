//! Growing and shrinking a card from its rows: the parts of a list input (add, remove) and the sockets of a
//! subgraph (add, rename, move, remove), on the inputs and outputs cards inside it and from the cards that
//! call it. Each command is one transaction. Removing a socket that is in use asks first and names the cards
//! that lose a wire. `graft_graph::sockets` decides what a change means for every card that runs the subgraph.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_graph::sockets::{self, SocketEdit};
use graft_graph::{EditOp, GraphDoc, Input, InterfacePort, Parts, Scope, SubgraphOutput, Transaction};
use graft_tokens::{ColorRole, Space, TypeRole};
use graft_types::{InPortRef, NodeId, OutPortRef, PortName, SubgraphId, TypeExpr};

use super::commit::in_ref;
use super::context::Command;
use super::geometry;
use super::labels::plural;
use super::model::{RowEdit, Side, Socket};
use super::project::{ADD_SOCKET, INPUTS_ID, OUTPUTS_ID, is_fixed};
use super::view::CanvasView;
use crate::theme::{self, StyledExt, px_space};
use crate::widgets::{modal, text_button};

/// The types a socket can be given before anything is wired to it, as they are written in a document.
pub(super) const TYPES: [&str; 14] = ["String", "Int", "Float", "Bool", "Seed", "Image", "Mask", "Video", "Audio", "Latent<A>", "Model<A>", "Conditioning<A>", "Clip<A>", "Vae<A>"];

fn type_of(n: usize) -> TypeExpr {
    TYPES[n.min(TYPES.len() - 1)].parse().expect("the listed types parse")
}

/// What the menus call type `n` of [`TYPES`].
pub(super) fn type_label(n: usize) -> String {
    match TYPES.get(n) {
        Some(&"Seed") => "Seed".to_owned(),
        _ => crate::display::type_name(&type_of(n), false),
    }
}

/// One socket of a subgraph, whichever card shows it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct SubSocket {
    pub sg: SubgraphId,
    pub input: bool,
    /// [`ADD_SOCKET`] for the "+" row.
    pub name: PortName,
}

/// What a new socket of one side can be made for: the free ports inside the subgraph, by node.
pub(super) struct Choices {
    sg: SubgraphId,
    pub nodes: Vec<ChoiceNode>,
}

pub(super) struct ChoiceNode {
    id: NodeId,
    pub title: String,
    pub ports: Vec<ChoicePort>,
}

pub(super) struct ChoicePort {
    name: PortName,
    pub label: String,
    /// The node cannot run without it: the menu lists it first.
    pub needed: bool,
}

/// A removal that waits for an answer, because wires would go with it.
pub(super) struct Question {
    title: String,
    pub losses: Vec<String>,
    socket: SubSocket,
    focus: FocusHandle,
}

impl CanvasView {
    // ----- rows -----

    /// The "+" rows of card `ix`.
    pub(super) fn add_rows(&self, ix: u32) -> Vec<Socket> {
        let graph = self.shared.graph.borrow();
        let node = graph.nodes.get(ix as usize);
        node.into_iter().flat_map(|n| n.ports()).filter(|(_, _, p)| p.adds().is_some()).map(|(side, i, _)| Socket { node: ix, side, index: i as u16 }).collect()
    }

    /// What the row at `s` offers.
    pub(super) fn row_edit(&self, s: Socket) -> RowEdit {
        self.shared.graph.borrow().nodes.get(s.node as usize).and_then(|n| n.port(s.side, s.index as usize)).map(|p| p.edit.clone()).unwrap_or_default()
    }

    /// The card's title and the row's label.
    pub(super) fn row_names(&self, s: Socket) -> (String, String) {
        let graph = self.shared.graph.borrow();
        let Some(n) = graph.nodes.get(s.node as usize) else { return Default::default() };
        (n.title.to_string(), n.port(s.side, s.index as usize).map(|p| p.label.to_string()).unwrap_or_default())
    }

    /// A part that already holds a value or a wire: a node dropped on a wire takes a free one first.
    pub(super) fn holds_part(&self, s: Socket) -> bool {
        let graph = self.shared.graph.borrow();
        let row = graph.nodes.get(s.node as usize).filter(|_| s.side == Side::Input).and_then(|n| n.inputs.get(s.index as usize));
        row.is_some_and(|r| matches!(r.port.edit, RowEdit::Part { .. }) && !r.empty)
    }

    /// The "+" row `s`: the next part, or the menu of what a new subgraph socket can be.
    pub(super) fn add_at(&mut self, s: Socket, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus, cx);
        if self.subgraph_socket(s).is_some() {
            self.open_add_menu(s, window, cx);
            return;
        }
        if !matches!(self.row_edit(s), RowEdit::Add(_)) {
            return;
        }
        let to = in_ref(&self.shared.graph.borrow(), s.node, s.index);
        let (title, label) = self.row_names(s);
        self.end_coalescing();
        let op = EditOp::AddVariadicPort { scope: self.editor.scope().clone(), id: to.node, port: to.port };
        self.transact(Transaction { ops: vec![op], label: Some(format!("Add {label} to {title}")), coalesce: None }, cx);
    }

    /// The remove button of a row: a part goes with its value or wire and the ones after it move up; a socket
    /// goes from every card that runs the subgraph.
    pub(super) fn remove_at(&mut self, s: Socket, window: &mut Window, cx: &mut Context<Self>) {
        // A field of the list may hold the focus: what was typed belongs to the part it was typed in.
        window.focus(&self.focus, cx);
        if let Some(socket) = self.subgraph_socket(s) {
            self.remove_socket(socket, window, cx);
            return;
        }
        if !matches!(self.row_edit(s), RowEdit::Part { removable: true }) {
            return;
        }
        let to = in_ref(&self.shared.graph.borrow(), s.node, s.index);
        let (title, label) = self.row_names(s);
        self.end_coalescing();
        let op = EditOp::RemoveVariadicPort { scope: self.editor.scope().clone(), to };
        self.transact(Transaction { ops: vec![op], label: Some(format!("Remove {label} from {title}")), coalesce: None }, cx);
    }

    /// The list the keyboard means: of the node whose field has the focus, else of the one selected node.
    fn list_target(&self, window: &Window, cx: &App) -> Option<u32> {
        let focused = self.widgets.focused_key(window, cx).map(|k| k.0);
        focused.or_else(|| match self.selected_nodes().as_slice() {
            [id] => self.shared.graph.borrow().find(id.as_str()),
            _ => None,
        })
    }

    /// On a card with several lists, the one meant: of the row under the pointer, else of the field with the focus.
    fn list_meant(&self, ix: u32, window: &Window, cx: &App) -> Option<String> {
        let under = self.shared.bounds.get().and_then(|b| self.hover_at(self.pointer, b).row).filter(|s| s.node == ix && s.side == Side::Input);
        let at = under.map(|s| s.index).or_else(|| self.widgets.focused_key(window, cx).filter(|k| k.0 == ix).map(|k| k.1))?;
        let graph = self.shared.graph.borrow();
        let row = graph.nodes.get(ix as usize)?.inputs.get(at as usize)?;
        (row.port.edit != RowEdit::None).then(|| PortName::new(row.port.name.as_ref()).base().to_owned())
    }

    /// Whether row `s` belongs to `list` (any list when there is none).
    fn in_list(&self, s: Socket, list: Option<&str>) -> bool {
        let graph = self.shared.graph.borrow();
        let port = graph.nodes.get(s.node as usize).and_then(|n| n.port(s.side, s.index as usize));
        list.is_none_or(|l| port.is_some_and(|p| PortName::new(p.name.as_ref()).base() == l))
    }

    /// Alt+A: another part at the end of the node's list.
    pub(super) fn add_part(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(ix) = self.list_target(window, cx) else {
            self.notice("Select a node that takes a list of parts");
            return cx.notify();
        };
        let list = self.list_meant(ix, window, cx);
        match self.add_rows(ix).into_iter().find(|s| self.in_list(*s, list.as_deref())) {
            Some(s) => self.add_at(s, window, cx),
            None => {
                let msg = self.no_more_parts(ix, list.as_deref());
                self.notice(msg);
                cx.notify();
            }
        }
    }

    /// Why node `ix` has no "+" row (for `list`).
    fn no_more_parts(&self, ix: u32, list: Option<&str>) -> String {
        let Some(id) = self.shared.graph.borrow().nodes.get(ix as usize).map(|n| NodeId::new(n.id.as_ref())) else { return String::new() };
        let doc = self.editor.doc();
        let title = super::project::node_title(&self.editor, &doc, self.editor.scope(), id.as_str()).unwrap_or_default();
        let node = doc.node(self.editor.scope(), &id);
        let spec = node.and_then(|n| self.editor.instance_spec(&doc, n));
        let full = node.zip(spec).and_then(|(n, s)| s.inputs.iter().filter(|p| list.is_none_or(|l| p.name.as_str() == l)).find_map(|p| Parts::of(n, p)));
        full.map_or_else(|| format!("{title} has no list of parts"), |p| p.full(&title))
    }

    /// Alt+Shift+A: the last part of the node's list goes.
    pub(super) fn remove_part(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let last = self.list_target(window, cx).and_then(|ix| {
            let list = self.list_meant(ix, window, cx);
            let rows = self.shared.graph.borrow().nodes[ix as usize].inputs.len() as u16;
            let row = |index| Socket { node: ix, side: Side::Input, index };
            (0..rows).rev().map(row).find(|s| self.row_edit(*s) == RowEdit::Part { removable: true } && self.in_list(*s, list.as_deref()))
        });
        match last {
            Some(s) => self.remove_at(s, window, cx),
            None => {
                self.notice("No part to remove: a node keeps the parts it needs");
                cx.notify();
            }
        }
    }

    // ----- subgraph sockets -----

    /// The subgraph on screen.
    fn open_subgraph(&self) -> Option<SubgraphId> {
        match self.editor.scope() {
            Scope::Subgraph(id) => Some(id.clone()),
            Scope::Root => None,
        }
    }

    /// The subgraph socket the row at `s` stands for: on the inputs or outputs card, or on a card that calls
    /// a subgraph.
    pub(super) fn subgraph_socket(&self, s: Socket) -> Option<SubSocket> {
        let graph = self.shared.graph.borrow();
        let node = graph.nodes.get(s.node as usize)?;
        let name = PortName::new(node.port(s.side, s.index as usize)?.name.as_ref());
        match node.id.as_ref() {
            INPUTS_ID => Some(SubSocket { sg: self.open_subgraph()?, input: true, name }),
            OUTPUTS_ID => Some(SubSocket { sg: self.open_subgraph()?, input: false, name }),
            _ => Some(SubSocket { sg: SubgraphId::new(node.call.as_ref()?.as_ref()), input: s.side == Side::Input, name }),
        }
    }

    /// The subgraph a menu on card `ix` adds sockets to.
    pub(super) fn subgraph_of(&self, ix: u32) -> Option<SubgraphId> {
        let graph = self.shared.graph.borrow();
        let node = graph.nodes.get(ix as usize)?;
        match is_fixed(&node.id) {
            true => self.open_subgraph(),
            false => Some(SubgraphId::new(node.call.as_ref()?.as_ref())),
        }
    }

    /// The new socket a wire between `from` and `to` makes when one of them is a "+" row.
    pub(super) fn new_socket(&self, from: &OutPortRef, to: &InPortRef) -> Option<SocketEdit> {
        let scope = self.editor.scope();
        match (from.port.as_str() == ADD_SOCKET, to.port.as_str() == ADD_SOCKET) {
            (true, false) if !is_fixed(to.node.as_str()) => {
                let port = self.editor.with(|s| s.socket_for_input(scope, to))?;
                Some(SocketEdit::AddInput { port, feeds: Some(to.clone()) })
            }
            (false, true) => Some(SocketEdit::AddOutput(self.editor.with(|s| s.socket_for_output(scope, from))?)),
            _ => None,
        }
    }

    /// Changes a socket of the subgraph on screen, after the ops in `before`.
    pub(super) fn apply_socket(&mut self, edit: SocketEdit, before: Vec<EditOp>, cx: &mut Context<Self>) {
        if let Some(sg) = self.open_subgraph() {
            self.change_socket(&sg, edit, before, cx);
        }
    }

    /// One change of a socket of `sg`, with every card that runs the subgraph. A refusal says why.
    fn change_socket(&mut self, sg: &SubgraphId, edit: SocketEdit, before: Vec<EditOp>, cx: &mut Context<Self>) {
        let doc = self.editor.doc();
        let shown = |input: bool, name: &PortName| socket_label(&doc, sg, input, name);
        let side = |input: bool| if input { "input" } else { "output" };
        let (input, label) = match &edit {
            SocketEdit::AddInput { .. } => (true, None),
            SocketEdit::AddOutput(_) => (false, None),
            SocketEdit::Remove { input, name } => (*input, Some(format!("Remove {} {}", side(*input), shown(*input, name)))),
            SocketEdit::Rename { input, name, to } => (*input, Some(format!("Rename {} {} to {}", side(*input), shown(*input, name), to.trim()))),
            SocketEdit::Move { input, name, by } => (*input, Some(format!("Move {} {} {}", side(*input), shown(*input, name), if *by < 0 { "up" } else { "down" }))),
        };
        let gone = matches!(edit, SocketEdit::Remove { .. });
        let plan = match sockets::socket_edit(&doc, sg, edit) {
            Ok(plan) => plan,
            Err(why) => {
                self.notice(why);
                return self.refresh(cx);
            }
        };
        let label = label.unwrap_or_else(|| format!("Add {} {}", side(input), crate::display::port(plan.name.as_str(), None)));
        let ops = before.into_iter().chain(plan.ops).collect();
        self.end_coalescing();
        if self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx).is_some() {
            self.socket = (!gone && self.open_subgraph().as_ref() == Some(sg)).then(|| SubSocket { sg: sg.clone(), input, name: plan.name });
        }
    }

    /// Removes a socket: at once when nothing is wired to it, else after the question.
    pub(super) fn remove_socket(&mut self, socket: SubSocket, window: &mut Window, cx: &mut Context<Self>) {
        if socket.name.as_str() == ADD_SOCKET {
            return;
        }
        let doc = self.editor.doc();
        let edit = SocketEdit::Remove { input: socket.input, name: socket.name.clone() };
        if let Err(why) = sockets::socket_edit(&doc, &socket.sg, edit.clone()) {
            self.notice(why);
            return cx.notify();
        }
        let loss = sockets::socket_loss(&doc, &socket.sg, socket.input, &socket.name);
        let mut losses: Vec<String> = loss
            .outside
            .iter()
            .map(|(scope, node, wires)| {
                let title = super::project::node_title(&self.editor, &doc, scope, node.as_str()).unwrap_or_else(|| node.to_string());
                format!("{title} in {} loses {}", self.editor.scope_title(scope), plural(*wires, "wire"))
            })
            .collect();
        losses.extend(loss.values.iter().map(|(scope, node)| {
            let title = super::project::node_title(&self.editor, &doc, scope, node.as_str()).unwrap_or_else(|| node.to_string());
            format!("{title} in {} loses the value set there", self.editor.scope_title(scope))
        }));
        if loss.inside > 0 {
            losses.push(format!("Inside the subgraph, {} {}", plural(loss.inside, "wire"), if loss.inside == 1 { "goes" } else { "go" }));
        }
        if losses.is_empty() {
            let sg = socket.sg.clone();
            return self.change_socket(&sg, edit, Vec::new(), cx);
        }
        let side = if socket.input { "input" } else { "output" };
        let title = format!("Remove the {side} {}?", socket_label(&doc, &socket.sg, socket.input, &socket.name));
        self.log(format_args!("question \"{title}\" {}", losses.join("; ")));
        let focus = cx.focus_handle();
        window.focus(&focus, cx);
        self.question = Some(Question { title, losses, socket, focus });
        cx.notify();
    }

    /// The answer to the question; false when none was open.
    pub(super) fn answer(&mut self, remove: bool, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let Some(q) = self.question.take() else { return false };
        window.focus(&self.focus, cx);
        if remove {
            self.change_socket(&q.socket.sg, SocketEdit::Remove { input: q.socket.input, name: q.socket.name }, Vec::new(), cx);
        }
        cx.notify();
        true
    }

    pub(super) fn question_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let q = self.question.as_ref()?;
        let line = |text: &str, ink: ColorRole| div().type_role(TypeRole::Ui).text_color(theme::color(ink)).child(text.to_owned());
        // A subgraph used in many places: the first few by name, the rest by count.
        const NAMED: usize = 8;
        let more = q.losses.len().saturating_sub(NAMED);
        let body = div()
            .flex()
            .flex_col()
            .gap(px_space(Space::S))
            .child(div().type_role(TypeRole::Title).child(q.title.clone()))
            .children(q.losses.iter().take(NAMED).map(|l| line(l, ColorRole::Foreground)))
            .when(more > 0, |d| d.child(line(&format!("and {}", plural(more, "more place")), ColorRole::Foreground)))
            .child(line("Undo brings the socket and its wires back.", ColorRole::Muted))
            .child(
                div()
                    .flex()
                    .justify_end()
                    .gap(px_space(Space::S))
                    .pt(px_space(Space::S))
                    .child(text_button("socket-keep", "Cancel", false, true).on_click(cx.listener(|this, _, window, cx| {
                        this.answer(false, window, cx);
                    })))
                    .child(text_button("socket-remove", "Remove", true, true).border_1().border_color(theme::color(ColorRole::Accent)).on_click(cx.listener(|this, _, window, cx| {
                        this.answer(true, window, cx);
                    }))),
            );
        let dialog = modal("socket-question", 1.6, body).key_context("CanvasMenu").track_focus(&q.focus).on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
            let remove = match e.keystroke.key.as_str() {
                "enter" => true,
                "escape" => false,
                _ => return,
            };
            this.answer(remove, window, cx);
            cx.stop_propagation();
        }));
        Some(dialog.into_any_element())
    }

    pub(super) fn move_socket(&mut self, socket: &SubSocket, by: i32, cx: &mut Context<Self>) {
        if socket.name.as_str() != ADD_SOCKET {
            let edit = SocketEdit::Move { input: socket.input, name: socket.name.clone(), by };
            self.change_socket(&socket.sg, edit, Vec::new(), cx);
        }
    }

    pub(super) fn rename_socket(&mut self, socket: &SubSocket, to: String, cx: &mut Context<Self>) {
        let doc = self.editor.doc();
        if to.trim().is_empty() || to.trim() == socket_label(&doc, &socket.sg, socket.input, &socket.name) {
            return cx.notify();
        }
        self.change_socket(&socket.sg, SocketEdit::Rename { input: socket.input, name: socket.name.clone(), to }, Vec::new(), cx);
    }

    /// Whether the socket can move up (or down) its list.
    pub(super) fn can_move_socket(&self, s: Socket, up: bool) -> bool {
        let Some(at) = self.subgraph_socket(s) else { return false };
        let doc = self.editor.doc();
        let Some(sg) = doc.subgraphs.get(&at.sg) else { return false };
        let names: Vec<&PortName> = if at.input { sg.inputs.iter().map(|p| &p.name).collect() } else { sg.outputs.iter().map(|p| &p.name).collect() };
        names.iter().position(|n| **n == at.name).is_some_and(|i| if up { i > 0 } else { i + 1 < names.len() })
    }

    // ----- the lit socket (keyboard) -----

    /// The row of the socket the keyboard acts on, in the subgraph on screen.
    pub(super) fn lit_socket(&self) -> Option<Socket> {
        let at = self.socket.as_ref().filter(|s| Some(&s.sg) == self.open_subgraph().as_ref())?;
        let graph = self.shared.graph.borrow();
        let ix = graph.find(if at.input { INPUTS_ID } else { OUTPUTS_ID })?;
        let (side, i, _) = graph.nodes[ix as usize].ports().find(|(_, _, p)| p.name.as_ref() == at.name.as_str())?;
        Some(Socket { node: ix, side, index: i as u16 })
    }

    /// A click on card `ix` lights the socket of the row under it, or none.
    pub(super) fn click_socket(&mut self, ix: u32, at: Point<Pixels>, cx: &mut Context<Self>) {
        let Some(canvas) = self.shared.bounds.get() else { return };
        let p = self.viewport.to_graph(at, canvas);
        let row = {
            let graph = self.shared.graph.borrow();
            graph.nodes.get(ix as usize).filter(|n| is_fixed(&n.id)).and_then(|n| geometry::row_at(n, p))
        };
        self.socket = row.and_then(|(side, i)| self.subgraph_socket(Socket { node: ix, side, index: i as u16 }));
        cx.notify();
    }

    /// Lights the next (or previous) row of the inputs and outputs cards, "+" rows included, and brings it
    /// into view.
    pub(super) fn step_socket(&mut self, by: isize, cx: &mut Context<Self>) {
        let rows: Vec<Socket> = {
            let graph = self.shared.graph.borrow();
            let cards = [INPUTS_ID, OUTPUTS_ID].into_iter().filter_map(|id| graph.find(id));
            cards.flat_map(|ix| graph.nodes[ix as usize].ports().map(move |(side, i, _)| Socket { node: ix, side, index: i as u16 }).collect::<Vec<_>>()).collect()
        };
        if rows.is_empty() {
            self.notice("Open a subgraph to step through its sockets");
            return cx.notify();
        }
        let next = match self.lit_socket().and_then(|s| rows.iter().position(|r| *r == s)) {
            Some(i) => (i as isize + by).rem_euclid(rows.len() as isize) as usize,
            None => 0,
        };
        self.select(graft_graph::SelectOp::Clear, cx);
        self.socket = self.subgraph_socket(rows[next]);
        let at = geometry::anchor(&self.shared.graph.borrow().nodes, rows[next]);
        if let Some(canvas) = self.shared.bounds.get()
            && !canvas.contains(&self.viewport.to_screen(at, canvas))
        {
            self.viewport.center = at;
        }
        cx.notify();
    }

    /// Enter on the lit socket: the "+" row opens its menu, a socket its name.
    pub(super) fn open_lit_socket(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(s) = self.lit_socket() else {
            if !self.enter_node(false, window, cx) {
                cx.propagate();
            }
            return;
        };
        match self.row_edit(s) {
            RowEdit::Add(_) => self.open_add_menu(s, window, cx),
            _ => self.open_socket_rename(s, window, cx),
        }
    }

    /// Alt+Up and Alt+Down.
    pub(super) fn move_lit_socket(&mut self, by: i32, cx: &mut Context<Self>) {
        match self.socket.clone().filter(|_| self.lit_socket().is_some()) {
            Some(socket) => self.move_socket(&socket, by, cx),
            None => {
                self.notice("Click a socket of the subgraph's inputs or outputs card to move it");
                cx.notify();
            }
        }
    }

    // ----- menus -----

    /// The free ports inside `sg` a new input (or output) can be made for.
    pub(super) fn choices(&self, sg: &SubgraphId, input: bool) -> Choices {
        let doc = self.editor.doc();
        let scope = Scope::Subgraph(sg.clone());
        let mut nodes = Vec::new();
        for (id, node) in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter()) {
            let Some(spec) = self.editor.instance_spec(&doc, node) else { continue };
            let label = |name: &PortName, label: Option<&str>| crate::display::port(name.as_str(), label);
            let ports: Vec<ChoicePort> = if input {
                let free = spec.inputs.iter().filter(|p| !p.const_only);
                free.filter_map(|p| {
                    if let Some(parts) = Parts::of(node, p) {
                        let i = parts.first_free()?;
                        return Some(ChoicePort { name: parts.port(i), label: parts.label(i), needed: parts.missing("").is_some() });
                    }
                    let stored = node.inputs.get(&p.name);
                    (!matches!(stored, Some(Input::Link { .. }))).then(|| ChoicePort { name: p.name.clone(), label: label(&p.name, p.label.as_deref()), needed: stored.is_none() && !p.optional && p.default.is_none() })
                })
                .collect()
            } else {
                let used = doc.consumers(&scope, id);
                spec.outputs.iter().filter(|o| !used.iter().any(|(_, p)| *p == o.name)).map(|o| ChoicePort { name: o.name.clone(), label: label(&o.name, o.label.as_deref()), needed: false }).collect()
            };
            if !ports.is_empty() {
                let title = super::project::node_title(&self.editor, &doc, &scope, id.as_str()).unwrap_or_else(|| id.to_string());
                nodes.push(ChoiceNode { id: id.clone(), title, ports });
            }
        }
        nodes.sort_by(|a, b| a.title.cmp(&b.title).then(a.id.cmp(&b.id)));
        Choices { sg: sg.clone(), nodes }
    }

    /// The rows under "Add Input" (or "Add Output"): the ports that need a value, then every node with a free
    /// port, then the types.
    pub(super) fn add_socket_items(&self, input: bool) -> Vec<Command> {
        let Some(choices) = &self.choices[usize::from(input)] else { return Vec::new() };
        let all = || choices.nodes.iter().enumerate().flat_map(|(n, node)| node.ports.iter().enumerate().map(move |(p, port)| (n as u16, p as u16, port.needed)));
        // A few free ports are listed at once; more go under their nodes.
        const AT_ONCE: usize = 8;
        let few = all().count() <= AT_ONCE;
        let mut items: Vec<Command> = all().filter(|(_, _, needed)| few || *needed).take(AT_ONCE).map(|(n, p, _)| Command::SocketPort(input, n, p)).collect();
        if !few {
            if !items.is_empty() {
                items.push(Command::Separator);
            }
            items.extend((0..choices.nodes.len()).map(|n| Command::SocketNode(input, n as u16)));
        }
        if !items.is_empty() {
            items.push(Command::Separator);
        }
        items.push(Command::SocketTypes(input));
        items
    }

    /// Fills what "Add Input" and "Add Output" list for subgraph `sg`.
    pub(super) fn load_choices(&mut self, sg: Option<&SubgraphId>) {
        self.choices = match sg {
            Some(sg) => [Some(self.choices(sg, false)), Some(self.choices(sg, true))],
            None => [None, None],
        };
    }

    /// The menu of the "+" row at `s`, under it.
    fn open_add_menu(&mut self, s: Socket, window: &mut Window, cx: &mut Context<Self>) {
        let Some(at) = self.subgraph_socket(s) else { return };
        self.load_choices(Some(&at.sg));
        let items = self.add_socket_items(at.input);
        self.socket = Some(at);
        let under = self.row_corner(s);
        self.open_menu_at(under, items, window, cx);
    }

    /// The menu button of a socket: its commands.
    pub(super) fn open_socket_menu(&mut self, s: Socket, window: &mut Window, cx: &mut Context<Self>) {
        let Some(at) = self.subgraph_socket(s) else { return };
        self.load_choices(Some(&at.sg));
        self.socket = Some(at);
        let items = self.socket_items(s);
        self.open_menu_at(window.mouse_position(), items, window, cx);
    }

    /// Where a menu under the row at `s` opens (window px): its label's start, under the row.
    fn row_corner(&self, s: Socket) -> Point<Pixels> {
        let graph = self.shared.graph.borrow();
        let canvas = self.shared.bounds.get().unwrap_or_default();
        let row = geometry::row_rect(&graph.nodes[s.node as usize], s.side, s.index as usize).unwrap_or_default();
        self.viewport.to_screen(point(row.origin.x + geometry::row_inset(), row.bottom()), canvas)
    }

    /// The commands of one subgraph socket.
    pub(super) fn socket_items(&self, s: Socket) -> Vec<Command> {
        use Command as C;
        match self.subgraph_socket(s) {
            Some(at) if at.name.as_str() != ADD_SOCKET => {
                let control = self.text_socket(s).map(|_| C::SocketControl(s));
                [C::SocketRename(s)].into_iter().chain(control).chain([C::SocketMove(s, true), C::SocketMove(s, false), C::RowRemove(s)]).collect()
            }
            _ => Vec::new(),
        }
    }

    /// "Add Input" › a port: the socket takes over the port's type, label, control and value.
    pub(super) fn add_socket_for(&mut self, input: bool, node: u16, port: u16, cx: &mut Context<Self>) {
        let picked = self.choices[usize::from(input)].as_ref().and_then(|c| {
            let n = c.nodes.get(node as usize)?;
            Some((c.sg.clone(), n.id.clone(), n.ports.get(port as usize)?.name.clone()))
        });
        let Some((sg, node, port)) = picked else { return };
        let scope = Scope::Subgraph(sg.clone());
        let edit = if input {
            let to = InPortRef { node, port };
            self.editor.with(|s| s.socket_for_input(&scope, &to)).map(|port| SocketEdit::AddInput { port, feeds: Some(to) })
        } else {
            self.editor.with(|s| s.socket_for_output(&scope, &OutPortRef { node, port })).map(SocketEdit::AddOutput)
        };
        if let Some(edit) = edit {
            self.change_socket(&sg, edit, Vec::new(), cx);
        }
    }

    /// "Add Input" › "Choose a Type" › type `n`: a socket nothing inside is wired to yet.
    pub(super) fn add_socket_of_type(&mut self, input: bool, n: usize, cx: &mut Context<Self>) {
        let Some(sg) = self.choices[usize::from(input)].as_ref().map(|c| c.sg.clone()) else { return };
        let label = type_label(n);
        let name = PortName::new(sockets::port_ident(&label));
        let ty = type_of(n);
        let edit = if input {
            SocketEdit::AddInput { port: InterfacePort { name, ty, default: None, label: Some(label), widget: None, constraints: Default::default(), group: None, aliases: Default::default(), extra: Default::default() }, feeds: None }
        } else {
            SocketEdit::AddOutput(SubgraphOutput { name, ty, label: Some(label), from: None, extra: Default::default() })
        };
        self.change_socket(&sg, edit, Vec::new(), cx);
    }
}

/// What a socket is called on the cards.
pub(super) fn socket_label(doc: &GraphDoc, sg: &SubgraphId, input: bool, name: &PortName) -> String {
    let sg = doc.subgraphs.get(sg);
    let label = match input {
        true => sg.and_then(|s| s.inputs.iter().find(|p| p.name == *name)).and_then(|p| p.label.as_deref()),
        false => sg.and_then(|s| s.outputs.iter().find(|p| p.name == *name)).and_then(|p| p.label.as_deref()),
    };
    crate::display::port(name.as_str(), label)
}
