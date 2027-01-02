//! The larger prompt editor: a wide panel over the canvas with a node's prompts side by side, the positive one and the
//! negative one, highlighted, completed and counted as on the card. What is typed goes into the workflow at once, so
//! there is nothing to save; Escape or Done closes it.

use std::cell::Cell;
use std::rc::Rc;

use gpui_kit::component::input::{InputEvent, TextareaState};
use gpui_kit::*;
use graft_graph::{Item, SelectOp};
use graft_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole};
use graft_types::NodeId;

use super::controls::{Key, RowAct, RowActions, RowCtx, WidgetState, rich};
use super::model::{CanvasGraph, Value, WidgetKind};
use super::view::CanvasView;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

/// One prompt of the panel.
struct Field {
    node: NodeId,
    port: SharedString,
    state: Entity<TextareaState>,
    edited: Rc<Cell<bool>>,
    _changes: Subscription,
}

pub struct LargePrompt {
    fields: Vec<Field>,
}

/// The first prompt row of node `ix`.
fn prompt_row(graph: &CanvasGraph, ix: u32) -> Option<Key> {
    let node = graph.nodes.get(ix as usize)?;
    let i = node.inputs.iter().position(|r| matches!(r.widget, Some(WidgetKind::Prompt)))?;
    graph.input_link(ix, i as u16).is_none().then_some((ix, i as u16))
}

/// The prompts edited with the one of node `ix`: its own, or its own and the one of the node that feeds the other of
/// "positive" and "negative" where this one feeds one of them. The positive one first.
pub(super) fn prompts_of(graph: &CanvasGraph, ix: u32) -> Vec<Key> {
    let Some(node) = graph.nodes.get(ix as usize) else { return Vec::new() };
    let own: Vec<Key> = (0..node.inputs.len())
        .filter(|&i| matches!(node.inputs[i].widget, Some(WidgetKind::Prompt)) && graph.input_link(ix, i as u16).is_none())
        .map(|i| (ix, i as u16))
        .collect();
    if own.len() != 1 {
        return own;
    }
    let name = |to: (u32, u16)| graph.nodes[to.0 as usize].inputs[to.1 as usize].port.name.to_string();
    for wire in graph.wires.iter().filter(|w| w.from.0 == ix) {
        let other = match name(wire.to).as_str() {
            "positive" => "negative",
            "negative" => "positive",
            _ => continue,
        };
        let pair = graph.wires.iter().find(|w| w.to.0 == wire.to.0 && name(w.to) == other && w.from.0 != ix);
        let Some(pair) = pair.and_then(|w| prompt_row(graph, w.from.0)) else { continue };
        return if other == "negative" { vec![own[0], pair] } else { vec![pair, own[0]] };
    }
    own
}

impl CanvasView {
    /// Where a field of the panel is in the graph as it is now.
    fn panel_key(&self, field: &Field) -> Option<Key> {
        let graph = self.shared.graph.borrow();
        let ix = graph.find(field.node.as_str())?;
        let i = graph.nodes[ix as usize].inputs.iter().position(|r| r.port.name.as_ref() == field.port.as_ref())?;
        Some((ix, i as u16))
    }

    /// Opens the panel on the node of the field with the cursor, or else of the one selected node.
    pub(super) fn open_large_prompt(&mut self, at: Option<u32>, window: &mut Window, cx: &mut Context<Self>) {
        let selected = || {
            let [id] = &self.selected_nodes()[..] else { return None };
            self.shared.graph.borrow().find(id.as_str())
        };
        let ix = at.or_else(|| self.widgets.focused_key(window, cx).map(|k| k.0)).or_else(selected);
        let keys = ix.map(|ix| prompts_of(&self.shared.graph.borrow(), ix)).unwrap_or_default();
        if keys.is_empty() {
            self.notice("Select a node with a prompt");
            return cx.notify();
        }
        self.sync_widgets(window, cx);
        self.close_menu(window, cx);
        self.shut_card();
        let fields = keys
            .into_iter()
            .map(|(n, i)| {
                let (node, port, text) = {
                    let graph = self.shared.graph.borrow();
                    let node = &graph.nodes[n as usize];
                    let row = &node.inputs[i as usize];
                    (NodeId::new(node.id.as_ref()), row.port.name.clone(), row.value.display(row.widget.as_ref()))
                };
                let state = cx.new(|cx| TextareaState::new(window, cx).default_value(text));
                let edited = Rc::new(Cell::new(false));
                let mark = edited.clone();
                let changes = cx.subscribe(&state, move |_, _, e: &InputEvent, cx| {
                    if matches!(e, InputEvent::Change) {
                        mark.set(true);
                        cx.notify();
                    }
                });
                Field { node, port, state, edited, _changes: changes }
            })
            .collect::<Vec<_>>();
        self.large_prompt = Some(LargePrompt { fields });
        // The field of the node that was asked for gets the cursor, at its end.
        let first = self.large_prompt.as_ref().and_then(|p| p.fields.iter().position(|f| self.panel_key(f).map(|k| Some(k.0)) == Some(ix))).unwrap_or(0);
        self.focus_panel_field(first, window, cx);
        cx.notify();
    }

    fn focus_panel_field(&mut self, n: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(state) = self.large_prompt.as_ref().and_then(|p| p.fields.get(n)).map(|f| f.state.clone()) else { return };
        state.update(cx, |s, cx| {
            let end = s.value().len();
            s.set_selected_range(end..end, cx);
        });
        window.focus(&state.read(cx).focus_handle(cx), cx);
        cx.notify();
    }

    /// The field of the panel with the cursor.
    pub(super) fn panel_focus(&self, window: &Window, cx: &App) -> Option<usize> {
        let panel = self.large_prompt.as_ref()?;
        panel.fields.iter().position(|f| f.state.read(cx).focus_handle(cx).is_focused(window))
    }

    /// Each frame: what was typed goes into the workflow, and what changed there (Undo) into the fields.
    pub(super) fn sync_large_prompt(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(panel) = self.large_prompt.as_ref() else { return };
        let fields: Vec<(Option<Key>, Entity<TextareaState>, bool)> = panel.fields.iter().map(|f| (self.panel_key(f), f.state.clone(), f.edited.replace(false))).collect();
        // Its node is gone: so is the panel.
        if fields.iter().any(|f| f.0.is_none()) {
            return self.close_large_prompt(window, cx);
        }
        for (key, state, edited) in fields {
            let Some(key) = key else { continue };
            let held = {
                let graph = self.shared.graph.borrow();
                let row = &graph.nodes[key.0 as usize].inputs[key.1 as usize];
                row.value.display(row.widget.as_ref())
            };
            let typed = state.read(cx).value();
            if typed == held {
                continue;
            }
            if edited {
                self.commit_value(key, Value::Text(typed), true, cx);
            } else {
                state.update(cx, |s, cx| s.set_value(held, window, cx));
            }
        }
    }

    pub(super) fn close_large_prompt(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(panel) = self.large_prompt.take() else { return };
        for field in &panel.fields {
            if field.edited.get()
                && let Some(key) = self.panel_key(field)
            {
                let typed = field.state.read(cx).value();
                self.commit_value(key, Value::Text(typed), true, cx);
            }
        }
        self.end_coalescing();
        window.focus(&self.focus, cx);
        if let Some(field) = panel.fields.first() {
            self.select(SelectOp::Set(vec![Item::Node(self.editor.scope().clone(), field.node.clone())]), cx);
        }
        cx.notify();
    }

    /// Tab goes from one prompt to the other, Escape closes. True when the key was the panel's.
    pub(super) fn panel_key_press(&mut self, key: &str, back: bool, window: &mut Window, cx: &mut Context<Self>) -> bool {
        if self.large_prompt.is_none() || crate::dialog::is_open(window, cx) {
            return false;
        }
        let rested = self.actions.numbers.rested(window);
        match key {
            "escape" => self.close_large_prompt(window, cx),
            "tab" => {
                // Each prompt, then what stands under it.
                let keys: Vec<Option<Key>> = self.large_prompt.iter().flat_map(|p| &p.fields).map(|f| self.panel_key(f)).collect();
                let mut stops = Vec::new();
                for (n, key) in keys.into_iter().enumerate() {
                    stops.push((n, None));
                    stops.extend(key.into_iter().flat_map(|k| self.name_stops(k)).map(|s| (n, Some(s))));
                }
                let field = self.panel_focus(window, cx).unwrap_or(0);
                let here = stops.iter().position(|s| if rested.is_some() { s.1 == rested } else { *s == (field, None) }).unwrap_or(0);
                match stops[(here + if back { stops.len() - 1 } else { 1 }) % stops.len()] {
                    (n, None) => self.focus_panel_field(n, window, cx),
                    (_, Some(spot)) => {
                        self.actions.numbers.clone().rest(spot, window, cx);
                        cx.notify();
                    }
                }
            }
            "enter" | "space" if !back => return rested.is_some_and(|spot| self.press_name(spot, window, cx)),
            _ => return false,
        }
        true
    }

    pub(super) fn large_prompt_element(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Option<AnyElement> {
        let panel = self.large_prompt.as_ref()?;
        let canvas = self.shared.bounds.get()?;
        let count = panel.fields.len() as f32;
        let margin = px_space(Space::L);
        let width = px_size(Size::LargePromptWidth).min(canvas.size.width - margin * 2.0);
        let height = px_size(Size::LargePromptHeight).min(canvas.size.height - margin * 2.0);
        let column = (width - px_size(Size::Hairline) * 2.0 - px_space(Space::M) * (count + 1.0)) / count;
        let fields: Vec<(Option<Key>, Entity<TextareaState>)> = panel.fields.iter().map(|f| (self.panel_key(f), f.state.clone())).collect();
        let columns: Vec<AnyElement> = fields
            .into_iter()
            .filter_map(|(key, state)| {
                let key = key?;
                let (title, row) = {
                    let graph = self.shared.graph.borrow();
                    let node = &graph.nodes[key.0 as usize];
                    let row = node.inputs[key.1 as usize].clone();
                    (SharedString::from(format!("{}: {}", node.title, row.port.label)), row)
                };
                // A click on the resting text of a field puts the cursor there.
                let actions = RowActions { act: panel_act(state.clone(), self.actions.act.clone()), zoom: Rc::new(Cell::new(1.0)), ..self.actions.clone() };
                let kind = row.widget.clone()?;
                let value = row.value.clone();
                let ctx = RowCtx { row: &row, width: f32::from(column), key, kind: &kind, value: &value, state: Some(WidgetState::Area(state)), download: None, actions: &actions };
                let notes = rich::prompt_notes(&ctx, window, cx);
                let editor = rich::large_prompt(&ctx, window, cx);
                let named = row.named.clone().map(|n| {
                    let chips = super::controls::chips::chips(key, &n, f32::from(column) / f32::from(window.rem_size()) * tk::REM_PX, &actions, window, cx);
                    div().id(ElementId::NamedInteger("large-prompt-names".into(), u64::from(key.0))).flex_none().max_h(px_size(Size::LargePromptHeight) / 3.0).overflow_y_scroll().child(chips)
                });
                Some(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap(px_space(Space::Xs))
                        .child(
                            div()
                                .flex()
                                .justify_between()
                                .gap(px_space(Space::S))
                                .child(div().min_w_0().truncate().type_role(TypeRole::UiSmallStrong).child(title.clone()))
                                .children(notes),
                        )
                        .child(div().id(ElementId::NamedInteger("large-prompt-field".into(), u64::from(key.0))).role(Role::Group).aria_label(title).flex_1().min_h_0().flex().flex_col().child(editor))
                        .children(named)
                        .into_any_element(),
                )
            })
            .collect();
        let done = div()
            .id("large-prompt-done")
            .debug_selector(|| "large-prompt-done".into())
            .role(Role::Button)
            .aria_label("Close the prompt editor")
            .size(px_size(Size::Control))
            .flex()
            .items_center()
            .justify_center()
            .rounded(px_radius(Radius::Small))
            .cursor_pointer()
            .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Hover))))
            .child(icon(Icon::Close, Size::Icon, ColorRole::Muted))
            .on_click(cx.listener(|this, _, window, cx| this.close_large_prompt(window, cx)));
        Some(
            div()
                .absolute()
                .inset_0()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .child(
                    div()
                        .id("large-prompt")
                        .child(crate::tip::modal("large-prompt-mark"))
                        .debug_selector(|| "large-prompt".into())
                        .role(Role::Dialog)
                        .aria_label("Prompt editor")
                        .occlude()
                        .on_mouse_down_out(cx.listener(|this, e: &MouseDownEvent, window, cx| {
                            // The "@" list hangs out of the panel, and what a chip opens lies over it.
                            if !rich::list_covers(e.position, cx) && !crate::dialog::is_open(window, cx) {
                                this.close_large_prompt(window, cx);
                            }
                        }))
                        .w(width)
                        .h(height)
                        .p(px_space(Space::M))
                        .flex()
                        .flex_col()
                        .gap(px_space(Space::S))
                        .rounded(px_radius(Radius::Medium))
                        .bg(theme::color(ColorRole::SurfaceRaised))
                        .border_1()
                        .border_color(theme::color(ColorRole::Border))
                        .elevation(Elevation::Popup)
                        .text_color(theme::color(ColorRole::Foreground))
                        .child(div().flex().items_center().justify_between().child(div().type_role(TypeRole::Title).child("Prompts")).child(done))
                        .child(div().flex_1().min_h_0().flex().gap(px_space(Space::M)).children(columns)),
                )
                .into_any_element(),
        )
    }
}

/// What the resting text of a panel field asks for: the cursor, or the word there. A press on a chip is the canvas'.
fn panel_act(state: Entity<TextareaState>, canvas: Rc<dyn Fn(RowAct, &mut Window, &mut App)>) -> Rc<dyn Fn(RowAct, &mut Window, &mut App)> {
    Rc::new(move |act, window, cx| {
        if matches!(act, RowAct::Name(..)) {
            return canvas(act, window, cx);
        }
        if let RowAct::EditText(_, at, word) = act {
            window.focus(&state.read(cx).focus_handle(cx), cx);
            state.update(cx, |s, cx| {
                let range = super::controls::spot(&s.value(), at, word);
                s.set_selected_range(range, cx);
            });
        }
    })
}
