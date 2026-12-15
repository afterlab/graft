//! The control of a subgraph's String input: a line of text, several lines, or a dropdown whose options are
//! typed, renamed, put in order and removed here. One Apply is one step of the history, and what it changes
//! on the cards that run the subgraph is listed before it happens.

use gpui_kit::component::input::{Enter, Escape, Input, InputEvent, InputState, Paste};
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_graph::options::{Becomes, ChoiceOption, ControlPlan, TextControl, ValueChange, check_options, socket_control};
use graft_graph::{InterfacePort, Transaction};
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};
use graft_types::{Type, TypeExpr, WidgetHint};

use super::model::Socket;
use super::sockets::{SubSocket, socket_label};
use super::view::CanvasView;
use crate::chrome::icon_button;
use crate::icons::Icon;
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};
use crate::widgets::{modal, text_button};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shown {
    Line,
    Lines,
    Dropdown,
}

const SHOWN: [(Shown, &str); 3] = [(Shown::Line, "One line"), (Shown::Lines, "Several lines"), (Shown::Dropdown, "Dropdown")];

/// The field of one option.
struct Row {
    id: u64,
    /// The option it was when the dialog opened.
    was: Option<String>,
    field: Entity<InputState>,
    /// What the field showed then: the same text again is the same option (a one-line field drops the line
    /// breaks an option made elsewhere may have).
    filled: SharedString,
    _edits: Subscription,
}

impl Row {
    fn name(&self, cx: &App) -> String {
        let typed = self.field.read(cx).value();
        match &self.was {
            Some(was) if typed == self.filled => was.clone(),
            _ => typed.trim().to_owned(),
        }
    }
}

pub(super) struct ControlDialog {
    socket: SubSocket,
    label: Entity<InputState>,
    pub(super) shown: Shown,
    rows: Vec<Row>,
    /// The row that is the default.
    default: Option<u64>,
    /// The text the input has by default now, which the two text controls keep.
    text: Option<String>,
    next: u64,
    focus: FocusHandle,
    _label: Subscription,
}

impl ControlDialog {
    fn options(&self, cx: &App) -> Vec<ChoiceOption> {
        self.rows.iter().map(|r| ChoiceOption { name: r.name(cx), was: r.was.clone() }).collect()
    }

    fn default(&self, cx: &App) -> Option<String> {
        match self.shown {
            Shown::Dropdown => self.rows.iter().find(|r| Some(r.id) == self.default).map(|r| r.name(cx)),
            _ => self.text.clone(),
        }
    }
}

/// Whether a subgraph input can get one of these controls.
fn takes_options(port: &InterfacePort) -> bool {
    port.ty == TypeExpr::Concrete(Type::String) && matches!(port.widget, None | Some(WidgetHint::Text {} | WidgetHint::Prompt {} | WidgetHint::Select {}))
}

impl CanvasView {
    /// The String input of a subgraph that the row at `s` stands for.
    pub(super) fn text_socket(&self, s: Socket) -> Option<SubSocket> {
        let at = self.subgraph_socket(s).filter(|at| at.input)?;
        let doc = self.editor.doc();
        let port = doc.subgraphs.get(&at.sg)?.inputs.iter().find(|p| p.name == at.name)?;
        takes_options(port).then_some(at)
    }

    pub(super) fn open_control(&mut self, socket: SubSocket, window: &mut Window, cx: &mut Context<Self>) {
        let doc = self.editor.doc();
        let Some(port) = doc.subgraphs.get(&socket.sg).and_then(|s| s.inputs.iter().find(|p| p.name == socket.name)) else { return };
        let label = cx.new(|cx| InputState::new(window, cx).default_value(socket_label(&doc, &socket.sg, true, &socket.name)));
        let shown = match () {
            () if !port.constraints.choices.is_empty() => Shown::Dropdown,
            () if port.constraints.multiline => Shown::Lines,
            () => Shown::Line,
        };
        let text = port.default.as_ref().and_then(serde_json::Value::as_str).map(str::to_owned);
        let choices = port.constraints.choices.clone();
        let _label = cx.subscribe(&label, |_, _, _: &InputEvent, cx| cx.notify());
        let mut d = ControlDialog { socket, label, shown, rows: Vec::new(), default: None, text, next: 0, focus: cx.focus_handle(), _label };
        for (i, c) in choices.into_iter().enumerate() {
            let row = new_row(&mut d, &c, true, window, cx);
            d.rows.insert(i, row);
        }
        d.default = d.text.as_ref().and_then(|t| d.rows.iter().find(|r| r.was.as_ref() == Some(t))).map(|r| r.id);
        window.focus(&d.focus, cx);
        self.log(format_args!("control open {} {:?}", d.socket.name, d.shown));
        self.control = Some(d);
        cx.notify();
    }

    /// What Apply would do now; `Err` says in one sentence why it cannot be applied.
    pub(super) fn control_plan(&self, cx: &App) -> Result<ControlPlan, String> {
        let d = self.control.as_ref().ok_or("")?;
        let label = d.label.read(cx).value();
        if label.trim().is_empty() {
            return Err("The input needs a name.".to_owned());
        }
        let doc = self.editor.doc();
        let control = match d.shown {
            Shown::Line => TextControl::Line,
            Shown::Lines => TextControl::Lines,
            Shown::Dropdown => TextControl::Dropdown(d.options(cx)),
        };
        // Only a name that was changed is a new one (an input without a label shows its id in words).
        let label = label.trim();
        let label = (label != socket_label(&doc, &d.socket.sg, true, &d.socket.name)).then_some(label);
        socket_control(&doc, &d.socket.sg, &d.socket.name, label, &control, d.default(cx).as_deref())
    }

    pub(super) fn show_as(&mut self, shown: Shown, window: &mut Window, cx: &mut Context<Self>) {
        let Some(mut d) = self.control.take() else { return };
        d.shown = shown;
        if shown == Shown::Dropdown && d.rows.is_empty() {
            let row = new_row(&mut d, "", false, window, cx);
            d.default = Some(row.id);
            row.field.update(cx, |f, cx| f.focus(window, cx));
            d.rows.push(row);
        }
        self.control = Some(d);
        cx.notify();
    }

    /// A new option after row `after` (`None`: at the end), with the cursor in it.
    pub(super) fn add_option(&mut self, after: Option<usize>, window: &mut Window, cx: &mut Context<Self>) {
        let Some(mut d) = self.control.take() else { return };
        let row = new_row(&mut d, "", false, window, cx);
        row.field.update(cx, |f, cx| f.focus(window, cx));
        if d.rows.is_empty() {
            d.default = Some(row.id);
        }
        let at = after.map_or(d.rows.len(), |i| i + 1);
        d.rows.insert(at, row);
        self.control = Some(d);
        cx.notify();
    }

    pub(super) fn remove_option(&mut self, i: usize, window: &mut Window, cx: &mut Context<Self>) {
        let Some(d) = self.control.as_mut() else { return };
        let gone = d.rows.remove(i);
        if d.default == Some(gone.id) {
            d.default = d.rows.first().map(|r| r.id);
        }
        match d.rows.get(i).or(d.rows.last()) {
            Some(r) => r.field.update(cx, |f, cx| f.focus(window, cx)),
            None => window.focus(&d.focus, cx),
        }
        cx.notify();
    }

    pub(super) fn move_option(&mut self, i: usize, up: bool, cx: &mut Context<Self>) {
        let Some(d) = self.control.as_mut() else { return };
        let to = if up { i.checked_sub(1) } else { Some(i + 1).filter(|n| *n < d.rows.len()) };
        if let Some(to) = to {
            d.rows.swap(i, to);
            cx.notify();
        }
    }

    /// Makes row `i` the default, or (when it is) leaves the input without one.
    pub(super) fn default_option(&mut self, i: usize, cx: &mut Context<Self>) {
        let Some(d) = self.control.as_mut() else { return };
        let id = d.rows[i].id;
        d.default = (d.default != Some(id)).then_some(id);
        cx.notify();
    }

    /// Text pasted into the field of option `i`: several lines are one option each. False for one line,
    /// which the field takes as it is.
    pub(super) fn paste_options(&mut self, i: usize, text: &str, window: &mut Window, cx: &mut Context<Self>) -> bool {
        // The field is one line without tabs: a tab between two words becomes a space.
        let lines: Vec<String> = text.split(['\n', '\r', '\u{2028}', '\u{2029}']).map(|l| l.trim().replace('\t', " ")).filter(|l| !l.is_empty()).collect();
        if lines.len() < 2 {
            return false;
        }
        let Some(mut d) = self.control.take() else { return false };
        // An empty field takes the first line; the others follow it.
        let (mut at, mut rest) = (i + 1, lines.as_slice());
        if let Some(r) = d.rows.get(i).filter(|r| r.field.read(cx).value().trim().is_empty()) {
            r.field.update(cx, |f, cx| f.set_value(lines[0].clone(), window, cx));
            rest = &lines[1..];
        }
        for line in rest {
            let row = new_row(&mut d, line, false, window, cx);
            d.rows.insert(at, row);
            at += 1;
        }
        if let Some(r) = d.rows.get(at - 1) {
            r.field.update(cx, |f, cx| f.focus(window, cx));
        }
        self.control = Some(d);
        cx.notify();
        true
    }

    /// The row whose field has the cursor.
    fn option_at(&self, window: &Window, cx: &App) -> Option<usize> {
        self.control.as_ref()?.rows.iter().position(|r| r.field.read(cx).focus_handle(cx).is_focused(window))
    }

    pub(super) fn close_control(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let open = self.control.take().is_some();
        if open {
            window.focus(&self.focus, cx);
            cx.notify();
        }
        open
    }

    pub(super) fn apply_control(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Ok(plan) = self.control_plan(cx) else { return };
        let Some(d) = self.control.take() else { return };
        window.focus(&self.focus, cx);
        let doc = self.editor.doc();
        let before = doc.subgraphs.get(&d.socket.sg).and_then(|s| s.inputs.iter().find(|p| p.name == d.socket.name)).cloned();
        let label = format!("Change input {}", d.label.read(cx).value().trim());
        // Nothing changed: no step in the history.
        let after = plan.ops.iter().find_map(|op| match op {
            graft_graph::EditOp::SetSubgraphInterface { id, inputs, .. } if *id == d.socket.sg => inputs.iter().find(|p| p.name == plan.name).cloned(),
            _ => None,
        });
        if after == before {
            return cx.notify();
        }
        self.end_coalescing();
        self.log(format_args!("control {} {:?}", plan.name, d.shown));
        self.transact(Transaction { ops: plan.ops, label: Some(label), coalesce: None }, cx);
        if self.socket.as_ref() == Some(&d.socket) {
            self.socket = Some(SubSocket { name: plan.name, ..d.socket });
        }
        cx.notify();
    }

    /// "Join in Workflow has “Bo”: it becomes the default, “Ada”."
    fn change_line(&self, c: &ValueChange) -> String {
        let doc = self.editor.doc();
        let title = super::project::node_title(&self.editor, &doc, &c.scope, c.node.as_str()).unwrap_or_else(|| c.node.to_string());
        let place = format!("{title} in {}", self.editor.scope_title(&c.scope));
        let from = &c.from;
        match &c.to {
            Becomes::Renamed(to) => format!("{place} has “{from}”: it follows to “{to}”."),
            Becomes::Default(Some(to)) => format!("{place} has “{from}”: it becomes the default, “{to}”."),
            Becomes::Default(None) => format!("{place} has “{from}”: it is left without a choice."),
            Becomes::NewDefault(Some(to)) if from.is_empty() => format!("{place} has no choice of its own: it becomes the default, “{to}”."),
            Becomes::NewDefault(Some(to)) => format!("{place} uses the default: “{from}” becomes “{to}”."),
            Becomes::NewDefault(None) => format!("{place} uses the default, “{from}”: it is left without a choice."),
            Becomes::Stays => format!("{place} has “{from}”, which is not an option: it stays until you pick one."),
        }
    }

    /// The lines under the form: what is wrong, or what Apply changes elsewhere.
    pub(super) fn control_notes(&self, cx: &App) -> Result<Vec<String>, String> {
        let plan = self.control_plan(cx)?;
        Ok(plan.changes.iter().map(|c| self.change_line(c)).collect())
    }

    pub(super) fn control_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let d = self.control.as_ref()?;
        let notes = self.control_notes(cx);
        let small = |text: String, ink: ColorRole| div().type_role(TypeRole::UiSmall).text_color(theme::color(ink)).child(text);
        let line = |label: &'static str| div().flex().items_center().gap(px_space(Space::S)).child(div().w(px_size(Size::PropertiesLabelWidth)).flex_none().text_color(theme::color(ColorRole::Muted)).child(label));
        let shown = SHOWN.iter().map(|(s, label)| text_button(("control-shown", *s as usize), *label, d.shown == *s, true).on_click(cx.listener(move |this, _, window, cx| this.show_as(*s, window, cx))));
        let body = div()
            .flex()
            .flex_col()
            .gap(px_space(Space::M))
            .child(div().type_role(TypeRole::Title).child("Subgraph input"))
            .child(line("Name").child(div().flex_1().min_w_0().child(Input::new(&d.label))))
            .child(line("Shown as").child(div().flex().gap(px_space(Space::Xxs)).children(shown)))
            .when(d.shown == Shown::Dropdown, |b| b.child(self.options_element(d, cx)))
            .map(|b| match &notes {
                Err(why) => b.child(small(why.clone(), ColorRole::Warn)),
                Ok(lines) => {
                    // Used in many places: the first few by name, the rest by count.
                    const NAMED: usize = 6;
                    let more = lines.len().saturating_sub(NAMED);
                    b.children(lines.iter().take(NAMED).map(|l| small(l.clone(), ColorRole::Foreground)))
                        .when(more > 0, |b| b.child(small(format!("And {more} more."), ColorRole::Foreground)))
                }
            })
            .child(
                div()
                    .flex()
                    .justify_end()
                    .gap(px_space(Space::S))
                    .child(text_button("control-cancel", "Cancel", false, true).on_click(cx.listener(|this, _, window, cx| {
                        this.close_control(window, cx);
                    })))
                    .child(
                        text_button("control-apply", "Apply", notes.is_ok(), notes.is_ok())
                            .border_1()
                            .border_color(theme::color(if notes.is_ok() { ColorRole::Accent } else { ColorRole::Border }))
                            .when(notes.is_ok(), |b| b.on_click(cx.listener(|this, _, window, cx| this.apply_control(window, cx)))),
                    ),
            );
        let dialog = modal("socket-control", 2.0, body)
            .key_context("CanvasMenu")
            .track_focus(&d.focus)
            .capture_action(cx.listener(|this, _: &Escape, window, cx| {
                this.close_control(window, cx);
                cx.stop_propagation();
            }))
            .capture_action(cx.listener(|this, e: &Enter, window, cx| {
                cx.stop_propagation();
                this.control_enter(e.secondary, window, cx);
            }))
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                match e.keystroke.key.as_str() {
                    "escape" => {
                        this.close_control(window, cx);
                    }
                    "enter" => this.control_enter(true, window, cx),
                    _ => return,
                }
                cx.stop_propagation();
            }))
            .capture_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                // Alt+Up and Alt+Down move the option with the cursor, as they move a socket on the canvas.
                let up = match e.keystroke.key.as_str() {
                    "up" => true,
                    "down" => false,
                    _ => return,
                };
                if let Some(i) = this.option_at(window, cx).filter(|_| e.keystroke.modifiers.alt) {
                    this.move_option(i, up, cx);
                    cx.stop_propagation();
                }
            }));
        Some(dialog.into_any_element())
    }

    /// Enter: the next option, a new one after the last; elsewhere, and with Ctrl, Apply.
    fn control_enter(&mut self, apply: bool, window: &mut Window, cx: &mut Context<Self>) {
        let at = self.option_at(window, cx).filter(|_| !apply);
        let Some(i) = at else { return self.apply_control(window, cx) };
        let rows = self.control.as_ref().map_or(&[][..], |d| d.rows.as_slice());
        match rows.get(i + 1) {
            Some(next) => next.field.clone().update(cx, |f, cx| f.focus(window, cx)),
            None if !rows[i].name(cx).is_empty() => self.add_option(Some(i), window, cx),
            None => {}
        }
    }

    fn options_element(&self, d: &ControlDialog, cx: &mut Context<Self>) -> AnyElement {
        let options = d.options(cx);
        // The first option that is refused shows which one it is.
        let bad = (1..=options.len()).find(|n| check_options(&options[..*n]).is_err()).map(|n| n - 1);
        let last = d.rows.len().saturating_sub(1);
        let rows = d.rows.iter().enumerate().map(|(i, r)| {
            let is_default = d.default == Some(r.id);
            let tip = |text: &'static str| move |window: &mut Window, cx: &mut App| Tooltip::new(text).build(window, cx);
            let ring = div().size(px_size(Size::IconSmall)).rounded_full().border_1().border_color(theme::color(if is_default { ColorRole::Foreground } else { ColorRole::Muted })).flex().items_center().justify_center();
            let dot = div().size(px_size(Size::NodeChangedDot)).rounded_full().bg(theme::color(ColorRole::Foreground));
            div()
                .id(("control-option", r.id))
                .flex()
                .items_center()
                .gap(px_space(Space::Xs))
                .child(
                    div()
                        .id(("control-default", r.id))
                        .role(Role::RadioButton)
                        .aria_label("Default")
                        .size(px_size(Size::Control))
                        .flex_none()
                        .flex()
                        .items_center()
                        .justify_center()
                        .cursor_pointer()
                        .child(ring.when(is_default, |d| d.child(dot)))
                        .tooltip(tip(if is_default { "The default" } else { "Make it the default" }))
                        .on_click(cx.listener(move |this, _, _, cx| this.default_option(i, cx))),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .rounded(px_radius(Radius::Medium))
                        .when(bad == Some(i), |d| d.border_1().border_color(theme::color(ColorRole::Warn)))
                        .capture_action(cx.listener(move |this, _: &Paste, window, cx| {
                            let text = cx.read_from_clipboard().and_then(|c| c.text()).unwrap_or_default();
                            if this.paste_options(i, &text, window, cx) {
                                cx.stop_propagation();
                            }
                        }))
                        .child(Input::new(&r.field)),
                )
                .child(icon_button(("control-up", r.id), Icon::CaretUp, false, i > 0).tooltip(tip("Move up (Alt+Up)")).when(i > 0, |b| b.on_click(cx.listener(move |this, _, _, cx| this.move_option(i, true, cx)))))
                .child(icon_button(("control-down", r.id), Icon::CaretDown, false, i < last).tooltip(tip("Move down (Alt+Down)")).when(i < last, |b| b.on_click(cx.listener(move |this, _, _, cx| this.move_option(i, false, cx)))))
                .child(icon_button(("control-remove", r.id), Icon::Close, false, true).tooltip(tip("Remove")).on_click(cx.listener(move |this, _, window, cx| this.remove_option(i, window, cx))))
        });
        div()
            .flex()
            .flex_col()
            .gap(px_space(Space::Xs))
            .child(div().id("control-options").flex().flex_col().gap(px_space(Space::Xxs)).max_h(px_size(Size::ListRow) * tk::canvas::PALETTE_ROWS as f32).overflow_y_scroll().children(rows))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px_space(Space::S))
                    .child(text_button("control-add", "Add option", false, true).on_click(cx.listener(|this, _, window, cx| this.add_option(None, window, cx))))
                    .child(div().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Faint)).child("A pasted list becomes one option per line.")),
            )
            .into_any_element()
    }
}

fn new_row(d: &mut ControlDialog, text: &str, was: bool, window: &mut Window, cx: &mut Context<CanvasView>) -> Row {
    let field = cx.new(|cx| InputState::new(window, cx).default_value(text.to_owned()));
    let filled = field.read(cx).value();
    let _edits = cx.subscribe(&field, |_, _, _: &InputEvent, cx| cx.notify());
    d.next += 1;
    Row { id: d.next, was: was.then(|| text.to_owned()), field, filled, _edits }
}
