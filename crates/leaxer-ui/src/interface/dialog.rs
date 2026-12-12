//! The dialog entity: a floating, non-modal window (no scrim), so nodes can still be selected on the
//! canvas while it is open; the "Expose from selection" lists follow that selection.

use gpui_kit::component::input::{Input, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use leaxer_graph::{EditOp, InterfaceInput, InterfaceOutput, RecipeMeta};
use leaxer_tokens as tk;

use crate::canvas::{CanvasView, InterfaceState};
use crate::chrome::{self, icon_button};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, section_title, text_button};

#[derive(Clone, Debug)]
pub enum InterfaceEvent {
    Closed,
}

pub struct InterfaceDialog {
    graph: Entity<CanvasView>,
    focus: FocusHandle,
    slug: Entity<InputState>,
    description: Entity<InputState>,
    publish: bool,
    /// The recipe the two fields were last filled from; they refill when the document's changes.
    synced: Option<Option<RecipeMeta>>,
    problem: Option<String>,
    _graph_subscription: Subscription,
}

impl EventEmitter<InterfaceEvent> for InterfaceDialog {}

impl Focusable for InterfaceDialog {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

/// `[a-z0-9_]+`, the slug the MCP tool name `recipe_<slug>` is built from.
fn valid_slug(slug: &str) -> bool {
    !slug.is_empty() && slug.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

impl InterfaceDialog {
    pub fn new(graph: Entity<CanvasView>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let slug = cx.new(|cx| InputState::new(window, cx).placeholder("recipe_name"));
        let description = cx.new(|cx| InputState::new(window, cx).placeholder("What the recipe does"));
        let subscription = cx.observe(&graph, |_, _, cx| cx.notify());
        Self { graph, focus: cx.focus_handle(), slug, description, publish: true, synced: None, problem: None, _graph_subscription: subscription }
    }

    fn edit(&mut self, ops: Vec<EditOp>, label: String, cx: &mut Context<Self>) {
        let ok = self.graph.update(cx, |canvas, cx| canvas.edit_interface(ops, &label, cx));
        self.problem = (!ok).then(|| format!("{label}: the document refused the edit"));
        cx.notify();
    }

    fn expose_input(&mut self, input: &InterfaceInput, cx: &mut Context<Self>) {
        let label = format!("Expose input {}", input.port.name);
        self.edit(vec![EditOp::ExposeInput { input: input.clone() }], label, cx);
    }

    fn expose_output(&mut self, output: &InterfaceOutput, cx: &mut Context<Self>) {
        let label = format!("Expose output {}", output.name);
        self.edit(vec![EditOp::ExposeOutput { output: output.clone() }], label, cx);
    }

    fn save_recipe(&mut self, cx: &mut Context<Self>) {
        let slug = self.slug.read(cx).value().trim().to_owned();
        if !valid_slug(&slug) {
            self.problem = Some("A recipe slug uses a-z, 0-9 and _ only.".to_owned());
            cx.notify();
            return;
        }
        let description = self.description.read(cx).value().trim().to_owned();
        let recipe = RecipeMeta { slug, description, publish: self.publish };
        let ok = self.graph.update(cx, |canvas, cx| canvas.set_recipe(Some(recipe), cx));
        self.problem = (!ok).then(|| "The document refused the recipe.".to_owned());
        cx.notify();
    }

    fn remove_recipe(&mut self, cx: &mut Context<Self>) {
        let ok = self.graph.update(cx, |canvas, cx| canvas.set_recipe(None, cx));
        self.problem = (!ok).then(|| "The document refused the edit.".to_owned());
        cx.notify();
    }

    /// Fill the recipe fields from the document when its recipe changed (open, undo, redo).
    fn sync(&mut self, state: &InterfaceState, window: &mut Window, cx: &mut Context<Self>) {
        if self.synced.as_ref() == Some(&state.recipe) {
            return;
        }
        let (slug, description, publish) = state.recipe.as_ref().map_or((String::new(), String::new(), true), |r| (r.slug.clone(), r.description.clone(), r.publish));
        self.slug.update(cx, |s, cx| s.set_value(slug, window, cx));
        self.description.update(cx, |s, cx| s.set_value(description, window, cx));
        self.publish = publish;
        self.synced = Some(state.recipe.clone());
    }

    fn row(&self, name: String, detail: String, action: impl IntoElement) -> Div {
        div()
            .w_full()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(div().flex_none().type_role(tk::TypeRole::Value).child(name))
            .child(div().flex_1().min_w_0().truncate().type_role(tk::TypeRole::Ui).text_color(theme::color(tk::ColorRole::Muted)).child(detail))
            .child(action)
    }

    fn lists(&self, state: &InterfaceState, cx: &mut Context<Self>) -> Div {
        let gap = theme::px_space(tk::Space::S);
        let mut body = div().flex().flex_col().gap(gap);
        body = body.child(section_title(format!("Inputs ({})", state.interface.inputs.len())));
        if state.interface.inputs.is_empty() {
            body = body.child(hint("Nothing exposed yet. Select nodes and expose their inputs below."));
        }
        for (ix, input) in state.interface.inputs.iter().enumerate() {
            let name = input.port.name.clone();
            let binds = input.bind.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ");
            let remove = text_button(("iface-unexpose-in", ix), "Remove", false, state.root).on_click(cx.listener(move |this, _, _, cx| {
                this.edit(vec![EditOp::UnexposeInput { name: name.clone() }], format!("Remove input {name}"), cx);
            }));
            let label = input.port.label.clone().unwrap_or_else(|| input.port.name.to_string());
            body = body.child(self.row(input.port.name.to_string(), format!("{label}  \u{2192} {binds}  ({})", input.port.ty), remove));
        }
        body = body.child(section_title(format!("Outputs ({})", state.interface.outputs.len())));
        if state.interface.outputs.is_empty() {
            body = body.child(hint("No outputs exposed."));
        }
        for (ix, output) in state.interface.outputs.iter().enumerate() {
            let name = output.name.clone();
            let remove = text_button(("iface-unexpose-out", ix), "Remove", false, state.root).on_click(cx.listener(move |this, _, _, cx| {
                this.edit(vec![EditOp::UnexposeOutput { name: name.clone() }], format!("Remove output {name}"), cx);
            }));
            body = body.child(self.row(output.name.to_string(), format!("from {}", output.from), remove));
        }
        body = body.child(section_title("Expose from selection"));
        if !state.root {
            body = body.child(hint("Open the root graph to edit its interface."));
        } else if state.input_candidates.is_empty() && state.output_candidates.is_empty() {
            body = body.child(hint("Select one or more nodes on the canvas to list the inputs and outputs they could expose."));
        }
        for (ix, input) in state.input_candidates.iter().enumerate() {
            let candidate = input.clone();
            let add = text_button(("iface-expose-in", ix), "Expose", false, true).on_click(cx.listener(move |this, _, _, cx| this.expose_input(&candidate, cx)));
            body = body.child(self.row(input.port.name.to_string(), format!("input of {}  ({})", input.bind[0].node, input.port.ty), add));
        }
        for (ix, output) in state.output_candidates.iter().enumerate() {
            let candidate = output.clone();
            let add = text_button(("iface-expose-out", ix), "Expose", false, true).on_click(cx.listener(move |this, _, _, cx| this.expose_output(&candidate, cx)));
            body = body.child(self.row(output.name.to_string(), format!("output of {}", output.from.node), add));
        }
        body
    }

    fn recipe_section(&self, state: &InterfaceState, cx: &mut Context<Self>) -> Div {
        let gap = theme::px_space(tk::Space::S);
        let status = match &state.recipe {
            Some(r) if r.publish => chip(format!("published as recipe_{}", r.slug), tk::ColorRole::Ok),
            Some(_) => chip("saved, not published", tk::ColorRole::Muted),
            None => chip("not a recipe", tk::ColorRole::Faint),
        };
        let field = |input: &Entity<InputState>| div().flex_1().min_w_0().child(Input::new(input));
        div()
            .flex()
            .flex_col()
            .gap(gap)
            .child(section_title("Recipe"))
            .child(div().flex().items_center().gap(gap).child(status))
            .child(div().flex().items_center().gap(gap).child(div().w(theme::px_size(tk::Size::PropertiesLabelWidth)).child("Slug")).child(field(&self.slug)))
            .child(div().flex().items_center().gap(gap).child(div().w(theme::px_size(tk::Size::PropertiesLabelWidth)).child("Description")).child(field(&self.description)))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(gap)
                    .child(text_button("iface-publish", "Publish", self.publish, true).on_click(cx.listener(|this, _, _, cx| {
                        this.publish = !this.publish;
                        cx.notify();
                    })))
                    .child(text_button("iface-save-recipe", if state.recipe.is_some() { "Update recipe" } else { "Publish recipe" }, false, state.root).on_click(cx.listener(|this, _, _, cx| this.save_recipe(cx))))
                    .when(state.recipe.is_some(), |d| d.child(text_button("iface-remove-recipe", "Remove recipe", false, state.root).on_click(cx.listener(|this, _, _, cx| this.remove_recipe(cx))))),
            )
    }
}

fn hint(text: &str) -> Div {
    div().type_role(tk::TypeRole::Ui).text_color(theme::color(tk::ColorRole::Faint)).child(text.to_owned())
}

impl Render for InterfaceDialog {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let state = self.graph.read(cx).interface_state();
        self.sync(&state, window, cx);
        let title = div()
            .flex_none()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .px(theme::px_space(tk::Space::M))
            .h(chrome::title_bar_height())
            .border_b_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .child(icon(Icon::Stack, tk::Size::Icon, tk::ColorRole::Muted))
            .child(div().flex_1().type_role(tk::TypeRole::Title).child("Interface and recipe"))
            .child(icon_button("interface-close", Icon::Close, false, true).on_click(cx.listener(|_, _, _, cx| cx.emit(InterfaceEvent::Closed))));
        let body = div()
            .id("interface-body")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .p(theme::px_space(tk::Space::M))
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .child(self.lists(&state, cx))
            .child(self.recipe_section(&state, cx))
            .children(self.problem.clone().map(|p| div().text_color(theme::color(tk::ColorRole::Error)).child(p)));
        div()
            .id("interface-dialog")
            .track_focus(&self.focus)
            .absolute()
            .left(theme::px_space(tk::Space::L))
            .top(chrome::title_bar_height() + theme::px_space(tk::Space::S))
            .max_h(theme::px_size(tk::Size::PanelMinWidth) * 3.0)
            .w(theme::px_size(tk::Size::PanelMinWidth) * 1.9)
            .max_w_full()
            .flex()
            .flex_col()
            .rounded(theme::px_radius(tk::Radius::Large))
            .overflow_hidden()
            .border_1()
            .border_color(theme::color(tk::ColorRole::BorderHover))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .elevation(tk::Elevation::Dialog)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .occlude()
            .child(title)
            .child(body)
    }
}
