//! The interface and recipe dialog (Graph menu): the inputs and outputs the graph exposes to
//! recipes, MCP recipe tools and `graft run`, exposing the selected node's ports, and publishing
//! the graph as a recipe. This dialog is the only place the interface is edited.

use gpui_kit::*;
use graft_tokens as tk;

use crate::canvas::CanvasView;
use crate::dialog::{Dialog, While, Width};
use crate::shell::Shell;
use crate::theme::{self, StyledExt};
use crate::widgets::text_button;

pub struct InterfaceDialog {
    canvas: Entity<CanvasView>,
    held: While,
    _observe: Subscription,
}

impl InterfaceDialog {
    pub fn new(canvas: Entity<CanvasView>, cx: &mut Context<Self>) -> Self {
        let observe = cx.observe(&canvas, |_, _, cx| cx.notify());
        Self {
            canvas,
            held: While::default(),
            _observe: observe,
        }
    }
}

fn section(title: &'static str) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xs))
        .child(
            div()
                .type_role(tk::TypeRole::RowTitle)
                .text_color(theme::color(tk::ColorRole::Foreground))
                .child(title),
        )
}

fn row(name: String, detail: String) -> Div {
    div()
        .h(theme::px_size(tk::Size::Control))
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .child(div().type_role(tk::TypeRole::Ui).child(name))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .truncate()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(detail),
        )
}

impl Render for InterfaceDialog {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let held = self.held.open(true, window, cx);
        let v = self.canvas.read(cx).interface_view();
        let mut inputs = div().flex().flex_col();
        for (i, (id, name, detail)) in v.inputs.iter().enumerate() {
            let n = id.clone();
            inputs = inputs.child(row(name.clone(), detail.clone()).child(
                text_button(("if-rm-in", i), "Remove", false, true).on_click(cx.listener(
                    move |this, _, _, cx| {
                        let n = n.clone();
                        this.canvas.update(cx, |c, cx| c.unexpose_input(&n, cx));
                    },
                )),
            ));
        }
        if v.inputs.is_empty() {
            inputs = inputs.child(
                div()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Faint))
                    .child("None"),
            );
        }
        let mut outputs = div().flex().flex_col();
        for (i, (id, name, detail)) in v.outputs.iter().enumerate() {
            let n = id.clone();
            outputs = outputs.child(row(name.clone(), detail.clone()).child(
                text_button(("if-rm-out", i), "Remove", false, true).on_click(cx.listener(
                    move |this, _, _, cx| {
                        let n = n.clone();
                        this.canvas.update(cx, |c, cx| c.unexpose_output(&n, cx));
                    },
                )),
            ));
        }
        if v.outputs.is_empty() {
            outputs = outputs.child(
                div()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Faint))
                    .child("None"),
            );
        }
        let selected = match &v.node {
            None => div()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Faint))
                .child(match &v.inside {
                    None => "Select a node to expose its ports.".to_owned(),
                    Some(title) => format!(
                        "Leave {title} and select a node of the workflow to expose its ports."
                    ),
                }),
            Some(node) => {
                // One line per side: "Expose input" then a button per port label.
                let line = |label: &'static str| {
                    div()
                        .w_full()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(theme::px_space(tk::Space::Xs))
                        .child(
                            div()
                                .type_role(tk::TypeRole::UiSmall)
                                .text_color(theme::color(tk::ColorRole::Muted))
                                .child(label),
                        )
                };
                let mut ins = line("Expose input");
                for (i, (id, label)) in v.expose_in.iter().enumerate() {
                    let port = id.clone();
                    ins = ins.child(
                        text_button(("if-ex-in", i), label.clone(), false, true).on_click(
                            cx.listener(move |this, _, _, cx| {
                                let port = port.clone();
                                this.canvas.update(cx, |c, cx| c.expose_input(&port, cx));
                            }),
                        ),
                    );
                }
                let mut outs = line("Expose output");
                for (i, (id, label)) in v.expose_out.iter().enumerate() {
                    let port = id.clone();
                    outs = outs.child(
                        text_button(("if-ex-out", i), label.clone(), false, true).on_click(
                            cx.listener(move |this, _, _, cx| {
                                let port = port.clone();
                                this.canvas.update(cx, |c, cx| c.expose_output(&port, cx));
                            }),
                        ),
                    );
                }
                div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(div().type_role(tk::TypeRole::Ui).child(node.clone()))
                    .children((!v.expose_in.is_empty()).then_some(ins))
                    .children((!v.expose_out.is_empty()).then_some(outs))
            }
        };
        let published = v.recipe.as_ref().is_some_and(|r| r.1);
        let recipe_line = match &v.recipe {
            Some((slug, true)) => format!("Published as {slug}"),
            Some((slug, false)) => format!("{slug}, not published"),
            None => "Not published".to_owned(),
        };
        let recipe = div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .flex_1()
                    .type_role(tk::TypeRole::Ui)
                    .child(recipe_line),
            )
            .child(
                text_button(
                    "if-publish",
                    if published {
                        "Unpublish"
                    } else {
                        "Publish recipe"
                    },
                    published,
                    true,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.canvas
                        .update(cx, |c, cx| c.publish_recipe(!published, cx));
                })),
            );
        let inside = v.inside.as_ref().map(|title| {
            div()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(format!("This is the interface of the whole workflow. The inputs and outputs of {title} are on its Subgraph inputs and Subgraph outputs cards."))
        });
        let empty = (v.inputs.is_empty() && v.outputs.is_empty()).then(|| {
            div()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child("A recipe needs at least one exposed output.")
        });
        held.map(|held| {
            Dialog::new(
                "interface-dialog",
                format!("Interface and recipe: {}", v.title),
                &held,
            )
            .width(Width::Medium)
            .children(inside)
            .child(section("Inputs").child(inputs))
            .child(section("Outputs").child(outputs))
            .child(section("Selected node").child(selected))
            .child(section("Recipe").child(recipe))
            .children(empty)
            .cancel(
                "Close",
                cx.listener(|_, _: &(), _, cx| cx.emit(InterfaceEvent::Closed)),
            )
        })
        .map_or_else(|| div().into_any_element(), IntoElement::into_any_element)
    }
}

pub enum InterfaceEvent {
    Closed,
}

impl EventEmitter<InterfaceEvent> for InterfaceDialog {}

impl Shell {
    pub(crate) fn show_interface(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.interface.is_some() {
            return;
        }
        let canvas = self.panels.graph().clone();
        let dialog = cx.new(|cx| InterfaceDialog::new(canvas, cx));
        cx.subscribe_in(
            &dialog,
            window,
            |this, _, _: &InterfaceEvent, window, cx| this.close_interface(window, cx),
        )
        .detach();
        self.interface = Some(dialog);
        cx.notify();
    }

    pub(crate) fn close_interface(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.interface = None;
        self.focus_canvas(window, cx);
        cx.notify();
    }
}
