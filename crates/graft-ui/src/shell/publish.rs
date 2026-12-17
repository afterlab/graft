//! Shell side of publishing: the rows editor of HTTP request's fields, and the one question before the first run of a
//! workflow from someone else that sends to the network (which sites; Run or Cancel; asked once, by workflow id and
//! sites, see `graft_core::PublishTrust`).

use super::*;
use crate::canvas::InputTarget;
use crate::fields_editor::{FieldsEditor, FieldsEvent};
use crate::widgets::{modal, text_button};

/// What waits on the answer: the run that was asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Resume {
    Run,
    RunToHere,
    UntilCancelled,
}

pub(crate) struct PublishAsk {
    sites: Vec<String>,
    title: String,
    doc: Arc<graft_graph::GraphDoc>,
    resume: Resume,
}

impl Shell {
    /// The rows editor for the fields of one HTTP request node.
    pub(super) fn open_fields_editor(
        &mut self,
        target: InputTarget,
        node: String,
        text: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let editor = cx.new(|cx| FieldsEditor::new(node, &text, window, cx));
        self._fields_subscription = Some(cx.subscribe_in(
            &editor,
            window,
            move |this, _, event: &FieldsEvent, window, cx| {
                if let FieldsEvent::Save(text) = event {
                    let (target, text) = (target.clone(), text.clone());
                    this.graph_do(cx, |c, cx| c.apply_fields(&target, text, cx));
                }
                this.close_fields_editor(window, cx);
            },
        ));
        editor.update(cx, |e, cx| e.focus_first(window, cx));
        self.fields_editor = Some(editor);
        cx.notify();
    }

    pub(crate) fn close_fields_editor(
        &mut self,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> bool {
        if self.fields_editor.take().is_none() {
            return false;
        }
        self._fields_subscription = None;
        self.focus_canvas(window, cx);
        cx.notify();
        true
    }

    /// Before a Run from the window: true when the question is asked instead (the run waits for the answer).
    pub(crate) fn publish_gate(&mut self, resume: Resume, cx: &mut Context<Self>) -> bool {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return false;
        };
        let (doc, title) = self.panels.graph().read(cx).current_workflow();
        let sites = engine.publish_trust().before_run(&doc);
        if sites.is_empty() {
            return false;
        }
        let title = if title.is_empty() {
            "This workflow".to_owned()
        } else {
            title
        };
        self.publish_ask = Some(PublishAsk {
            sites,
            title,
            doc,
            resume,
        });
        self.publish_focus = true;
        cx.notify();
        true
    }

    /// Escape or Cancel: nothing runs. False when the question is not open.
    pub(crate) fn publish_cancel(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        if self.publish_ask.take().is_none() {
            return false;
        }
        self.focus_canvas(window, cx);
        cx.notify();
        true
    }

    /// Run: these sites are allowed for this workflow from now on, and the run goes on.
    pub(crate) fn publish_allow(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(ask) = self.publish_ask.take() else {
            return;
        };
        if let Some(engine) = self.bridge.read(cx).engine() {
            engine.publish_trust().allow(&ask.doc);
        }
        self.focus_canvas(window, cx);
        match ask.resume {
            Resume::Run => self.run_graph(cx),
            Resume::RunToHere => self.run_to_selected(cx),
            Resume::UntilCancelled => self.run_until_cancelled(cx),
        }
        cx.notify();
    }

    /// The question, while it is open.
    pub(crate) fn publish_dialog(&self, cx: &mut Context<Self>) -> Option<Stateful<Div>> {
        let ask = self.publish_ask.as_ref()?;
        let line = |text: String, ink: tk::ColorRole| {
            div()
                .type_role(tk::TypeRole::Ui)
                .text_color(theme::color(ink))
                .child(text)
        };
        let sites = ask.sites.iter().map(|s| {
            div()
                .type_role(tk::TypeRole::Value)
                .text_color(theme::color(tk::ColorRole::Foreground))
                .child(s.clone())
        });
        let body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(div().type_role(tk::TypeRole::Title).child(format!("{} will send to these sites", ask.title)))
            .child(line("This workflow came from outside this computer and sends pictures or data over the network. It will contact:".into(), tk::ColorRole::Muted))
            .child(div().flex().flex_col().gap(theme::px_space(tk::Space::Xxs)).pl(theme::px_space(tk::Space::S)).children(sites))
            .child(line("A key from Preferences > Variables goes only to the sites its \"Only send to\" names. You are asked once for this workflow, until its addresses change.".into(), tk::ColorRole::Muted))
            .child(
                div()
                    .flex()
                    .justify_end()
                    .gap(theme::px_space(tk::Space::S))
                    .pt(theme::px_space(tk::Space::S))
                    .child(text_button("publish-cancel", "Cancel", false, true).on_click(cx.listener(|this, _, window, cx| {
                        this.publish_cancel(window, cx);
                    })))
                    .child(
                        text_button("publish-run", "Run", true, true)
                            .border_1()
                            .border_color(theme::color(tk::ColorRole::Accent))
                            .on_click(cx.listener(|this, _, window, cx| this.publish_allow(window, cx))),
                    ),
            );
        Some(modal("publish-ask", 1.8, body))
    }
}
