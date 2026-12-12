//! The approval modal and the remembered-approvals list.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;

use super::center::{ApprovalCenter, Choice};
use super::text::describe;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{key_value, modal, section_title, text_button};

impl ApprovalCenter {
    fn choice_button(&self, id: &'static str, label: &str, choice: Choice, cx: &mut Context<Self>) -> Stateful<Div> {
        let active = self.choice == choice;
        let approve = choice == Choice::Approve;
        text_button(id, label.to_owned(), active, true)
            .border_1()
            .border_color(theme::color(if active { tk::ColorRole::Accent } else { tk::ColorRole::Border }))
            .on_click(cx.listener(move |this, _, _, cx| this.answer(approve, cx)))
    }

    fn render_request(&mut self, cx: &mut Context<Self>) -> Option<Stateful<Div>> {
        let req = self.queue.first()?.clone();
        let text = describe(&req);
        let mut body = div().flex().flex_col().gap(theme::px_space(tk::Space::S)).child(
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(icon(Icon::Warning, tk::Size::IconLarge, tk::ColorRole::Warn))
                .child(div().type_role(tk::TypeRole::Title).child(text.title.clone()))
                .child(div().flex_1())
                .when(self.queue.len() > 1, |d| {
                    d.child(div().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(format!("1 of {}", self.queue.len())))
                }),
        );
        for (label, value) in text.lines {
            body = body.child(key_value(label, value));
        }
        if let Some(url) = text.link.clone() {
            body = body.child(
                div().flex().child(text_button("approval-open-link", "Open the licence and terms page".to_owned(), false, true).on_click(move |_, _, cx| cx.open_url(&url))),
            );
        }
        body = body.child(div().text_color(theme::color(tk::ColorRole::Warn)).child(text.risk));
        let remember = self.remember;
        let check = div()
            .id("approval-remember")
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .cursor_pointer()
            .on_click(cx.listener(|this, _, _, cx| {
                this.remember = !this.remember;
                cx.notify();
            }))
            .child(
                div()
                    .size(theme::px_size(tk::Size::IconSmall))
                    .flex_none()
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded(theme::px_radius(tk::Radius::Small))
                    .border_1()
                    .border_color(theme::color(if remember { tk::ColorRole::Accent } else { tk::ColorRole::BorderHover }))
                    .bg(theme::color(if remember { tk::ColorRole::Accent } else { tk::ColorRole::Field }))
                    .when(remember, |d| d.child(icon(Icon::Check, tk::Size::IconSmall, tk::ColorRole::OnAccent))),
            )
            .child(div().text_color(theme::color(tk::ColorRole::Muted)).child("Remember this approval (applies when you choose Approve)"));
        let buttons = div()
            .flex()
            .justify_end()
            .gap(theme::px_space(tk::Space::S))
            .child(self.choice_button("approval-deny", "Deny", Choice::Deny, cx))
            .child(self.choice_button("approval-approve", text.approve_label, Choice::Approve, cx));
        let dialog = body.child(check).child(buttons);
        Some(
            modal("approval-modal", 1.6, dialog)
                .key_context("Approvals")
                .track_focus(&self.focus)
                .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| {
                    match event.keystroke.key.as_str() {
                        "escape" => this.answer(false, cx),
                        "enter" => {
                            let approve = this.choice == Choice::Approve;
                            this.answer(approve, cx);
                        }
                        "left" | "right" | "tab" => {
                            this.choice = if this.choice == Choice::Deny { Choice::Approve } else { Choice::Deny };
                            cx.notify();
                        }
                        _ => {}
                    }
                    cx.stop_propagation();
                })),
        )
    }

    fn render_settings(&mut self, cx: &mut Context<Self>) -> Stateful<Div> {
        let mut list = div().flex().flex_col().gap(theme::px_space(tk::Space::Xs));
        if self.remembered.is_empty() {
            list = list.child(div().text_color(theme::color(tk::ColorRole::Muted)).child("Nothing is remembered. Approvals you tick \"Remember\" for appear here."));
        }
        for (ix, item) in self.remembered.iter().enumerate() {
            let (kind, hash) = (item.kind, item.subject_hash.clone());
            list = list.child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .child(div().overflow_hidden().text_ellipsis().whitespace_nowrap().child(item.summary.clone()))
                            .child(
                                div()
                                    .type_role(tk::TypeRole::UiSmall)
                                    .text_color(theme::color(tk::ColorRole::Faint))
                                    .child(format!("{} - {}", item.kind, item.decided_at)),
                            ),
                    )
                    .child(
                        text_button(("approval-forget", ix), "Forget", false, true)
                            .on_click(cx.listener(move |this, _, _, cx| this.forget(kind, &hash, cx))),
                    ),
            );
        }
        let body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(section_title("Remembered approvals"))
            .child(list)
            .child(
                div()
                    .flex()
                    .justify_end()
                    .child(text_button("approval-settings-close", "Close", false, true).on_click(cx.listener(|this, _, _, cx| this.close_settings(cx)))),
            );
        modal("approval-settings", 1.6, body)
    }
}

impl Render for ApprovalCenter {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let request = self.render_request(cx);
        let open = request.is_some();
        if open && !self.was_open {
            let focus = self.focus.clone();
            cx.defer_in(window, move |_, window, cx| window.focus(&focus, cx));
        }
        self.was_open = open;
        match request {
            Some(dialog) => div().absolute().inset_0().child(dialog).into_any_element(),
            None if self.settings => div().absolute().inset_0().child(self.render_settings(cx)).into_any_element(),
            None => div().into_any_element(),
        }
    }
}
