//! The approval dialog. Remembered approvals are listed (and forgotten) in Preferences > Agents and Approvals.

use gpui_kit::*;
use graft_core::ApprovalKind;
use graft_tokens as tk;

use super::center::ApprovalCenter;
use super::text::{describe, takes_away};
use crate::dialog::{Dialog, Width};
use crate::icons::{Icon, icon};
use crate::theme;
use crate::widgets::{self, key_value, text_button};

impl ApprovalCenter {
    fn request_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Option<Dialog> {
        let request = self.first().cloned();
        let id = request.as_ref().map(|r| r.id.clone());
        if self.shown != id {
            // The next request starts on its own safe button, not where the last answer was given.
            self.held.renew(cx);
            self.shown = id;
        }
        let held = self.held.open(request.is_some(), window, cx)?;
        let request = request?;
        let text = describe(&request);
        // Enter downloads what a plugin or an agent asked for (the dialog shows its size, source and licence);
        // everything else starts on Deny.
        let cautious = !matches!(request.kind, ApprovalKind::Download { .. });
        let note = text.note.map(|note| {
            div()
                .debug_selector(|| "approval-note".into())
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(note)
        });
        let risks = text.risks.into_iter().map(|risk| {
            div()
                .debug_selector(|| "approval-risk".into())
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(div().flex_none().child(icon(
                    Icon::Warning,
                    tk::Size::Icon,
                    tk::ColorRole::Warn,
                )))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .text_color(theme::color(tk::ColorRole::Warn))
                        .child(risk),
                )
        });
        let view = cx.entity();
        let remember = || {
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(
                    widgets::switch("approval-remember", "Remember this approval", self.remember)
                        .on_change(move |on, _, _, cx| {
                            view.update(cx, |this, cx| {
                                this.remember = on;
                                cx.notify();
                            })
                        }),
                )
                .child(
                    div()
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child("Remember this approval"),
                )
        };
        let more = (self.dialogs() > 1).then(|| {
            div()
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(format!("1 of {}", self.dialogs()))
        });
        let link = text.link.clone().map(|url| {
            div().flex().child(
                text_button(
                    "approval-open-link",
                    "Open the licence and terms page",
                    false,
                    true,
                )
                .on_click(move |_, _, cx| cx.open_url(&url)),
            )
        });
        let shown = crate::assistant::asset_pictures(&request, window, cx);
        let dialog = Dialog::new("approval-modal", text.title.clone(), &held)
            .width(Width::Medium)
            .children(shown)
            .children(
                text.lines
                    .into_iter()
                    .map(|(label, value)| key_value(label, value)),
            )
            .children(link)
            .children(note)
            .children(risks)
            .children(text.remember.then(remember))
            .cautious(cautious)
            .cancel(
                "Deny",
                cx.listener(|this, _: &(), _, cx| this.answer(false, cx)),
            )
            .main(
                text.approve_label,
                true,
                cx.listener(|this, _: &(), _, cx| this.answer(true, cx)),
            );
        let dialog = match takes_away(&request.kind) {
            true => dialog.danger(),
            false => dialog,
        };
        Some(match more {
            Some(more) => dialog.aside(more),
            None => dialog,
        })
    }
}

impl Render for ApprovalCenter {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        match self.request_dialog(window, cx) {
            Some(dialog) => div().absolute().inset_0().child(dialog).into_any_element(),
            None => div().into_any_element(),
        }
    }
}
