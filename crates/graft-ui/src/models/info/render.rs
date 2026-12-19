//! Drawing the details of a model in the Models panel: the selected model's preview, info, actions and editors,
//! then what the file itself says.

use gpui_kit::component::Sizable;
use gpui_kit::component::input::{Input, Textarea};
use gpui_kit::*;
use graft_tokens as tk;

use super::panel::InfoPane;
use crate::icons::Icon;
use crate::models::view::{Row, format_name};
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, key_value, message, section_title, size_label, text_button};

/// Characters of a description shown.
const DESCRIPTION_MAX: usize = 600;

impl InfoPane {
    /// What the file itself says: its header, its hash and the rule that recognised it.
    fn facts(row: &Row) -> Div {
        let d = &row.entry.detected;
        let mut facts = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .pt(theme::px_space(tk::Space::S))
            .child(section_title("File"))
            .child(key_value("Name", row.entry.name.clone()))
            .child(key_value("Format", format_name(row.entry.format)))
            .child(key_value("Size", size_label(row.entry.size)));
        if let Some(dtype) = &d.dtype {
            facts = facts.child(key_value("Precision", dtype.clone()));
        }
        if !d.capabilities.is_empty() {
            facts = facts.child(key_value("Capabilities", d.capabilities.join(", ")));
        }
        let hash = row
            .sha()
            .map_or_else(|| "hashing...".to_owned(), str::to_owned);
        facts
            .child(key_value("Sha256", hash))
            .child(key_value("Why", row.why()))
            .child(Self::label(
                "Graft writes only sidecar files beside a model (notes, defaults, Civitai info), when you save them here.",
            ))
    }

    /// What you do with the model: add its loader, copy its hash, find the file.
    fn actions(&self, row: &Row, cx: &mut Context<Self>) -> Div {
        let list = self.list.upgrade();
        let request = list.and_then(|l| l.read(cx).loader_request(&row.entry, cx));
        let request = request.map(std::sync::Arc::new);
        let add = text_button("model-add", "Add Loader", true, request.is_some()).on_click(
            cx.listener(move |this, _, _, cx| {
                if let Some(request) = request.clone() {
                    this.list.update(cx, |l, cx| l.add_loader(request, cx)).ok();
                }
            }),
        );
        let (sha, path) = (row.sha().map(str::to_owned), row.entry.path.clone());
        let copy = text_button("model-copy-hash", "Copy hash", false, sha.is_some()).on_click(
            cx.listener(move |this, _, _, cx| {
                if let Some(sha) = sha.clone() {
                    cx.write_to_clipboard(ClipboardItem::new_string(sha));
                    this.notice = Some("Copied the sha256.".into());
                    cx.notify();
                }
            }),
        );
        let reveal = text_button("model-reveal", "Show in Folder", false, true)
            .on_click(move |_, _, cx| cx.reveal_path(&path));
        // A file of a model folder goes with its folder, not alone.
        let whole = self
            .list
            .upgrade()
            .is_some_and(|l| l.read(cx).whole_model(&row.entry));
        let trash = text_button(
            "model-trash",
            "Move to Trash…",
            false,
            whole && self.busy.is_none(),
        )
        .on_click(cx.listener(|this, _, _, cx| this.ask_trash(cx)));
        div()
            .flex()
            .flex_wrap()
            .gap(theme::px_space(tk::Space::Xs))
            .child(add)
            .child(reveal)
            .child(copy)
            .child(trash)
    }

    fn words_row(id: &'static str, words: &[String], cx: &mut Context<Self>) -> Div {
        words.iter().enumerate().fold(
            div()
                .flex()
                .flex_wrap()
                .gap(theme::px_space(tk::Space::Xxs)),
            |d, (i, w)| {
                let text = w.clone();
                d.child(
                    div()
                        .id((id, i))
                        .cursor_pointer()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cx.write_to_clipboard(ClipboardItem::new_string(text.clone()));
                            this.notice = Some(format!("Copied \"{text}\"."));
                            cx.notify();
                        }))
                        .child(chip(w.clone(), tk::ColorRole::Ok)),
                )
            },
        )
    }

    fn label(text: &'static str) -> Div {
        div()
            .type_role(tk::TypeRole::UiSmall)
            .text_color(theme::color(tk::ColorRole::Muted))
            .child(text)
    }

    fn render_info(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let Some(row) = self.row.clone() else {
            return message(
                Icon::Cube,
                "Choose a model in the list to see its details.",
                tk::ColorRole::Faint,
            )
            .into_any_element();
        };
        let Some(info) = self.info.clone() else {
            return message(
                Icon::Cube,
                "Reading the model's sidecars...",
                tk::ColorRole::Faint,
            )
            .into_any_element();
        };
        let mut body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(section_title(row.leaf.clone()));
        if let Some(preview) = info.preview.clone() {
            body = body.child(
                div()
                    .w_full()
                    .h(theme::px_size(tk::Size::PanelMinWidth))
                    .rounded(theme::px_radius(tk::Radius::Small))
                    .overflow_hidden()
                    .bg(theme::color(tk::ColorRole::Field))
                    .child(img(preview).size_full().object_fit(ObjectFit::Contain)),
            );
        }
        body = body.child(
            row.badges.iter().fold(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(theme::px_space(tk::Space::Xxs)),
                |d, b| d.child(chip(b.text.clone(), b.ink)),
            ),
        );
        body = body.child(self.actions(&row, cx));
        if let Some(trash) = &self.trash {
            body = body.child(trash.ask(
                self.busy.is_none(),
                cx.listener(|this, _, _, cx| this.do_trash(cx)),
                cx.listener(|this, _, _, cx| {
                    this.trash = None;
                    cx.notify();
                }),
            ));
        }
        let base = info
            .base_model
            .clone()
            .or_else(|| {
                row.entry
                    .detected
                    .arch
                    .as_ref()
                    .map(|a| crate::models::arch_label(a.as_str()))
            })
            .unwrap_or_else(|| "unknown".into());
        body = body
            .child(key_value("Base model", base))
            .child(key_value("Kind", crate::display::words(&row.kind)));
        if let Some(c) = &info.civitai {
            body = body.child(key_value("Civitai", c.label()));
            if let Some(url) = c.url() {
                body = body.child(
                    div().child(
                        text_button("model-info-civitai-open", "Open on Civitai", false, true)
                            .on_click(move |_, _, cx| cx.open_url(&url)),
                    ),
                );
            }
        }
        let words = info.trigger_words();
        if !words.is_empty() {
            body = body
                .child(Self::label("Trigger words (click to copy)"))
                .child(Self::words_row("model-info-word", &words, cx));
        }
        if !info.top_tags.is_empty() {
            body = body
                .child(Self::label("Most frequent training tags"))
                .child(Self::words_row("model-info-tag", &info.top_tags, cx));
        }
        if let Some(d) = &info.description {
            let mut text: String = d.chars().take(DESCRIPTION_MAX).collect();
            if d.chars().count() > DESCRIPTION_MAX {
                text.push_str("...");
            }
            body = body
                .child(Self::label("Description"))
                .child(div().type_role(tk::TypeRole::UiSmall).child(text));
        }

        // The editable part, saved beside the model.
        if let Some(e) = &self.editors {
            let field =
                |label: &'static str, state: &Entity<gpui_kit::component::input::InputState>| {
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::S))
                        .child(
                            div()
                                .w(theme::px_size(tk::Size::PropertiesLabelWidth))
                                .flex_none()
                                .child(Self::label(label)),
                        )
                        .child(div().flex_1().min_w_0().child(Input::new(state).small()))
                };
            body = body
                .child(
                    div()
                        .pt(theme::px_space(tk::Space::S))
                        .child(section_title("Notes and defaults")),
                )
                .child(Self::label("Notes"))
                .child(
                    div()
                        .w_full()
                        .h(theme::px_size(tk::Size::NodePromptMinHeight) * 2.0)
                        .rounded(theme::px_radius(tk::Radius::Small))
                        .border_1()
                        .border_color(theme::color(tk::ColorRole::Border))
                        .bg(theme::color(tk::ColorRole::Field))
                        .overflow_hidden()
                        .child(
                            Textarea::new(&e.notes)
                                .appearance(false)
                                .bordered(false)
                                .size_full()
                                .px(theme::px_space(tk::Space::Xs))
                                .py(theme::px_space(tk::Space::Xs)),
                        ),
                )
                .child(field("Trigger words", &e.words))
                .child(Self::label(
                    "Applied to the samplers this model feeds when you pick it in a loader:",
                ))
                .child(field("Sampler", &e.sampler))
                .child(field("Scheduler", &e.scheduler))
                .child(field("Steps", &e.steps))
                .child(field("CFG", &e.cfg))
                .child(field("Shift", &e.shift));
        }
        let idle = self.busy.is_none();
        let save = text_button(
            "model-info-save",
            if self.busy == Some("Saving") {
                "Saving"
            } else {
                "Save"
            },
            false,
            idle,
        )
        .on_click(cx.listener(|this, _, _, cx| this.save(cx)));
        let can_lookup = idle && !row.entry.is_folder() && row.sha().is_some();
        let lookup = text_button(
            "model-info-lookup",
            if self.busy == Some("Looking up") {
                "Looking up"
            } else {
                "Look up on Civitai"
            },
            false,
            can_lookup,
        )
        .on_click(cx.listener(|this, _, _, cx| this.civitai_lookup(cx)));
        body = body
            .child(div().flex().flex_wrap().gap(theme::px_space(tk::Space::Xs)).pt(theme::px_space(tk::Space::Xs)).child(save).child(lookup))
            .child(Self::label(if row.sha().is_none() && !row.entry.is_folder() {
                "Civitai lookup waits for the file's hash."
            } else {
                "Look up sends only this file's SHA-256 to civitai.com, and only when you click it."
            }));
        let sidecar = info
            .sidecar
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        body = body.child(Self::label("Saved beside the model as")).child(
            div()
                .type_role(tk::TypeRole::Value)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(sidecar),
        );
        body.child(Self::facts(&row)).into_any_element()
    }
}

impl Render for InfoPane {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.editors(window, cx);
        let notice = self.notice.clone().map(|text| {
            div()
                .flex_none()
                .px(theme::px_space(tk::Space::S))
                .py(theme::px_space(tk::Space::Xxs))
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(text)
        });
        let info = self.render_info(cx);
        div()
            .id("model-info")
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::Surface))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .child(
                div()
                    .id("model-info-body")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p(theme::px_space(tk::Space::M))
                    .child(info),
            )
            .children(notice)
    }
}
