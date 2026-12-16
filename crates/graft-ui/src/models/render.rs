//! Drawing the Models panel: search and kind filters, hashing strip, the virtual list, the details.

use gpui_kit::component::Sizable;
use gpui_kit::component::input::Input;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::sync::Arc;

use super::loader::{DragGhost, LoaderRequest, ModelDrag};
use super::panel::{ModelsPanel, Page};
use super::view::Row;
use crate::actions::ctx;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::popup;
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, icon_text_button, message, progress_bar, size_label, text_button};

/// The picker's "Model Info" on a row: the Models window opens on that file.
pub(super) fn info_button(
    ix: usize,
    path: &std::path::Path,
    cx: &mut Context<ModelsPanel>,
) -> Stateful<Div> {
    let path = path.to_path_buf();
    icon_button(("model-info", ix), Icon::Info, false, true)
        .aria_label("Model Info")
        .tooltip(|window, cx| Tooltip::new("Model Info").build(window, cx))
        .on_click(cx.listener(move |_, _, _, cx| {
            // Not a pick of the row under the button.
            cx.stop_propagation();
            cx.emit(super::panel::ModelsEvent::Info(path.clone()));
        }))
}

impl ModelsPanel {
    /// The "..." button of the panel's header: what is about all models.
    pub fn header_actions(panel: &Entity<Self>) -> Vec<AnyElement> {
        let panel = panel.clone();
        vec![
            icon_button("models-more", Icon::MoreVertical, false, true)
                .aria_label("More")
                .tooltip(|window, cx| popup::tooltip("More", window, cx))
                .on_click(move |e, window, cx| {
                    let items = panel.update(cx, |p, cx| p.list_menu(cx));
                    popup::open(items, e.position(), window, cx);
                })
                .into_any_element(),
        ]
    }

    fn list_menu(&self, cx: &mut Context<Self>) -> Vec<popup::Item> {
        let (rescan, storage) = (cx.entity(), cx.entity());
        let on_storage = self.page == Page::Storage;
        let next = if on_storage {
            Page::Models
        } else {
            Page::Storage
        };
        vec![
            popup::Item::new("Rescan", move |_, cx| {
                rescan.update(cx, |p, cx| p.rescan(cx))
            })
            .enabled(!self.scanning && self.registry.is_some()),
            popup::Item::new("Storage", move |_, cx| {
                storage.update(cx, |p, cx| p.show_page(next, cx))
            })
            .checked(on_storage),
            popup::Item::new("Model folders…", |window, cx| {
                window.dispatch_action(Box::new(super::empty::folders_page()), cx)
            }),
        ]
    }

    fn render_header(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let search = self.search_state(window, cx);
        if self.is_picker() {
            return div().flex_none().p(theme::px_space(tk::Space::S)).child(
                Input::new(&search).small().prefix(icon(
                    Icon::Search,
                    tk::Size::IconSmall,
                    tk::ColorRole::Faint,
                )),
            );
        }
        let mut kinds = div()
            .flex()
            .flex_wrap()
            .gap(theme::px_space(tk::Space::Xxs))
            .child(
                text_button(
                    "kind-all",
                    format!("All {}", self.rows.len()),
                    self.kind.is_none(),
                    true,
                )
                .on_click(cx.listener(|this, _, _, cx| this.set_kind(None, cx))),
            );
        for (i, (kind, count)) in self.kinds.iter().enumerate() {
            let name = kind.clone();
            kinds = kinds.child(
                text_button(
                    ("kind", i),
                    format!("{} {count}", crate::display::words(kind)),
                    self.kind.as_ref() == Some(kind),
                    true,
                )
                .on_click(cx.listener(move |this, _, _, cx| this.set_kind(Some(name.clone()), cx))),
            );
        }
        div()
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::S))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(Input::new(&search).small().prefix(icon(
                                Icon::Search,
                                tk::Size::IconSmall,
                                tk::ColorRole::Faint,
                            ))),
                    )
                    .child(
                        icon_text_button(
                            "models-rescan",
                            Icon::Undo,
                            if self.scanning { "Scanning" } else { "Rescan" },
                            !self.scanning && self.registry.is_some(),
                        )
                        .on_click(cx.listener(|this, _, _, cx| this.rescan(cx))),
                    ),
            )
            .child(kinds)
    }

    fn render_hashing(&self) -> Option<Div> {
        if self.pending == 0 {
            return None;
        }
        let total = self.rows.len().max(1);
        let done = total - self.pending;
        Some(
            div()
                .flex_none()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xxs))
                .px(theme::px_space(tk::Space::S))
                .py(theme::px_space(tk::Space::Xs))
                .child(
                    div()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(format!(
                            "Hashing: {done} of {total} files done, {} waiting (smallest first)",
                            self.pending
                        )),
                )
                .child(progress_bar(
                    done as f32 / total as f32,
                    tk::ColorRole::Accent,
                )),
        )
    }

    fn render_row(&self, ix: usize, cx: &mut Context<Self>) -> Stateful<Div> {
        let row: &Row = &self.rows[self.visible[ix]];
        let selected = match &self.mode {
            super::panel::Mode::Picker { current, .. } => {
                current.as_deref() == Some(row.entry.name.as_str())
            }
            super::panel::Mode::Browser => self.selected.as_ref() == Some(&row.entry.path),
        };
        let dim = row.unsupported();
        let ink = if dim {
            tk::ColorRole::Faint
        } else {
            tk::ColorRole::Foreground
        };
        let why: SharedString = row.why().into();
        let path = row.entry.path.clone();
        let hash = match row.short_sha() {
            Some(s) => div()
                .type_role(tk::TypeRole::Value)
                .text_color(theme::color(tk::ColorRole::Faint))
                .child(s),
            None => div()
                .type_role(tk::TypeRole::Value)
                .text_color(theme::color(tk::ColorRole::Warn))
                .child("hashing"),
        };
        let badges = row.badges.iter().fold(
            div()
                .flex_none()
                .flex()
                .gap(theme::px_space(tk::Space::Xxs)),
            |d, b| d.child(chip(b.text.clone(), b.ink)),
        );
        let top = div()
            .w_full()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .text_ellipsis()
                    .whitespace_nowrap()
                    .text_color(theme::color(ink))
                    .child(row.leaf.clone()),
            )
            .child(
                div()
                    .flex_none()
                    .type_role(tk::TypeRole::Value)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(size_label(row.entry.size)),
            )
            .child(
                div()
                    .w(theme::px_size(tk::Size::ModelsHashColumn))
                    .flex_none()
                    .flex()
                    .justify_end()
                    .child(hash),
            )
            .children(
                self.is_picker()
                    .then(|| info_button(ix, &row.entry.path, cx)),
            );
        let bottom = div()
            .w_full()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .overflow_hidden()
            .child(badges)
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .text_ellipsis()
                    .whitespace_nowrap()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Faint))
                    .child(row.folder.clone()),
            );
        let mut base = div()
            .id(("model-row", ix))
            .w_full()
            .h(theme::px_size(tk::Size::ModelsRow))
            .px(theme::px_space(tk::Space::S))
            .flex()
            .flex_col()
            .justify_center()
            .gap(theme::px_space(tk::Space::Xxs))
            .type_role(tk::TypeRole::Ui)
            .cursor_pointer()
            .bg(if selected {
                theme::hsla(tk::selection_wash())
            } else {
                gpui_kit::transparent_black()
            })
            .when(!selected, |d| {
                d.hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
            })
            .tooltip(move |window, cx| Tooltip::new(why.clone()).build(window, cx))
            .on_click(cx.listener(move |this, _, _, cx| {
                if this.is_picker() {
                    this.pick(&path, cx);
                } else {
                    this.select(path.clone(), cx);
                }
            }))
            .child(top)
            .child(bottom);
        if let Some(request) = LoaderRequest::for_entry(&row.entry)
            .map(Arc::new)
            .filter(|_| !self.is_picker())
        {
            let label = row.leaf.clone();
            base = base.on_drag(ModelDrag(request), move |_, _, _, cx| {
                cx.new(|_| DragGhost {
                    label: label.clone(),
                })
            });
        }
        base
    }
}

impl Render for ModelsPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let header = self.render_header(window, cx);
        let hashing = self.render_hashing();
        let declared = self.render_declared(cx);
        let searching = !self.query.trim().is_empty();
        let body: AnyElement = if self.registry.is_none() {
            message(
                Icon::Stack,
                "No engine is attached, so there are no model folders to read.",
                tk::ColorRole::Faint,
            )
            .into_any_element()
        } else if self.rows.is_empty()
            || (self.is_picker() && self.visible.is_empty() && !searching)
        {
            self.render_empty(cx).into_any_element()
        } else if self.visible.is_empty() {
            message(
                Icon::Search,
                "No model matches the search and the kind filter.",
                tk::ColorRole::Faint,
            )
            .into_any_element()
        } else if super::picker::lora::is_lora_picker(self) {
            // Z2: the LoRA picker shows previews and trigger words.
            super::picker::lora::body(self, cx)
        } else {
            uniform_list(
                "models-list",
                self.visible.len(),
                cx.processor(|this, range: std::ops::Range<usize>, _, cx| {
                    range.map(|ix| this.render_row(ix, cx)).collect::<Vec<_>>()
                }),
            )
            .track_scroll(&self.scroll)
            .flex_1()
            .min_h_0()
            .into_any_element()
        };
        let details = self
            .info
            .clone()
            .filter(|_| self.has_details())
            .map(|info| {
                div()
                    .flex_none()
                    .h_full()
                    .w(theme::px_size(tk::Size::ModelsInfoWidth))
                    .border_l_1()
                    .border_color(theme::color(tk::ColorRole::Divider))
                    .child(info)
            });
        let page = self.storage.clone().filter(|_| self.page == Page::Storage);
        let notice = self.notice.clone().map(|text| {
            div()
                .flex_none()
                .px(theme::px_space(tk::Space::S))
                .py(theme::px_space(tk::Space::Xxs))
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(text)
        });
        // The downloads card lies over this column's end: the list stops above it.
        let under_card = super::downloads::card_bounds()
            .filter(|_| self.has_details())
            .map_or(Pixels::ZERO, |card| {
                card.size.height + theme::px_space(tk::Space::L)
            });
        let list = div()
            .pb(under_card)
            .flex_1()
            .min_w_0()
            .h_full()
            .flex()
            .flex_col()
            .child(header)
            .children(hashing)
            .child(div().flex_1().min_h_0().flex().flex_col().child(body))
            .children(declared)
            .children(notice);
        div()
            .id("models-panel")
            .key_context(ctx::MODELS)
            .track_focus(&self.focus)
            .capture_action(
                cx.listener(|_, _: &gpui_kit::component::input::Escape, _, cx| {
                    cx.emit(super::panel::ModelsEvent::Closed);
                    cx.stop_propagation();
                }),
            )
            .capture_key_down(cx.listener(|_, event: &KeyDownEvent, _, cx| {
                if event.keystroke.key == "escape" {
                    cx.emit(super::panel::ModelsEvent::Closed);
                    cx.stop_propagation();
                }
            }))
            .size_full()
            .flex()
            .bg(theme::color(tk::ColorRole::Surface))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .map(|d| match page {
                Some(storage) => d.child(storage),
                None => d.child(list).children(details),
            })
    }
}
