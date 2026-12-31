//! Drawing the Models panel: the search, the hashing strip, the list with its groups, the details and the
//! Storage page in the same place; and the rows of the picker.

use gpui_kit::component::Sizable;
use gpui_kit::component::input::Input;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::sync::Arc;

use super::loader::{DragGhost, ModelDrag};
use super::panel::{Fold, Group, Line, ModelsPanel, Page};
use super::view::Row;
use crate::actions::ctx;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::popup;
use crate::rows;
use crate::theme::{self, StyledExt};
use crate::widgets::{
    ButtonKind, button, chip, icon_text_button, message, progress_bar, size_label, with_icon,
};

/// The picker's "Model Info" on a row: the Models panel shows that file.
pub(super) fn info_button(
    ix: usize,
    path: &std::path::Path,
    cx: &mut Context<ModelsPanel>,
) -> Stateful<Div> {
    let path = path.to_path_buf();
    super::controls::tab_stop(icon_button(("model-info", ix), Icon::Info, false, true))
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
        vec![
            popup::Item::new("Rescan", move |_, cx| {
                rescan.update(cx, |p, cx| p.rescan(cx))
            })
            .enabled(!self.scanning && self.registry.is_some()),
            popup::Item::new("Storage", move |_, cx| {
                storage.update(cx, |p, cx| p.show_page(Page::Storage, cx))
            }),
            popup::Item::new("Model folders…", |window, cx| {
                window.dispatch_action(Box::new(super::empty::folders_page()), cx)
            }),
        ]
    }

    /// The row above the details and the Storage page that leads back to the list.
    fn back_row(title: &'static str, cx: &mut Context<Self>) -> Div {
        div()
            .flex_none()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .px(theme::px_space(tk::Space::S))
            .py(theme::px_space(tk::Space::Xs))
            .child(
                icon_text_button("models-back", Icon::Back, "Back", true)
                    .on_click(cx.listener(|this, _, _, cx| this.show_page(Page::List, cx))),
            )
            .child(
                div()
                    .type_role(tk::TypeRole::UiSmallStrong)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(title),
            )
    }

    /// The search field of the picker.
    fn picker_search(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let search = self.search_state(window, cx);
        div().flex_none().p(theme::px_space(tk::Space::S)).child(
            Input::new(&search).small().prefix(icon(
                Icon::Search,
                tk::Size::IconSmall,
                tk::ColorRole::Faint,
            )),
        )
    }

    fn line(&mut self, ix: usize, cx: &mut Context<Self>) -> AnyElement {
        let Some(line) = self.lines.get(ix).cloned() else {
            return div().into_any_element();
        };
        match line {
            Line::Heading { fold, count, open } => {
                let title: SharedString = match &fold {
                    Fold::Group(group) => group.title().into(),
                    Fold::Kind(kind) => crate::display::words(kind).into(),
                };
                let nested = matches!(fold, Fold::Kind(_));
                let ringed = self.cursor == Some(ix) && !self.is_picker();
                rows::ringed(
                    rows::fold_heading(("models-heading", ix), title, open, count),
                    ringed,
                )
                .tab_index(0)
                .when(!nested, |d| {
                    d.text_color(theme::color(tk::ColorRole::Foreground))
                })
                .when(nested, |d| {
                    d.pl(rows::inset() + theme::px_space(tk::Space::M))
                })
                .on_click(cx.listener(move |this, _, _, cx| this.toggle(fold.clone(), cx)))
                .into_any_element()
            }
            Line::Model(row) => self.model_row(ix, row, cx).into_any_element(),
            Line::Empty => self.render_empty(cx).into_any_element(),
            Line::NoMatch => message(
                Icon::Search,
                "No model matches the search.",
                tk::ColorRole::Faint,
            )
            .into_any_element(),
            Line::Body(Group::Needed) => div()
                .children(super::downloads::needs_view())
                .into_any_element(),
            Line::Body(Group::Downloads) => div()
                .w_full()
                .px(rows::inset())
                .pb(theme::px_space(tk::Space::M))
                .child(super::downloads::rows(&self.bridge, cx))
                .into_any_element(),
            Line::Body(Group::Loaded) => self.render_loaded(cx).into_any_element(),
            Line::Body(Group::Installed) => div().into_any_element(),
            Line::Body(Group::Available) => div()
                .children(self.render_declared(cx))
                .children(super::downloads::get_view())
                .into_any_element(),
        }
    }

    /// An installed model: its name and size over what it is and where it lies.
    fn model_row(&self, ix: usize, row: usize, cx: &mut Context<Self>) -> Stateful<Div> {
        let Some(row) = self.rows.get(row) else {
            return div().id(("model", ix));
        };
        let selected = self.selected.as_ref() == Some(&row.entry.path);
        let ink = match row.unsupported() {
            true => tk::ColorRole::Faint,
            false => tk::ColorRole::Foreground,
        };
        let about: Vec<&str> = row
            .badges
            .iter()
            .map(|b| b.text.as_str())
            .chain(Some(row.folder.as_str()).filter(|f| !f.is_empty()))
            .collect();
        let tip: SharedString = format!("{}\n{}", row.entry.name, row.why()).into();
        // Nearly every file is one: the others keep their ending.
        let name = row.leaf.strip_suffix(".safetensors").unwrap_or(&row.leaf);
        let (path, right) = (row.entry.path.clone(), row.entry.path.clone());
        let request = self.loader_request(&row.entry, cx).map(Arc::new);
        let label = row.leaf.clone();
        rows::ringed(rows::row(("model", ix), selected), self.cursor == Some(ix))
            .aria_label(SharedString::from(row.leaf.clone()))
            .h(theme::px_size(tk::Size::ModelsRow))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xxs))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme::px_space(tk::Space::S))
                            .child(rows::name(name.to_owned()).text_color(theme::color(ink)))
                            .child(rows::note(size_label(row.entry.size))),
                    )
                    .child(
                        div()
                            .truncate()
                            .type_role(tk::TypeRole::UiSmall)
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(about.join(" · ")),
                    ),
            )
            .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
            .on_click(cx.listener(move |this, _, _, cx| this.open(path.clone(), cx)))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                    this.select(right.clone(), cx);
                    popup::open(this.row_menu(&right, cx), e.position, window, cx);
                }),
            )
            .when_some(request, |d, request| {
                d.on_drag(ModelDrag(request), move |_, _, _, cx| {
                    cx.new(|_| DragGhost {
                        label: label.clone(),
                    })
                })
            })
    }

    fn row_menu(&self, path: &std::path::Path, cx: &mut Context<Self>) -> Vec<popup::Item> {
        let Some(row) = self.rows.iter().find(|r| r.entry.path == path) else {
            return Vec::new();
        };
        let request = self.loader_request(&row.entry, cx).map(Arc::new);
        let (add, trash) = (cx.entity(), cx.entity());
        let (can_add, whole) = (request.is_some(), self.whole_model(&row.entry));
        let (reveal, gone) = (path.to_path_buf(), path.to_path_buf());
        vec![
            popup::Item::new("Add Loader", move |_, cx| {
                if let Some(request) = request.clone() {
                    add.update(cx, |p, cx| p.add_loader(request, cx));
                }
            })
            .enabled(can_add),
            popup::Item::new("Show in Folder", move |_, cx| cx.reveal_path(&reveal)),
            popup::Item::separator(),
            popup::Item::new("Move to Trash…", move |_, cx| {
                trash.update(cx, |p, cx| p.ask_trash(gone.clone(), cx))
            })
            .enabled(whole),
        ]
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

    /// A row of the picker.
    fn render_row(&self, ix: usize, cx: &mut Context<Self>) -> Stateful<Div> {
        let row: &Row = &self.rows[self.visible[ix]];
        let selected = match &self.mode {
            super::panel::Mode::Picker { current, .. } => {
                current.as_deref() == Some(row.entry.name.as_str())
            }
            super::panel::Mode::Browser => false,
        };
        let dim = row.unsupported();
        let ink = if dim {
            tk::ColorRole::Faint
        } else {
            tk::ColorRole::Foreground
        };
        let why: SharedString = row.why().into();
        let entry = row.entry.clone();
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
            .child(info_button(ix, &row.entry.path, cx));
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
        rows::ringed(div().id(("model-row", ix)), self.cursor == Some(ix))
            .role(Role::ListBoxOption)
            .aria_label(SharedString::from(row.leaf.clone()))
            .aria_selected(selected)
            .debug_selector(|| format!("pick-file-{ix}"))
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
            .when_some(self.ring_fill(ix), |d, fill| d.bg(fill))
            .when(!selected, |d| {
                d.hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
            })
            .tooltip(move |window, cx| Tooltip::new(why.clone()).build(window, cx))
            .on_click(cx.listener(move |this, _, _, cx| this.pick(&entry, cx)))
            .child(top)
            .child(bottom)
    }

    /// The picker: the search over the files that fit its input, then what can be downloaded for it.
    fn picker_body(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Vec<AnyElement> {
        let header = self.picker_search(window, cx);
        let searching = !self.query.trim().is_empty();
        let body: AnyElement = if self.visible.is_empty() && !searching {
            self.render_empty(cx).into_any_element()
        } else if self.visible.is_empty() {
            message(
                Icon::Search,
                "No model matches the search.",
                tk::ColorRole::Faint,
            )
            .into_any_element()
        } else if super::picker::lora::is_lora_picker(self) {
            // Z2: the LoRA picker shows previews and trigger words.
            super::picker::lora::body(self, cx)
        } else {
            let files = uniform_list(
                "models-list",
                self.visible.len(),
                cx.processor(|this, range: std::ops::Range<usize>, _, cx| {
                    range.map(|ix| this.render_row(ix, cx)).collect::<Vec<_>>()
                }),
            )
            .track_scroll(&self.scroll)
            .flex_1()
            .min_h_0();
            crate::pick_list::scrolling(files, &self.scroll).into_any_element()
        };
        let declared = self.render_declared(cx).map(|d| {
            div()
                .flex_none()
                .pt(theme::px_space(tk::Space::S))
                .border_t_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .child(rows::heading("Available to download"))
                .child(d)
        });
        let mut out = vec![header.into_any_element()];
        out.extend(self.render_hashing().map(IntoElement::into_any_element));
        out.push(filling(body));
        out.extend(declared.map(IntoElement::into_any_element));
        out
    }

    /// The panel in the sidebar: the list, or in its place a model's details or the Storage page.
    fn panel_body(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Vec<AnyElement> {
        // A model that is gone (deleted, its folder removed) has no details.
        if self.page == Page::Details && self.selected_row().is_none() {
            self.page = Page::List;
        }
        let page = match self.page {
            Page::List => None,
            Page::Details => self.info.clone().map(|v| ("", v.into_any_element())),
            Page::Storage => self
                .storage
                .clone()
                .map(|v| ("Storage", v.into_any_element())),
        };
        if let Some((title, page)) = page {
            return vec![Self::back_row(title, cx).into_any_element(), filling(page)];
        }
        let search = self.search_state(window, cx);
        self.sync_lines(cx);
        let lines = list(
            self.list.clone(),
            cx.processor(|this, ix: usize, _, cx| this.line(ix, cx)),
        )
        .size_full();
        let library = button("models-library", "Model library", ButtonKind::Primary, true);
        let library =
            with_icon(library, Icon::Stack, tk::ColorRole::OnAccent).on_click(|_, window, cx| {
                window.dispatch_action(Box::new(crate::actions::ShowModelLibrary), cx)
            });
        let library = div()
            .flex_none()
            .px(rows::inset())
            .pt(theme::px_space(tk::Space::S))
            .child(library.w_full());
        let mut out = vec![
            library.into_any_element(),
            rows::search(&search).into_any_element(),
        ];
        out.extend(self.render_hashing().map(IntoElement::into_any_element));
        out.push(filling(lines.into_any_element()));
        out
    }
}

/// The part that takes the height that is left.
fn filling(body: AnyElement) -> AnyElement {
    div()
        .flex_1()
        .min_h_0()
        .flex()
        .flex_col()
        .child(body)
        .into_any_element()
}

impl Render for ModelsPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let body = if self.registry.is_none() {
            vec![
                message(
                    Icon::Cube,
                    "No engine is attached, so there are no model folders to read.",
                    tk::ColorRole::Faint,
                )
                .into_any_element(),
            ]
        } else if self.is_picker() {
            self.picker_body(window, cx)
        } else {
            self.panel_body(window, cx)
        };
        let notice = self.notice.clone().map(|text| {
            div()
                .flex_none()
                .px(rows::inset())
                .py(theme::px_space(tk::Space::Xs))
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(text)
        });
        rows::body(&self.focus)
            .id("models-panel")
            .key_context(ctx::MODELS)
            .map(|root| Self::with_keys(root, cx))
            .on_hover(cx.listener(|this, over: &bool, _, _| this.hovered = *over))
            .children(body)
            .children(notice)
    }
}
