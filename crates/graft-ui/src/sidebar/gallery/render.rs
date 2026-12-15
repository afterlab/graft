//! Drawing the gallery: search, kind filter, the thumbnail grid and the selected output's actions.

use gpui_kit::component::Sizable;
use gpui_kit::component::input::Input;
use gpui_kit::*;
use graft_tokens as tk;

use super::panel::{Filter, GalleryPanel};
use super::scan::{Entry, Kind};
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{icon_text_button, message, size_label, text_button};

/// What a thumbnail drag carries: the file, as if dragged in from the file manager, so the canvas
/// (and an image input row) takes it the same way.
fn drag_value(path: &std::path::Path) -> ExternalPaths {
    ExternalPaths(vec![path.to_path_buf()].into())
}

struct Ghost {
    name: SharedString,
    thumb: Option<std::sync::Arc<RenderImage>>,
}

impl Render for Ghost {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let side = theme::px_size(tk::Size::ImageThumbnail);
        div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::Xs))
            .rounded(theme::px_radius(tk::Radius::Small))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Accent))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .elevation(tk::Elevation::Drag)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::UiSmall)
            .children(
                self.thumb
                    .clone()
                    .map(|t| img(t).size(side * 0.6).object_fit(ObjectFit::Contain)),
            )
            .child(self.name.clone())
    }
}

impl GalleryPanel {
    fn header(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let search = self.search_state(window, cx);
        let chip = |id: &'static str, label: String, filter: Filter, cx: &mut Context<Self>| {
            text_button(id, label, self.filter == filter, true).on_click(
                cx.listener(move |this, _: &ClickEvent, _, cx| this.set_filter(filter, cx)),
            )
        };
        let kinds = div()
            .flex()
            .flex_wrap()
            .gap(theme::px_space(tk::Space::Xxs))
            .child(chip(
                "gallery-all",
                format!("All {}", self.entries.len()),
                Filter::All,
                cx,
            ))
            .child(chip(
                "gallery-images",
                format!("Images {}", self.count(Kind::Image)),
                Filter::Only(Kind::Image),
                cx,
            ))
            .child(chip(
                "gallery-video",
                format!("Video {}", self.count(Kind::Video)),
                Filter::Only(Kind::Video),
                cx,
            ))
            .child(chip(
                "gallery-audio",
                format!("Audio {}", self.count(Kind::Audio)),
                Filter::Only(Kind::Audio),
                cx,
            ));
        let refresh = icon_button("gallery-refresh", Icon::Repeat, false, !self.scanning)
            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.rescan(cx)));
        div()
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .p(theme::px_space(tk::Space::S))
            .border_b_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(
                        div()
                            .flex_1()
                            .child(Input::new(&search).small().prefix(icon(
                                Icon::Search,
                                tk::Size::IconSmall,
                                tk::ColorRole::Faint,
                            ))),
                    )
                    .child(refresh),
            )
            .child(kinds)
    }

    fn tile(&self, entry: &Entry, cx: &mut Context<Self>) -> Stateful<Div> {
        let side = theme::px_size(tk::Size::ImageThumbnail);
        let selected = self.selected == Some(entry.id);
        let face = match &entry.thumb {
            Some(image) => img(image.clone())
                .size_full()
                .object_fit(ObjectFit::Contain)
                .into_any_element(),
            None => {
                let glyph = match (entry.kind, entry.problem.is_some()) {
                    (_, true) => Icon::ErrorCircle,
                    (Kind::Image, false) => Icon::Image,
                    (Kind::Video, false) => Icon::Play,
                    (Kind::Audio, false) => Icon::Sliders,
                };
                div()
                    .size_full()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap(theme::px_space(tk::Space::Xxs))
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Faint))
                    .child(icon(glyph, tk::Size::IconLarge, tk::ColorRole::Faint))
                    .child(
                        entry
                            .path
                            .extension()
                            .map(|e| e.to_string_lossy().to_uppercase())
                            .unwrap_or_default(),
                    )
                    .into_any_element()
            }
        };
        let id = entry.id;
        let ghost = (SharedString::from(entry.name.clone()), entry.thumb.clone());
        div()
            .id(("gallery-entry", id as usize))
            .w(side)
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xxs))
            .cursor_pointer()
            .on_click(cx.listener(move |this, e: &ClickEvent, _, cx| {
                this.select(id, cx);
                if e.click_count() >= 2 {
                    this.open(id, cx);
                }
            }))
            .on_drag(drag_value(&entry.path), move |_, _, _, cx| {
                cx.new(|_| Ghost {
                    name: ghost.0.clone(),
                    thumb: ghost.1.clone(),
                })
            })
            .child(
                div()
                    .size(side)
                    .overflow_hidden()
                    .rounded(theme::px_radius(tk::Radius::Small))
                    .bg(theme::color(tk::ColorRole::SurfaceSunken))
                    .border(theme::px_size(if selected {
                        tk::Size::SelectionEdge
                    } else {
                        tk::Size::Hairline
                    }))
                    .border_color(theme::color(if selected {
                        tk::ColorRole::Accent
                    } else {
                        tk::ColorRole::Border
                    }))
                    .child(face),
            )
            .child(
                div()
                    .w_full()
                    .overflow_hidden()
                    .text_ellipsis()
                    .whitespace_nowrap()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(if selected {
                        tk::ColorRole::Foreground
                    } else {
                        tk::ColorRole::Muted
                    }))
                    .child(entry.name.clone()),
            )
    }

    /// The selected output: name, size, and Open, Show in folder and Delete.
    fn footer(&self, entry: &Entry, cx: &mut Context<Self>) -> Div {
        let id = entry.id;
        let mut facts = vec![size_label(entry.bytes)];
        if let Some((w, h)) = entry.size {
            facts.insert(0, format!("{w}\u{d7}{h}"));
        }
        if entry.has_alpha {
            facts.push("alpha".into());
        }
        let arm = self.confirm_delete == Some(id);
        let delete = icon_text_button(
            "gallery-delete",
            Icon::Trash,
            if arm {
                "Click again to delete"
            } else {
                "Delete"
            },
            true,
        )
        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.delete(id, cx)));
        div()
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xxs))
            .p(theme::px_space(tk::Space::S))
            .border_t_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .child(
                div()
                    .overflow_hidden()
                    .text_ellipsis()
                    .whitespace_nowrap()
                    .type_role(tk::TypeRole::UiSmallStrong)
                    .child(entry.name.clone()),
            )
            .children(entry.problem.clone().map(|p| {
                div()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Error))
                    .child(p)
            }))
            .child(
                div()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(facts.join(" \u{b7} ")),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(theme::px_space(tk::Space::Xxs))
                    .child(
                        icon_text_button("gallery-open", Icon::OpenExternal, "Open", true)
                            .on_click(
                                cx.listener(move |this, _: &ClickEvent, _, cx| this.open(id, cx)),
                            ),
                    )
                    .child(
                        icon_text_button(
                            "gallery-reveal",
                            Icon::FolderOpen,
                            "Show in folder",
                            true,
                        )
                        .on_click(
                            cx.listener(move |this, _: &ClickEvent, _, cx| this.reveal(id, cx)),
                        ),
                    )
                    .child(if arm {
                        delete.text_color(theme::color(tk::ColorRole::Error))
                    } else {
                        delete
                    }),
            )
    }
}

impl Render for GalleryPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let header = self.header(window, cx);
        let visible: Vec<Entry> = self.visible().cloned().collect();
        let body = if visible.is_empty() {
            let text = if self.scanning {
                "Reading the outputs folder\u{2026}"
            } else if self.entries.is_empty() {
                "No outputs yet. Saved images, clips and sounds appear here."
            } else {
                "No output matches the search and the filter."
            };
            div()
                .flex_1()
                .child(message(Icon::Gallery, text, tk::ColorRole::Faint))
                .into_any_element()
        } else {
            let tiles: Vec<Stateful<Div>> = visible.iter().map(|e| self.tile(e, cx)).collect();
            div()
                .id("gallery-grid")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .content_start()
                        .gap(theme::px_space(tk::Space::S))
                        .p(theme::px_space(tk::Space::S))
                        .children(tiles),
                )
                .into_any_element()
        };
        let footer = self
            .selected
            .and_then(|id| visible.iter().find(|e| e.id == id))
            .map(|e| self.footer(e, cx));
        div()
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::Surface))
            .type_role(tk::TypeRole::Ui)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .child(header)
            .child(body)
            .children(footer)
    }
}
