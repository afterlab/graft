//! The still viewer's elements: pictures, the text and JSON bodies, the value summary, the list strip
//! and the compact-level posters. Everything is sized in rems of token values (design px), so a viewer
//! inside a node card scales with the canvas zoom.

use gpui_kit::*;
use graft_tokens as tk;

use super::{
    image,
    item::{Full, Item, Poster},
    json::Row,
    size,
    value::ValueData,
    viewer::StillViewer,
};
use crate::canvas::viewport::Lod;
use crate::icons::{Icon, icon_rem};
use crate::media::{kind::MediaKind, widgets::label};
use crate::opener;
use crate::theme::{self, StyledExt};

/// Text lines a compact poster paints.
const POSTER_LINES: usize = 4;

pub fn sunken(height: f32) -> Div {
    div()
        .relative()
        .w_full()
        .h(theme::rem_of(height))
        .flex_none()
        .overflow_hidden()
        .rounded(theme::rem_radius(tk::Radius::Small))
        .bg(theme::color(tk::ColorRole::SurfaceSunken))
}

fn note(height: f32, text: impl Into<SharedString>, role: tk::ColorRole) -> Div {
    sunken(height)
        .p(theme::rem_space(tk::Space::S))
        .type_role_rem(tk::TypeRole::UiSmall)
        .text_color(theme::color(role))
        .child(text.into())
}

/// A file that would not load: one calm, centred line; the decoder's message goes to the log.
fn unreadable(height: f32) -> Div {
    sunken(height)
        .flex()
        .items_center()
        .justify_center()
        .p(theme::rem_space(tk::Space::S))
        .type_role_rem(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child("Can't preview this file")
}

pub fn caption_line(text: String) -> Div {
    div()
        .w_full()
        .h(theme::rem_of(size::caption_height()))
        .flex()
        .items_center()
        .type_role_rem(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child(text)
}

fn badge(text: &'static str) -> Div {
    div()
        .absolute()
        .top(theme::rem_space(tk::Space::Xs))
        .left(theme::rem_space(tk::Space::Xs))
        .px(theme::rem_space(tk::Space::Xs))
        .rounded(theme::rem_radius(tk::Radius::Small))
        .bg(theme::color(tk::ColorRole::SurfaceRaised))
        .type_role_rem(tk::TypeRole::UiSmallStrong)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child(text)
}

impl StillViewer {
    fn stage(&self, item: &Item, cx: &mut Context<Self>) -> Div {
        let height = self.stage_height(item);
        let caption = size::caption(item, &self.layout);
        let body = match self.lod {
            Lod::Silhouette => sunken(height),
            Lod::Compact => self.poster_body(item, height),
            Lod::Full => self.full_body(item, height, cx),
        };
        // A click on a fold or a play button inside stops there; a double click anywhere else opens the file.
        let body = opener::opens(div().id("still-body").debug_selector(|| "still-body".into()).w_full().child(body), Some(item.source.path.clone()));
        let stage = div().w_full().flex().flex_col().child(body);
        match (caption, self.lod) {
            (Some(_), Lod::Silhouette) => {
                stage.child(div().h(theme::rem_of(size::caption_height())))
            }
            (Some(text), _) => stage.child(caption_line(text)),
            (None, _) => stage,
        }
    }

    fn picture(&self, item: &Item, height: f32, prefer_poster: bool) -> Div {
        let mut frame = sunken(height)
            .bg(theme::color(tk::ColorRole::CanvasBlack))
            .flex()
            .items_center()
            .justify_center();
        match (item.texture(prefer_poster), &item.full) {
            (Some(tex), _) => {
                frame = frame.child(
                    img(tex.image.clone())
                        .size_full()
                        .object_fit(ObjectFit::Contain),
                );
            }
            (None, Full::Failed) => return unreadable(height),
            (None, _) if matches!(item.poster, Poster::Missing) => {
                frame = frame.child(note(height, "No picture", tk::ColorRole::Muted));
            }
            (None, _) => frame = frame.child(badge("Loading")),
        }
        frame
    }

    fn full_body(&self, item: &Item, height: f32, cx: &mut Context<Self>) -> Div {
        if let Full::Failed = &item.full {
            return unreadable(height);
        }
        match (&item.kind, &item.full) {
            (k, _) if k.is_picture() => self.picture(item, height, false),
            (MediaKind::Text, Full::Text(t)) if super::abc::is_abc(&item.source) => {
                super::abc::body(&item.source, &t.lines, height, cx)
            }
            (MediaKind::Text, Full::Text(t)) => text_body(t, height),
            (MediaKind::Json, Full::Json(tree)) => self.json_body(tree, height, cx),
            (MediaKind::Value, Full::Value(v)) => value_body(v, height),
            (MediaKind::Text | MediaKind::Json | MediaKind::Value, _) => {
                note(height, "Loading", tk::ColorRole::Muted)
            }
            _ => note(
                height,
                "No preview for this kind of file".to_owned(),
                tk::ColorRole::Muted,
            ),
        }
    }

    /// The compact level of detail: the cached poster, or a painted summary; no widgets.
    fn poster_body(&self, item: &Item, height: f32) -> Div {
        if item.kind.is_picture() {
            return self.picture(item, height, true);
        }
        let mut lines: Vec<(String, tk::ColorRole)> = Vec::new();
        match &item.full {
            Full::Text(t) => lines.extend(
                t.lines
                    .iter()
                    .take(POSTER_LINES)
                    .map(|l| (l.clone(), tk::ColorRole::Foreground)),
            ),
            Full::Json(t) => lines.extend(
                t.rows
                    .iter()
                    .take(POSTER_LINES)
                    .map(|r| (row_text(r), r.ink)),
            ),
            Full::Value(v) => {
                lines.push((v.ty.clone(), tk::ColorRole::Foreground));
                lines.push((v.summary.clone(), tk::ColorRole::Muted));
            }
            _ => lines.push((item.source.file_name(), tk::ColorRole::Muted)),
        }
        let mut tile = sunken(height)
            .p(theme::rem_space(tk::Space::Xs))
            .pt(theme::rem_of(
                size::line(tk::TypeRole::UiSmallStrong) + size::pad(),
            ))
            .child(badge(item.kind.label()));
        for (text, role) in lines {
            tile = tile.child(label(text, role).truncate());
        }
        tile
    }

    fn json_body(&self, tree: &super::json::JsonTree, height: f32, cx: &mut Context<Self>) -> Div {
        let step = tk::size(tk::Size::IconSmall) + tk::space(tk::Space::Xxs);
        let mut rows = div()
            .id("json")
            .role(Role::Tree)
            .aria_label("JSON")
            .w_full()
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .p(theme::rem_space(tk::Space::Xs))
            .flex()
            .flex_col();
        for (i, row) in tree.rows.iter().enumerate() {
            let path = row.path.clone();
            let mut line = div()
                .id(("json-row", i))
                .flex_none()
                .h(theme::rem_of(size::row_height()))
                .role(Role::TreeItem)
                .aria_level(row.depth as usize + 1)
                .aria_label(SharedString::from(match &row.key {
                    Some(key) => format!("{key}: {}", row.text),
                    None => row.text.to_string(),
                }))
                .flex()
                .items_center()
                .gap(theme::rem_space(tk::Space::Xxs))
                .whitespace_nowrap();
            line = match row.fold {
                Some(open) => line
                    .aria_expanded(open)
                    .key_context(crate::actions::ctx::TREE_ROW)
                    .tab_index(0)
                    .focus_visible(|s| s.bg(theme::hsla(tk::selection_wash())))
                    .on_key_down(cx.listener({
                        let path = path.clone();
                        let folds = |r: &super::json::Row| r.fold.is_some();
                        let next = tree.rows[i + 1..].iter().find(|r| folds(r));
                        let into = next.is_some_and(|r| r.depth > row.depth);
                        // Only rows that fold take the keyboard: so many of them lie between this one and the one around it.
                        let around = tree.rows[..i].iter().rposition(|r| r.depth < row.depth);
                        let back = around.map_or(0, |at| {
                            tree.rows[at..i].iter().filter(|r| folds(r)).count()
                        });
                        move |this, e: &KeyDownEvent, window, cx| {
                            use crate::rows::Turn;
                            match crate::rows::turn(&e.keystroke.key, Some(open)) {
                                Some(Turn::Open | Turn::Close) => this.toggle_fold(&path, cx),
                                Some(Turn::In) if into => window.focus_next(cx),
                                Some(Turn::In) => {}
                                Some(Turn::Out) => (0..back).for_each(|_| window.focus_prev(cx)),
                                None => return,
                            }
                            cx.stop_propagation();
                        }
                    }))
                    .cursor_pointer()
                    .hover(|s| s.bg(theme::color(tk::ColorRole::SurfaceRaised)))
                    .child(icon_rem(
                        if open {
                            Icon::CaretDown
                        } else {
                            Icon::CaretRight
                        },
                        tk::Size::IconSmall,
                        tk::ColorRole::Muted,
                    ))
                    .on_click(
                        cx.listener(move |this, _: &ClickEvent, _, cx| {
                            cx.stop_propagation();
                            this.toggle_fold(&path, cx)
                        }),
                    ),
                None => line.child(div().w(theme::rem_size(tk::Size::IconSmall)).flex_none()),
            };
            if let Some(key) = &row.key {
                line = line.child(label(format!("{key}:"), tk::ColorRole::Muted).flex_none());
            }
            let caret = tk::size(tk::Size::IconSmall) / 2.0;
            let guides = (0..row.depth).map(|at| {
                div()
                    .absolute()
                    .top_0()
                    .bottom_0()
                    .left(theme::rem_of(caret + step * at as f32))
                    .border_l_1()
                    .border_color(theme::color(tk::ColorRole::Border))
            });
            let line = line.child(label(row.text.clone(), row.ink));
            let inside = div()
                .relative()
                .flex_none()
                .pl(theme::rem_of(step * row.depth as f32))
                .children(guides)
                .child(line);
            rows = rows.child(inside);
        }
        let mut body = sunken(height).flex().flex_col().child(rows);
        if tree.hidden > 0 {
            body = body.child(footer(format!("\u{2026} {} more rows", tree.hidden)));
        }
        body
    }

    pub(super) fn strip(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let tile = theme::rem_size(tk::Size::ImageThumbnail);
        let mut strip = div()
            .id("strip")
            .w_full()
            .h(theme::rem_of(size::strip_height()))
            .flex()
            .items_start()
            .gap(theme::rem_space(tk::Space::Xs))
            .overflow_x_scroll();
        for (i, item) in self.items.iter().enumerate() {
            let selected = i == self.selected;
            let mut cell = div()
                .id(("tile", i))
                .relative()
                .flex_none()
                .w(tile)
                .h(tile)
                .overflow_hidden()
                .rounded(theme::rem_radius(tk::Radius::Small))
                .bg(theme::color(tk::ColorRole::SurfaceSunken))
                .border_color(theme::color(if selected {
                    tk::ColorRole::Accent
                } else {
                    tk::ColorRole::Border
                }))
                .cursor_pointer()
                .flex()
                .items_center()
                .justify_center()
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.select(i, cx)));
            cell = if selected {
                cell.border_2()
            } else {
                cell.border_1()
            };
            cell = match item.texture(true) {
                Some(tex) => cell.child(
                    img(tex.image.clone())
                        .size_full()
                        .object_fit(ObjectFit::Cover),
                ),
                None => cell.child(label(item.kind.label(), tk::ColorRole::Muted)),
            };
            strip = strip.child(cell);
        }
        if self.omitted > 0 {
            strip = strip.child(
                div()
                    .flex_none()
                    .self_center()
                    .type_role_rem(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Faint))
                    .child(format!("+{} more", self.omitted)),
            );
        }
        strip
    }
}

/// A line pinned under a scrolling body (the "more" counts).
fn footer(text: String) -> Div {
    div()
        .flex_none()
        .w_full()
        .h(theme::rem_of(size::caption_height()))
        .px(theme::rem_space(tk::Space::Xs))
        .flex()
        .items_center()
        .type_role_rem(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Faint))
        .child(text)
}

fn row_text(row: &Row) -> String {
    match &row.key {
        Some(k) => format!("{k}: {}", row.text),
        None => row.text.clone(),
    }
}

fn text_lines(lines: &[String]) -> Stateful<Div> {
    let mut col = div()
        .id("text")
        .w_full()
        .overflow_y_scroll()
        .p(theme::rem_space(tk::Space::Xs))
        .flex()
        .flex_col();
    for line in lines {
        col = col.child(
            div()
                .flex_none()
                .min_h(theme::rem_of(size::line(tk::TypeRole::Value)))
                .child(label(line.clone(), tk::ColorRole::Foreground)),
        );
    }
    col.flex_1().min_h_0()
}

/// The text a node is writing, with a scroll position the caller keeps.
pub fn writing(lines: &[String], height: f32, scroll: &ScrollHandle) -> Div {
    sunken(height).flex().flex_col().child(text_lines(lines).track_scroll(scroll))
}

fn text_body(t: &super::text::TextData, height: f32) -> Div {
    let mut body = sunken(height)
        .flex()
        .flex_col()
        .child(text_lines(&t.lines));
    if let Some(more) = t.more_label() {
        body = body.child(footer(more));
    }
    body
}

fn value_body(v: &ValueData, height: f32) -> Div {
    let gap = theme::rem_space(tk::Space::S);
    let chip = div()
        .flex_none()
        .px(theme::rem_space(tk::Space::Xs))
        .rounded(theme::rem_radius(tk::Radius::Small))
        .bg(theme::color(tk::ColorRole::Field))
        .type_role_rem(tk::TypeRole::UiSmallStrong)
        .text_color(theme::color(tk::ColorRole::Foreground))
        .child(v.ty.clone());
    let mut col = div()
        .id("value")
        .size_full()
        .overflow_y_scroll()
        .p(theme::rem_space(tk::Space::Xs))
        .flex()
        .flex_col()
        .gap(gap)
        .child(div().flex().child(chip))
        .child(
            div()
                .type_role_rem(tk::TypeRole::Ui)
                .text_color(theme::color(tk::ColorRole::Foreground))
                .child(v.summary.clone()),
        );
    if v.value_lines() > 0 {
        let mut block = div().flex().flex_col();
        if let Some(s) = &v.scalar {
            block = block.child(label(s.clone(), tk::ColorRole::Foreground));
        }
        for (key, text) in &v.items {
            block = block.child(
                div()
                    .flex()
                    .gap(theme::rem_space(tk::Space::S))
                    .child(label(key.clone(), tk::ColorRole::Faint).flex_none())
                    .child(
                        label(text.clone(), tk::ColorRole::Foreground)
                            .min_w_0()
                            .truncate(),
                    ),
            );
        }
        if v.items_more > 0 {
            block = block.child(label(
                format!("\u{2026} {} more", v.items_more),
                tk::ColorRole::Faint,
            ));
        }
        col = col.child(block);
    }
    if !v.meta.is_empty() {
        let mut table = div().flex().flex_col();
        for (key, text) in &v.meta {
            table = table.child(
                div()
                    .h(theme::rem_of(size::row_height()))
                    .flex()
                    .items_center()
                    .gap(theme::rem_space(tk::Space::S))
                    .child(
                        div()
                            .flex_none()
                            .w(theme::rem_size(tk::Size::PropertiesLabelWidth))
                            .child(label(key.clone(), tk::ColorRole::Muted).truncate()),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(label(text.clone(), tk::ColorRole::Foreground).truncate()),
                    ),
            );
        }
        if v.meta_more > 0 {
            table = table.child(label(
                format!("\u{2026} {} more", v.meta_more),
                tk::ColorRole::Faint,
            ));
        }
        col = col.child(table);
    }
    sunken(height).child(col)
}

impl Render for StillViewer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        for image in self.retired.drain(..) {
            let _ = window.drop_image(image);
        }
        let width = self.layout.width;
        self.want_poster_side(image::poster_side(width, window.scale_factor()));
        let root = div()
            .flex_none()
            .w(theme::rem_of(width))
            .h(theme::rem_of(self.preferred_height(width)))
            .flex()
            .flex_col()
            .gap(theme::rem_space(tk::Space::Xs))
            .overflow_hidden();
        let Some(item) = self.items.get(self.selected) else {
            return root.child(note(
                size::row_height() * 2.0,
                "Nothing to show",
                tk::ColorRole::Muted,
            ));
        };
        let root = root.child(self.stage(item, cx));
        if self.items.len() > 1 && self.lod != Lod::Silhouette {
            root.child(self.strip(cx))
        } else {
            root
        }
    }
}
