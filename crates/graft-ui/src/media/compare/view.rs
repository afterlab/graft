//! The compare view's element: the picture (per mode), the mode switcher and the rows under it. Sizes
//! are rems of token values, so the view scales with the canvas zoom inside node cards.

use std::sync::Arc;

use gpui_kit::*;
use graft_tokens as tk;

use super::{
    diff::Gain,
    layout::{self, Row},
    mode::{CompareMode, same_shape},
    viewer::{Body, CompareView, Drag},
};
use crate::icons::{Icon, icon_rem};
use crate::media::widgets::{button, label, timecode};
use crate::opener;
use crate::theme::{self, StyledExt};

/// One side's picture: an image sized in design px at the box's scale, or a video frame that fits the box.
enum Layer {
    Sized(Arc<RenderImage>, f32, f32),
    Fitted(Arc<RenderImage>),
}

impl Layer {
    /// The layer as an element; a fitted frame covers the whole `picture` box (width, height), also
    /// inside a narrower clip.
    fn element(self, picture: (f32, f32)) -> Div {
        let layer = div().absolute().left_0().top_0();
        match self {
            Layer::Sized(image, w, h) => layer
                .w(theme::rem_of(w))
                .h(theme::rem_of(h))
                .child(img(image).size_full().object_fit(ObjectFit::Fill)),
            Layer::Fitted(image) => layer
                .w(theme::rem_of(picture.0))
                .h(theme::rem_of(picture.1))
                .child(img(image).size_full().object_fit(ObjectFit::Contain)),
        }
    }
}

impl CompareView {
    fn layer(&self, side: usize, scale: f32, cx: &App) -> Option<Layer> {
        match &self.body {
            Body::Images(pair) => {
                let tex = pair.shown(side)?;
                let size = pair.dims()[side].unwrap_or(tex.original);
                Some(Layer::Sized(tex.image.clone(), size.0 as f32 * scale, size.1 as f32 * scale))
            }
            Body::Video(pair) => {
                let player = if side == 0 { &pair.a } else { &pair.b };
                player.read(cx).picture_image().map(Layer::Fitted)
            }
            Body::Audio(_) | Body::Empty => None,
        }
    }

    /// The file shown on a side.
    fn file_of(&self, side: usize, cx: &App) -> Option<std::path::PathBuf> {
        match &self.body {
            Body::Images(pair) => pair.paths().map(|(a, b)| if side == 0 { a } else { b }),
            Body::Video(pair) => [&pair.a, &pair.b][side].read(cx).file(),
            Body::Audio(_) | Body::Empty => None,
        }
    }

    /// Design px per image px: the box shows the union of both pictures' sizes.
    fn scale(&self, box_w: f32) -> f32 {
        match &self.body {
            Body::Images(pair) => box_w / pair.union().0 as f32,
            _ => 1.0,
        }
    }

    fn badge(text: impl Into<SharedString>, role: tk::ColorRole) -> Div {
        div()
            .px(theme::rem_space(tk::Space::Xs))
            .rounded(theme::rem_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .type_role_rem(tk::TypeRole::UiSmallStrong)
            .text_color(theme::color(role))
            .child(text.into())
    }

    /// A and B labels in the corners of a box.
    fn side_labels(left: bool, right: bool) -> Div {
        let row = div()
            .absolute()
            .top(theme::rem_space(tk::Space::Xs))
            .left(theme::rem_space(tk::Space::Xs))
            .right(theme::rem_space(tk::Space::Xs))
            .flex()
            .justify_between();
        let mark = |on: bool, t: &'static str| {
            div().children(on.then(|| Self::badge(t, tk::ColorRole::Foreground)))
        };
        row.child(mark(left, "A")).child(mark(right, "B"))
    }

    /// What to say over the picture: failures, loading.
    fn status(&self, cx: &App) -> Option<Div> {
        let (text, role) = match &self.body {
            Body::Empty => ("Nothing to compare".to_owned(), tk::ColorRole::Muted),
            Body::Images(pair) if pair.is_empty() => {
                ("Nothing to compare".to_owned(), tk::ColorRole::Muted)
            }
            Body::Images(pair) => match (&pair.error, pair.showable()) {
                (Some(e), _) => (e.clone(), tk::ColorRole::Error),
                (None, false) => ("Loading".to_owned(), tk::ColorRole::Muted),
                _ => return None,
            },
            Body::Video(pair) => [&pair.a, &pair.b]
                .iter()
                .find_map(|p| p.read(cx).picture_status())?,
            Body::Audio(_) => return None,
        };
        Some(
            div()
                .absolute()
                .size_full()
                .p(theme::rem_space(tk::Space::S))
                .flex()
                .items_center()
                .justify_center()
                .type_role_rem(tk::TypeRole::UiSmall)
                .text_color(theme::color(role))
                .child(text),
        )
    }

    fn picture_frame(box_w: f32, box_h: f32) -> Div {
        div()
            .relative()
            .flex_none()
            .w(theme::rem_of(box_w))
            .h(theme::rem_of(box_h))
            .overflow_hidden()
            .bg(theme::color(tk::ColorRole::CanvasBlack))
    }

    fn wipe_box(
        &self,
        box_w: f32,
        box_h: f32,
        scale: f32,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let at = self.wipe.clamp(0.0, 1.0);
        let mut frame = Self::picture_frame(box_w, box_h);
        if let Some(b) = self.layer(1, scale, cx) {
            frame = frame.child(b.element((box_w, box_h)));
        }
        if let Some(a) = self.layer(0, scale, cx) {
            frame = frame.child(
                div()
                    .absolute()
                    .left_0()
                    .top_0()
                    .h_full()
                    .w(theme::rem_of(box_w * at))
                    .overflow_hidden()
                    .child(a.element((box_w, box_h))),
            );
        }
        let edge = tk::size(tk::Size::SelectionEdge);
        let handle = tk::size(tk::Size::IconSmall);
        frame = frame
            .child(
                div()
                    .absolute()
                    .top_0()
                    .h_full()
                    .left(theme::rem_of(box_w * at - edge / 2.0))
                    .w(theme::rem_of(edge))
                    .bg(theme::color(tk::ColorRole::Foreground)),
            )
            .child(
                div()
                    .absolute()
                    .top(theme::rem_of(box_h / 2.0 - handle / 2.0))
                    .left(theme::rem_of(box_w * at - handle / 2.0))
                    .size(theme::rem_of(handle))
                    .rounded_full()
                    .bg(theme::color(tk::ColorRole::Foreground)),
            )
            .child(Self::side_labels(at > 0.12, at < 0.88))
            .children(self.status(cx))
            .child(self.follow(self.picture_bounds.clone(), Drag::Wipe, cx));
        let bounds = self.picture_bounds.clone();
        frame.id("wipe").cursor_col_resize().on_mouse_down(
            MouseButton::Left,
            cx.listener(move |this, e: &MouseDownEvent, _, cx| {
                if let Some(f) = bounds.fraction(e.position.x) {
                    this.drag = Some(Drag::Wipe);
                    this.drag_to(Drag::Wipe, f, cx);
                }
            }),
        )
    }

    fn onion_box(&self, box_w: f32, box_h: f32, scale: f32, cx: &App) -> Div {
        let mut frame = Self::picture_frame(box_w, box_h);
        if let Some(a) = self.layer(0, scale, cx) {
            frame = frame.child(a.element((box_w, box_h)));
        }
        if let Some(b) = self.layer(1, scale, cx) {
            frame = frame.child(
                div()
                    .absolute()
                    .size_full()
                    .opacity(self.opacity)
                    .child(b.element((box_w, box_h))),
            );
        }
        frame
            .child(Self::side_labels(true, true))
            .children(self.status(cx))
    }

    fn diff_box(&self, box_w: f32, box_h: f32, scale: f32) -> Div {
        let mut frame =
            Self::picture_frame(box_w, box_h).bg(theme::color(tk::ColorRole::SurfaceSunken));
        let Body::Images(pair) = &self.body else {
            return frame;
        };
        match (&pair.diff, pair.dims()) {
            (Some(diff), [Some(a), Some(b)]) => {
                // The overlap of the two pictures, from their top-left corner.
                let (w, h) = (a.0.min(b.0) as f32 * scale, a.1.min(b.1) as f32 * scale);
                frame = frame.child(Layer::Sized(diff.image.clone(), w, h).element((box_w, box_h)));
            }
            _ if pair.ready() => {
                frame = frame.child(Self::centered(
                    "Computing the difference",
                    tk::ColorRole::Muted,
                ));
            }
            _ => {}
        }
        if let Some(e) = &pair.error {
            frame = frame.child(Self::centered(e.clone(), tk::ColorRole::Error));
        } else if !pair.showable() {
            frame = frame.child(Self::centered("Loading", tk::ColorRole::Muted));
        }
        frame
    }

    fn centered(text: impl Into<SharedString>, role: tk::ColorRole) -> Div {
        div()
            .absolute()
            .size_full()
            .p(theme::rem_space(tk::Space::S))
            .flex()
            .items_center()
            .justify_center()
            .type_role_rem(tk::TypeRole::UiSmall)
            .text_color(theme::color(role))
            .child(text.into())
    }

    fn picture(&self, cx: &mut Context<Self>) -> Div {
        let ((box_w, box_h), area_h) = self.picture_size(self.layout.width);
        let scale = self.scale(box_w);
        let row = div()
            .w_full()
            .h(theme::rem_of(area_h))
            .flex()
            .items_center()
            .justify_center()
            .gap(theme::rem_of(layout::gap()))
            .bg(theme::color(tk::ColorRole::SurfaceSunken));
        match self.mode {
            CompareMode::Wipe => row.child(self.wipe_box(box_w, box_h, scale, cx)),
            CompareMode::Onion => row.child(self.onion_box(box_w, box_h, scale, cx)),
            CompareMode::Difference => row.child(self.diff_box(box_w, box_h, scale)),
            CompareMode::SideBySide => {
                let side = |n: usize| {
                    let mut frame = Self::picture_frame(box_w, box_h);
                    if let Some(layer) = self.layer(n, scale, cx) {
                        frame = frame.child(layer.element((box_w, box_h)));
                    }
                    let frame = frame.child(Self::side_labels(n == 0, n == 1)).id(("compare-side", n));
                    opener::opens(frame, self.file_of(n, cx))
                };
                row.child(side(0).children(self.status(cx))).child(side(1))
            }
        }
    }

    fn mode_row(&self, cx: &mut Context<Self>) -> Div {
        let media = self.media().map_or(&CompareMode::IMAGE[..], |m| m.modes());
        let roomy = self.layout.width >= tk::size(tk::Size::CompareRoomyWidth);
        let mut row = div()
            .w_full()
            .h(theme::rem_of(Row::Modes.height()))
            .flex()
            .gap(theme::rem_space(tk::Space::Xxs));
        for (i, mode) in media.iter().copied().enumerate() {
            let active = self.mode == mode;
            let text = if roomy {
                mode.long_label()
            } else {
                mode.label()
            };
            row = row.child(
                button(("mode", i), active)
                    .flex_1()
                    .child(label(
                        text,
                        if active {
                            tk::ColorRole::OnAccent
                        } else {
                            tk::ColorRole::Foreground
                        },
                    ))
                    .on_click(cx.listener(move |v, _: &ClickEvent, _, cx| v.pick_mode(mode, cx))),
            );
        }
        row
    }

    fn batch_row(&self, cx: &mut Context<Self>) -> Div {
        let Body::Images(pair) = &self.body else {
            return div();
        };
        let (index, len) = (pair.index, pair.len());
        div()
            .w_full()
            .h(theme::rem_of(Row::Batch.height()))
            .flex()
            .items_center()
            .gap(theme::rem_space(tk::Space::Xxs))
            .child(
                button("prev", false)
                    .child(label("<", tk::ColorRole::Foreground))
                    .on_click(cx.listener(move |v, _: &ClickEvent, _, cx| {
                        v.select(index.saturating_sub(1), cx)
                    })),
            )
            .child(div().flex_1().flex().justify_center().child(label(
                format!("Pair {} / {len}", index + 1),
                tk::ColorRole::Muted,
            )))
            .child(
                button("next", false)
                    .child(label(">", tk::ColorRole::Foreground))
                    .on_click(cx.listener(move |v, _: &ClickEvent, _, cx| v.select(index + 1, cx))),
            )
    }

    fn gain_row(&self, cx: &mut Context<Self>) -> Div {
        let mut row = div()
            .w_full()
            .h(theme::rem_of(Row::Gain.height()))
            .flex()
            .items_center()
            .gap(theme::rem_space(tk::Space::Xxs))
            .child(label("Gain", tk::ColorRole::Muted).mr(theme::rem_space(tk::Space::Xs)));
        for (i, gain) in Gain::ALL.into_iter().enumerate() {
            let active = self.gain == gain;
            row = row.child(
                button(("gain", i), active)
                    .flex_1()
                    .child(label(
                        gain.label(),
                        if active {
                            tk::ColorRole::OnAccent
                        } else {
                            tk::ColorRole::Foreground
                        },
                    ))
                    .on_click(cx.listener(move |v, _: &ClickEvent, _, cx| v.set_gain(gain, cx))),
            );
        }
        row
    }

    fn caption(rows: Row, lines: Vec<(String, tk::ColorRole)>) -> Div {
        let mut block = div()
            .w_full()
            .h(theme::rem_of(rows.height()))
            .flex()
            .flex_col()
            .justify_center()
            .overflow_hidden()
            .type_role_rem(tk::TypeRole::UiSmall);
        for (text, role) in lines {
            block = block.child(div().text_color(theme::color(role)).child(text));
        }
        block
    }

    fn stats_row(&self) -> Div {
        let lines = match &self.body {
            Body::Images(pair) => match &pair.diff {
                Some(d) => {
                    let s = &d.stats;
                    vec![
                        (
                            format!(
                                "mean {:.2}  max {}  changed {:.1}%",
                                s.mean_all, s.max, s.changed_percent
                            ),
                            tk::ColorRole::Foreground,
                        ),
                        (
                            format!("R {:.2}  G {:.2}  B {:.2}", s.mean[0], s.mean[1], s.mean[2]),
                            tk::ColorRole::Muted,
                        ),
                    ]
                }
                None => vec![("Computing".to_owned(), tk::ColorRole::Muted)],
            },
            _ => Vec::new(),
        };
        Self::caption(Row::Stats, lines)
    }

    fn mismatch_row(&self) -> Div {
        let mut role = tk::ColorRole::Warn;
        let text = match &self.body {
            Body::Images(pair) => pair.mismatch().map_or_else(String::new, |(a, b)| {
                if same_shape(a, b) {
                    role = tk::ColorRole::Muted;
                    return format!("B is scaled from {}\u{d7}{} to the {}\u{d7}{} of A.", b.0, b.1, a.0, a.1);
                }
                format!(
                    "Sizes differ: A {}\u{d7}{}, B {}\u{d7}{}. Aligned at the top left, B is not resized.",
                    a.0, a.1, b.0, b.1
                )
            }),
            _ => String::new(),
        };
        Self::caption(Row::Mismatch, vec![(text, role)])
    }

    fn scrub_row(&self, cx: &mut Context<Self>) -> Div {
        let Body::Video(pair) = &self.body else {
            return div();
        };
        let (t, total) = pair.time(cx);
        let fraction = if total > 0.0 {
            (t / total).clamp(0.0, 1.0) as f32
        } else {
            0.0
        };
        div()
            .w_full()
            .h(theme::rem_of(Row::Scrub.height()))
            .child(self.bar("scrub", fraction, Drag::Scrub, &self.bar_bounds, cx))
    }

    fn transport_row(&self, cx: &mut Context<Self>) -> Div {
        let Body::Video(pair) = &self.body else {
            return div();
        };
        let playing = pair.playing(cx);
        let (t, total) = pair.time(cx);
        let looping = pair.looping(cx);
        let (fa, fb) = pair.frames(cx);
        let roomy = self.layout.width >= tk::size(tk::Size::PanelMinWidth);
        let frames = match (fa, fb) {
            (Some(a), Some(b)) if roomy => format!("A #{a}  B #{b}"),
            _ => String::new(),
        };
        let (glyph, ink) = if playing {
            (Icon::Pause, tk::ColorRole::OnAccent)
        } else {
            (Icon::Play, tk::ColorRole::Foreground)
        };
        let step = |id: &'static str, glyph: Icon, delta: i64, cx: &mut Context<Self>| {
            button(id, false)
                .child(icon_rem(
                    glyph,
                    tk::Size::IconSmall,
                    tk::ColorRole::Foreground,
                ))
                .on_click(cx.listener(move |v, _: &ClickEvent, _, cx| {
                    if let Body::Video(p) = &v.body {
                        p.step(delta, cx);
                    }
                }))
        };
        div()
            .w_full()
            .h(theme::rem_of(Row::Transport.height()))
            .flex()
            .items_center()
            .gap(theme::rem_space(tk::Space::Xxs))
            .child(
                button("play", playing)
                    .child(icon_rem(glyph, tk::Size::IconSmall, ink))
                    .on_click(cx.listener(|v, _: &ClickEvent, _, cx| {
                        if let Body::Video(p) = &v.body {
                            p.toggle(cx);
                        }
                    })),
            )
            .child(step("back", Icon::StepBack, -1, cx))
            .child(step("fwd", Icon::StepForward, 1, cx))
            .child(
                label(
                    format!("{} / {}", timecode(t), timecode(total)),
                    tk::ColorRole::Muted,
                )
                .flex_none(),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .flex()
                    .justify_end()
                    .child(label(frames, tk::ColorRole::Faint)),
            )
            .child(
                button("loop", looping)
                    .child(icon_rem(
                        Icon::Repeat,
                        tk::Size::IconSmall,
                        if looping {
                            tk::ColorRole::OnAccent
                        } else {
                            tk::ColorRole::Muted
                        },
                    ))
                    .on_click(cx.listener(move |v, _: &ClickEvent, _, cx| {
                        if let Body::Video(p) = &v.body {
                            p.set_looping(!looping, cx);
                        }
                    })),
            )
    }

    fn row(&self, row: Row, window: &Window, cx: &mut Context<Self>) -> Div {
        match row {
            Row::Modes => self.mode_row(cx),
            Row::Batch => self.batch_row(cx),
            Row::Gain => self.gain_row(cx),
            Row::Stats => self.stats_row(),
            Row::Opacity => self.opacity_row(window, cx),
            Row::Mismatch => self.mismatch_row(),
            Row::Scrub => self.scrub_row(cx),
            Row::Transport => self.transport_row(cx),
        }
    }
}

impl Render for CompareView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        for image in self.retired.drain(..) {
            let _ = window.drop_image(image);
        }
        let width = self.layout.width;
        let root = div()
            .flex_none()
            .w(theme::rem_of(width))
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::SurfaceSunken));
        // An audio compare is its player: it pauses itself when hidden.
        if let Body::Audio(player) = &self.body {
            return root.child(player.clone());
        }
        if !self.active() {
            self.typing.close();
            // Hidden, culled or coarse: the same box, nothing inside (and no textures held); a
            // compare at compact detail shows its pictures without the controls.
            let root = root.h(theme::rem_of(self.preferred_height(width)));
            return if self.shows_picture() {
                root.child(self.picture(cx))
            } else {
                root
            };
        }
        // The players are not children of this view: it advances them.
        self.sync_video(window, cx);
        self.follow_opacity(window, cx);
        let mut controls = div()
            .w_full()
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::rem_of(layout::gap()))
            .px(theme::rem_of(layout::gap()))
            .py(theme::rem_of(layout::gap()));
        let rows = self.rows();
        let rows_total = layout::rows_height(&rows);
        if rows.is_empty() {
            return root.child(self.picture(cx));
        }
        let mut extra = self.row_extra.clone().map(|f| f(window, cx));
        for row in rows {
            let built = self.row(row, window, cx);
            let built = if row == Row::Transport { built.children(extra.take()) } else { built };
            controls = controls.child(built);
        }
        let picture = self.picture(cx);
        match (&self.body, self.layout.stage) {
            // In the Outputs viewer a video pair fills the stage like a single clip: the picture centred in what
            // the controls leave, the controls on the bottom edge.
            (Body::Video(_), Some(stage)) => root
                .h(theme::rem_of(stage + rows_total))
                .child(
                    div()
                        .w_full()
                        .flex_1()
                        .min_h_0()
                        .flex()
                        .items_center()
                        .justify_center()
                        .overflow_hidden()
                        .bg(theme::color(tk::ColorRole::SurfaceSunken))
                        .child(picture),
                )
                .child(controls),
            _ => root.child(picture).child(controls),
        }
    }
}
