//! The body of the panel for each view mode: single, side by side, wipe, difference, mask. The
//! manifest diff has its own file (`table.rs`).

use gpui_kit::{prelude::FluentBuilder, *};
use gpui_kit::component::slider::{Slider, SliderEvent, SliderState, SliderValue};
use graft_tokens as tk;
use image::RgbaImage;
use std::{cell::RefCell, rc::Rc, sync::Arc};

use super::item::OutputItem;
use super::panel::{OutputsPanel, ViewMode};
use super::mask::MaskEditor;
use super::overlay;
use super::pixels::{Picture, level_for};
use super::surface::{Clip, Layer, PointerHandler, SurfacePaint, Tint, Xform, surface};
use super::ui::{message, tag, text_button};
use crate::chrome::icon_button;
use crate::icons::Icon;
use crate::media::compare::same_shape;
use crate::popup;
use crate::theme::{self, StyledExt};

/// What a slot (A or B) can show.
enum Slot {
    Empty,
    /// Not a picture: a media output, shown by the media slot.
    Media(OutputItem),
    Loading,
    Failed(String),
    Ready(Picture),
}

/// Opacity of the mask tint.
const MASK_ALPHA: f32 = 0.55;

thread_local! {
    /// The guides and scopes over a single video in the viewer (one closure, so the player sees the same overlay).
    static VIDEO_OVERLAY: crate::media::video::PictureOverlay = Rc::new(video_overlay);
    /// The last video frame turned into RGBA for the scopes, keyed by the frame on screen.
    static FRAME_RGBA: RefCell<Option<(std::sync::Weak<RenderImage>, Arc<RgbaImage>)>> = const { RefCell::new(None) };
}

/// The frame's pixels as RGBA (the player holds BGRA), converted once per frame and only for the scopes.
fn frame_rgba(frame: &Arc<RenderImage>, dims: (u32, u32)) -> Arc<RgbaImage> {
    FRAME_RGBA.with(|slot| {
        let mut slot = slot.borrow_mut();
        if let Some((seen, rgba)) = slot.as_ref()
            && std::sync::Weak::ptr_eq(seen, &Arc::downgrade(frame))
        {
            return rgba.clone();
        }
        let mut bytes = frame.as_bytes(0).map(<[u8]>::to_vec).unwrap_or_default();
        for p in bytes.chunks_exact_mut(4) {
            p.swap(0, 2);
        }
        let rgba = Arc::new(RgbaImage::from_raw(dims.0, dims.1, bytes).unwrap_or_else(|| RgbaImage::new(dims.0.max(1), dims.1.max(1))));
        *slot = Some((Arc::downgrade(frame), rgba.clone()));
        rgba
    })
}

/// The overlays of the still viewer, drawn over the video frame on screen: the frame is fitted into the picture.
fn video_overlay(frame: &Arc<RenderImage>, bounds: Bounds<Pixels>, hover: Option<Point<Pixels>>, cx: &mut App) -> Vec<AnyElement> {
    if !overlay::shown() {
        return Vec::new();
    }
    let scopes = super::scopes::get().any();
    if !scopes && !super::guides::get().any() {
        return Vec::new();
    }
    let size = frame.size(0);
    let dims = (size.width.0.max(0) as u32, size.height.0.max(0) as u32);
    if dims.0 == 0 || dims.1 == 0 {
        return Vec::new();
    }
    // The guides need no pixels: a 1x1 stand-in skips the copy while the scopes are off.
    let rgba = if scopes { frame_rgba(frame, dims) } else { Arc::new(RgbaImage::new(1, 1)) };
    overlay::collect(&overlay::OverlayCtx { dims, xform: Xform::default(), rgba, bounds, hover }, cx)
}

/// A picture on its own, filling the rectangle of the view.
fn full(picture: &Picture) -> Layer {
    Layer { picture: picture.clone(), clip: Clip::Full, share: (1.0, 1.0) }
}

/// The pixels of a picture as far as they are read, for the readout.
fn rgba_of(picture: &Picture) -> Arc<RgbaImage> {
    picture.loaded.as_ref().map_or_else(|| Arc::new(RgbaImage::new(1, 1)), |l| l.rgba().clone())
}

/// What the view did about two pictures of different sizes; none when they are the same.
fn sizes_note(a: (u32, u32), b: (u32, u32)) -> Option<String> {
    let size = |(w, h): (u32, u32)| format!("{w}\u{d7}{h}");
    if a == b {
        None
    } else if same_shape(a, b) {
        Some(format!("B is scaled from {} to the {} of A", size(b), size(a)))
    } else {
        Some(format!("A is {}, B is {}: laid on each other from the top left, B is not scaled", size(a), size(b)))
    }
}

/// A note at the bottom of the view.
fn strip(text: String) -> Div {
    let edge = theme::px_space(tk::Space::S);
    div().absolute().left(edge).right(edge).bottom(edge).flex().child(
        // Wraps in a narrow panel.
        div()
            .min_w_0()
            .px(edge)
            .py(theme::px_space(tk::Space::Xs))
            .rounded(theme::px_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .type_role(tk::TypeRole::Value)
            .child(text),
    )
}

impl OutputsPanel {
    fn slot(&self, which: Option<u64>) -> Slot {
        let Some(item) = self.selected(which) else { return Slot::Empty };
        if let Some(problem) = &item.problem {
            return Slot::Failed(problem.clone());
        }
        if !item.viewable() {
            return Slot::Media(item.clone());
        }
        if let Some(problem) = self.pixels.get(&item.id).and_then(|p| p.failed.clone()) {
            return Slot::Failed(problem);
        }
        self.picture(item).map_or(Slot::Loading, Slot::Ready)
    }

    fn slot_message(&self, slot: &Slot, hint: &str, cx: &mut Context<Self>) -> Option<AnyElement> {
        Some(match slot {
            Slot::Empty => message(Icon::Gallery, hint.to_owned(), tk::ColorRole::Faint).into_any_element(),
            Slot::Loading => message(Icon::Clock, "Loading\u{2026}", tk::ColorRole::Faint).into_any_element(),
            Slot::Failed(e) => message(Icon::ErrorCircle, format!("Cannot show this output: {e}"), tk::ColorRole::Error).into_any_element(),
            Slot::Media(item) => self.media_slot(item, cx),
            Slot::Ready(..) => return None,
        })
    }

    /// The media slot: everything but pictures. Text, JSON and typed values show their first lines;
    /// video and audio show what the record knows (size, duration, rate, codec). "Open with system
    /// app" stays on all of them.
    fn media_slot(&self, item: &OutputItem, cx: &mut Context<Self>) -> AnyElement {
        let id = item.id;
        let kind = item.media();
        // Video, audio, text, JSON and values are shown by the media viewer (players, waveform, text).
        if kind != super::route::MediaKind::Other {
            return self.media_host(kind == super::route::MediaKind::Video, cx);
        }
        let facts = super::route::facts(&item.meta, item.width, item.height, item.duration_ms);
        let title = if facts.is_empty() { format!("{} ({})", item.name, kind.label()) } else { format!("{} ({}, {})", item.name, kind.label(), facts.join(", ")) };
        let open = text_button("open-file-card", "Open with System App", false, true).on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.open_external(id, cx)));
        let body = match &item.preview {
            Some(text) => div()
                .id("media-text")
                .w_full()
                .max_h(theme::px_size(tk::Size::ViewerMetaMax))
                .overflow_y_scroll()
                .p(theme::px_space(tk::Space::S))
                .rounded(theme::px_radius(tk::Radius::Small))
                .bg(theme::color(tk::ColorRole::SurfaceSunken))
                .text_color(theme::color(tk::ColorRole::Foreground))
                .type_role(tk::TypeRole::Value)
                .child(text.clone())
                .into_any_element(),
            None => div().into_any_element(),
        };
        message(Icon::Info, title, tk::ColorRole::Muted).child(body).child(open).into_any_element()
    }

    /// The media viewer filling the stage: it is laid out at the stage's measured size (the dock has
    /// no fixed width), so players and waveforms use all of it.
    fn media_host(&self, video: bool, cx: &mut Context<Self>) -> AnyElement {
        let stage = self.media_stage.clone();
        let b = stage.get();
        let (w, h) = (f32::from(b.size.width), f32::from(b.size.height));
        self.media.update(cx, |m, cx| m.fit_dock(w, h, cx));
        // Guides and scopes draw over a single video; compare views have none.
        let single = self.mode == ViewMode::Single && self.media_pair().is_none();
        let overlay = single.then(|| VIDEO_OVERLAY.with(Rc::clone));
        self.media.update(cx, |m, cx| m.set_video_overlay(overlay, cx));
        if w < 1.0 {
            // The stage is measured while painting: draw once more so the bodies get its size.
            cx.spawn(async move |this, cx| {
                cx.background_executor().timer(tk::timing::STAGE_MEASURE_RETRY).await;
                this.update(cx, |_, cx| cx.notify()).ok();
            })
            .detach();
        }
        div()
            .relative()
            .flex()
            .justify_center()
            .when(video, |d| d.items_center())
            .size_full()
            .overflow_hidden()
            .child(canvas(move |b, _, _| stage.set(b), |_, _, _, _| {}).absolute().inset_0())
            .child(self.media.clone())
            .into_any_element()
    }

    fn handler(&self, which: u8, cx: &mut Context<Self>) -> PointerHandler {
        let view = cx.entity();
        std::rc::Rc::new(move |event, bounds, window, cx| {
            view.update(cx, |panel, cx| panel.pointer(which, event, bounds, window, cx));
        })
    }

    fn spec(&self, dims: (u32, u32), layers: Vec<Layer>, checker: bool, cursor: CursorStyle) -> SurfacePaint {
        SurfacePaint {
            dims,
            layers,
            overlay: None,
            checker,
            xform: self.xform,
            divider: None,
            brush: None,
            cursor,
            sink: Some(self.bounds.clone()),
        }
    }

    /// A pane: the surface filling a relative box, so tags can sit on top of it.
    fn pane(&self, which: u8, spec: SurfacePaint, cx: &mut Context<Self>) -> Div {
        div().relative().flex_1().min_h_0().min_w_0().overflow_hidden().child(surface(spec, self.handler(which, cx)).absolute().top_0().left_0().size_full())
    }

    /// Give a pane the whole body area.
    fn fill(pane: Div) -> AnyElement {
        div().size_full().flex().child(pane).into_any_element()
    }

    /// The frame guides alone (side by side, wipe, difference, mask): the scopes belong to the single view.
    fn guides(&self, dims: (u32, u32), cx: &mut App) -> Option<AnyElement> {
        let rgba = Arc::new(RgbaImage::new(1, 1));
        super::guides::overlay(&overlay::OverlayCtx { dims, xform: self.xform, rgba, bounds: self.bounds.get(), hover: self.hover }, cx)
    }

    fn corner_tag(label: &'static str, fill: tk::ColorRole, right: bool) -> Div {
        let corner = div().absolute().top(theme::px_space(tk::Space::S)).child(tag(label, fill));
        if right { corner.right(theme::px_space(tk::Space::S)) } else { corner.left(theme::px_space(tk::Space::S)) }
    }

    pub(super) fn body(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        if self.items.is_empty() {
            return message(Icon::Gallery, if self.scanning { "Reading the outputs folder\u{2026}" } else { "Finished images, clips, sounds and 3D models appear here." }, tk::ColorRole::Faint)
                .into_any_element();
        }
        if self.media_pair().is_some() {
            return self.media_host(true, cx);
        }
        match self.mode {
            ViewMode::Single => self.single(cx),
            ViewMode::Side => self.side(cx),
            ViewMode::Wipe => self.wipe_view(cx),
            ViewMode::Difference => self.difference(cx),
            // The onion skin is the media viewer's, above; without its pair there is nothing to lay over the output.
            ViewMode::Onion => self.single(cx),
            ViewMode::Manifest => self.manifest_table(cx),
            ViewMode::Mask => self.mask_view(window, cx),
        }
    }

    fn single(&mut self, cx: &mut Context<Self>) -> AnyElement {
        match self.slot(self.a) {
            Slot::Ready(l) => {
                let dims = l.dims;
                let spec = self.spec(dims, vec![full(&l)], l.has_alpha(), CursorStyle::OpenHand);
                let ctx = overlay::OverlayCtx { dims, xform: self.xform, rgba: rgba_of(&l), bounds: self.bounds.get(), hover: self.hover };
                // The scopes wait for pixels to count.
                let overlays = if l.loaded.is_some() { overlay::collect(&ctx, cx) } else { super::guides::overlay(&ctx, cx).into_iter().collect() };
                Self::fill(self.pane(0, spec, cx).children(overlays))
            }
            other => self.slot_message(&other, "Select an output below.", cx).unwrap_or_else(|| div().into_any_element()),
        }
    }

    fn side(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let (a, b) = (self.slot(self.a), self.slot(self.b));
        let gap = theme::px_space(tk::Space::Gutter);
        let mut row = div().size_full().flex().gap(gap).bg(theme::color(tk::ColorRole::Background));
        if self.compact && self.full.is_none() {
            row = row.flex_col();
        }
        for (n, (slot, label, fill)) in [(a, "A", tk::ColorRole::Accent), (b, "B", tk::ColorRole::Label(3))].into_iter().enumerate() {
            let cell = match slot {
                Slot::Ready(l) => {
                    let spec = self.spec(l.dims, vec![full(&l)], l.has_alpha(), CursorStyle::OpenHand);
                    let guides = self.guides(l.dims, cx);
                    self.pane(n as u8, spec, cx).children(guides).child(Self::corner_tag(label, fill, false))
                }
                other => {
                    let hint = if n == 0 { "Select an output below." } else { "Ctrl+click another output to compare with it." };
                    let body = self.slot_message(&other, hint, cx).unwrap_or_else(|| div().into_any_element());
                    div().flex_1().min_w_0().bg(theme::color(tk::ColorRole::SurfaceSunken)).child(body)
                }
            };
            row = row.child(cell);
        }
        row.into_any_element()
    }

    fn wipe_view(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let (a, b) = (self.slot(self.a), self.slot(self.b));
        let (Slot::Ready(la), Slot::Ready(lb)) = (&a, &b) else {
            let (slot, hint) = if matches!(a, Slot::Ready(..)) { (b, "Ctrl+click another output to compare with it.") } else { (a, "Select an output below.") };
            return self.slot_message(&slot, hint, cx).unwrap_or_else(|| div().into_any_element());
        };
        let (da, db) = (la.dims, lb.dims);
        let layers = vec![
            Layer { picture: la.clone(), clip: Clip::LeftOf(self.wipe), share: (1.0, 1.0) },
            Layer { picture: lb.clone(), clip: Clip::RightOf(self.wipe), share: Self::share_of_b(da, db) },
        ];
        let mut spec = self.spec(da, layers, la.has_alpha(), CursorStyle::ResizeLeftRight);
        spec.divider = Some(self.wipe);
        let guides = self.guides(da, cx);
        let pane = self.pane(0, spec, cx).children(guides).child(Self::corner_tag("A", tk::ColorRole::Accent, false)).child(Self::corner_tag("B", tk::ColorRole::Label(3), true));
        Self::fill(pane.children(sizes_note(da, db).map(strip)))
    }

    fn difference(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let (a, b) = (self.slot(self.a), self.slot(self.b));
        if !matches!(a, Slot::Ready(..)) || !matches!(b, Slot::Ready(..)) {
            let (slot, hint) = if matches!(a, Slot::Ready(..)) { (b, "Ctrl+click another output to compare with it.") } else { (a, "Select an output below.") };
            return self.slot_message(&slot, hint, cx).unwrap_or_else(|| div().into_any_element());
        }
        let Some(diff) = self.diff.as_ref().filter(|d| Some(d.a) == self.a && Some(d.b) == self.b && d.gain == self.gain) else {
            return message(Icon::Clock, "Computing the difference\u{2026}", tk::ColorRole::Faint).into_any_element();
        };
        let size = diff.image.dims;
        let spec = self.spec(size, vec![full(&Picture::of(&diff.image))], false, CursorStyle::OpenHand);
        let sizes = match (&a, &b) {
            (Slot::Ready(a), Slot::Ready(b)) => sizes_note(a.dims, b.dims),
            _ => None,
        };
        let stats = format!(
            "mean \u{394} {:.2} / 255 \u{b7} max {} \u{b7} {:.1} % of pixels differ \u{b7} gain {}",
            diff.mean,
            diff.max,
            diff.changed_percent,
            self.gain.label()
        );
        let guides = self.guides(size, cx);
        let text = sizes.into_iter().fold(stats, |stats, sizes| format!("{stats}\n{sizes}"));
        Self::fill(self.pane(0, spec, cx).children(guides).child(strip(text)))
    }

    fn mask_view(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let Slot::Ready(l) = self.slot(self.a) else {
            let slot = self.slot(self.a);
            return self.slot_message(&slot, "Select a picture to paint a mask on.", cx).unwrap_or_else(|| div().into_any_element());
        };
        let dims = l.dims;
        let tint = tk::color(tk::ColorRole::Accent);
        let premultiplied = |c: f32| (c * MASK_ALPHA * 255.0).round() as u8;
        let tint = [premultiplied(tint.r), premultiplied(tint.g), premultiplied(tint.b), (MASK_ALPHA * 255.0).round() as u8];
        let view = self.bounds.get();
        let scale = f32::from(self.xform.rect(view, dims).size.width) / dims.0.max(1) as f32;
        let level = level_for(scale * self.scale);
        let within = |(x, y): (f32, f32)| (x.clamp(0.0, dims.0 as f32 - 1.0) as u32, y.clamp(0.0, dims.1 as f32 - 1.0) as u32);
        let (from, to) = (within(self.xform.to_image(view.origin, view, dims)), within(self.xform.to_image(view.bottom_right(), view, dims)));
        let (overlay, gone) = self.mask_mut().map(|m| (m.overlay(level, (from.0, from.1, to.0, to.1), tint), m.take_gone())).unzip();
        for image in gone.into_iter().flatten() {
            cx.drop_image(image, None);
        }
        let radius_px = self.mask().map(|m| m.radius * scale);
        let mut spec = self.spec(dims, vec![full(&l)], l.has_alpha(), CursorStyle::Crosshair);
        spec.overlay = overlay.map(|(size, squares, more)| Tint { size, squares, more });
        spec.brush = self.hover.zip(radius_px).filter(|(at, _)| self.bounds.get().contains(at));
        let toolbar = self.mask_toolbar(window, cx);
        let guides = self.guides(dims, cx);
        div().size_full().flex().flex_col().child(toolbar).child(self.pane(0, spec, cx).children(guides)).into_any_element()
    }

    /// The brush size, made on first use; the keys [ and ] move it too.
    fn brush_slider(&mut self, cx: &mut Context<Self>) -> Option<Entity<SliderState>> {
        let share = self.mask()?.brush_share();
        if self.brush.is_none() {
            let state = cx.new(|_| SliderState::new().min(0.0).max(1.0).step(0.01).default_value(share));
            let moved = cx.subscribe(&state, |this, _, event: &SliderEvent, cx| {
                if let SliderEvent::Change(SliderValue::Single(share)) = event {
                    this.mask_edit(|m| m.set_brush_share(*share), cx);
                }
            });
            self.brush = Some((state, moved));
        }
        self.brush.as_ref().map(|(state, _)| state.clone())
    }

    /// Two short rows, so the picture keeps the room: the tool and its size, then the steps and what they came to.
    fn mask_toolbar(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let Some(slider) = self.brush_slider(cx) else { return div() };
        let Some(mask) = self.mask() else { return div() };
        let (erase, radius, coverage) = (mask.erase, mask.radius, mask.coverage_percent());
        let (can_undo, can_redo, share) = (mask.can_undo(), mask.can_redo(), mask.brush_share());
        if (slider.read(cx).value().end() - share).abs() > 0.005 {
            slider.update(cx, |s, cx| s.set_value(share, window, cx));
        }
        // In the full view there is room for one row, and the slider needs no whole window.
        let full = self.full.is_some();
        let row = || div().map(|d| if full { d.flex_none() } else { d.w_full() }).flex().items_center().gap(theme::px_space(tk::Space::Xs)).px(theme::px_space(tk::Space::S)).pb(theme::px_space(tk::Space::Xs));
        let note = |text: String| div().flex_none().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(text);
        let act = |id: &'static str, glyph: Icon, on: bool, enabled: bool, said: &'static str| {
            self.button(icon_button(id, glyph, on, enabled)).aria_label(said).tooltip(move |window, cx| popup::tooltip(said, window, cx))
        };
        let brush = row()
            .child(act("mask-paint", Icon::Edit, !erase, true, "Paint (E)").on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mask_edit(|m| m.erase = false, cx))))
            .child(act("mask-erase", Icon::Erase, erase, true, "Erase (E)").on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mask_edit(|m| m.erase = true, cx))))
            .child(div().map(|d| if full { d.w(theme::px_size(tk::Size::MenuMinWidth)) } else { d.flex_1().min_w_0() }).px(theme::px_space(tk::Space::S)).child(Slider::new(&slider).accessibility_label("Brush size")))
            .child(note(format!("{radius:.0} px")));
        let steps = row()
            .child(act("mask-undo", Icon::Undo, false, can_undo, "Undo the last stroke (Ctrl+Z)").on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mask_edit(MaskEditor::undo, cx))))
            .child(act("mask-redo", Icon::Redo, false, can_redo, "Do it again (Ctrl+Shift+Z)").on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mask_edit(MaskEditor::redo, cx))))
            .child(act("mask-invert", Icon::Swap, false, true, "Invert").on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mask_edit(MaskEditor::invert, cx))))
            .child(self.button(text_button("mask-clear", "Clear", false, true)).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mask_edit(MaskEditor::clear, cx))))
            .child(note(format!("{coverage:.1} %")))
            .when(!full, |d| d.child(div().flex_1()))
            .child(self.button(text_button("mask-save", "Create Mask File", false, true)).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.save_mask(cx))));
        div().debug_selector(|| "mask-toolbar".into()).w_full().flex_none().flex().when(!full, |d| d.flex_col()).bg(theme::color(tk::ColorRole::Surface)).child(brush).child(steps)
    }
}

#[cfg(test)]
mod tests {
    use super::sizes_note;

    #[test]
    fn the_view_says_what_it_did_about_two_sizes() {
        assert_eq!(sizes_note((640, 480), (640, 480)), None);
        assert_eq!(sizes_note((640, 480), (1280, 960)).unwrap(), "B is scaled from 1280\u{d7}960 to the 640\u{d7}480 of A");
        assert!(sizes_note((640, 480), (480, 640)).unwrap().contains("not scaled"));
        // An upscaler rounds to whole pixels.
        assert!(sizes_note((1023, 767), (2048, 1536)).unwrap().starts_with("B is scaled"));
    }
}
