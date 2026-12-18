//! The body of the panel for each view mode: single, side by side, wipe, difference, mask. The
//! manifest diff has its own file (`table.rs`).

use gpui_kit::{prelude::FluentBuilder, *};
use graft_tokens as tk;
use image::RgbaImage;
use std::{cell::RefCell, rc::Rc, sync::Arc};

use super::item::{Loaded, OutputItem};
use super::panel::{OutputsPanel, ViewMode};
use super::mask::MaskEditor;
use super::overlay;
use super::surface::{Clip, Layer, PointerHandler, SurfacePaint, Xform, surface};
use super::ui::{message, tag, text_button};
use crate::icons::Icon;
use crate::theme::{self, StyledExt};

/// What a slot (A or B) can show.
enum Slot {
    Empty,
    /// Not a PNG: a media output, shown by the media slot.
    Media(OutputItem),
    Loading,
    Failed(String),
    Ready(Arc<Loaded>, bool),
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

impl OutputsPanel {
    fn slot(&self, which: Option<u64>) -> Slot {
        let Some(item) = self.selected(which) else { return Slot::Empty };
        if let Some(problem) = &item.problem {
            return Slot::Failed(problem.clone());
        }
        if !item.viewable() {
            return Slot::Media(item.clone());
        }
        match self.pixels.get(&item.id) {
            Some(super::panel::PixelState::Ready(l)) => Slot::Ready(l.clone(), item.has_alpha),
            Some(super::panel::PixelState::Failed(e)) => Slot::Failed(e.clone()),
            _ => Slot::Loading,
        }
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

    /// The media slot: every non-PNG record. Text, JSON and typed values show their first lines;
    /// video and audio show what the record knows (size, duration, rate, codec). "Open with system
    /// app" stays on all of them.
    fn media_slot(&self, item: &OutputItem, cx: &mut Context<Self>) -> AnyElement {
        let id = item.id;
        let kind = item.media();
        // Video, audio, text, JSON and values are shown by the media viewer (players, waveform, text).
        if kind != super::route::MediaKind::Other && kind != super::route::MediaKind::Image {
            return self.media_host(kind == super::route::MediaKind::Video, cx);
        }
        let facts = super::route::facts(&item.meta, item.width, item.height, item.duration_ms);
        let title = if facts.is_empty() { format!("{} ({})", item.name, kind.label()) } else { format!("{} ({}, {})", item.name, kind.label(), facts.join(", ")) };
        let open = text_button("open-file-card", "Open with system app", false, true).on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.open_external(id, cx)));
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
    fn guides(&self, dims: (u32, u32), rgba: Arc<RgbaImage>, cx: &mut App) -> Option<AnyElement> {
        super::guides::overlay(&overlay::OverlayCtx { dims, xform: self.xform, rgba, bounds: self.bounds.get(), hover: self.hover }, cx)
    }

    fn corner_tag(label: &'static str, fill: tk::ColorRole, right: bool) -> Div {
        let corner = div().absolute().top(theme::px_space(tk::Space::S)).child(tag(label, fill));
        if right { corner.right(theme::px_space(tk::Space::S)) } else { corner.left(theme::px_space(tk::Space::S)) }
    }

    pub(super) fn body(&mut self, cx: &mut Context<Self>) -> AnyElement {
        if self.items.is_empty() {
            return message(Icon::Gallery, if self.scanning { "Reading the outputs folder\u{2026}" } else { "Finished images, clips, sounds and 3D models appear here." }, tk::ColorRole::Faint)
                .into_any_element();
        }
        if let Some((_, _, media, mode)) = self.media_pair() {
            if media == crate::media::CompareMedia::Video && !crate::media::CompareMedia::Video.modes().contains(&mode) {
                return message(Icon::Info, "Video compare has wipe and side by side. Pick one of those modes.", tk::ColorRole::Muted).into_any_element();
            }
            return self.media_host(true, cx);
        }
        match self.mode {
            ViewMode::Single => self.single(cx),
            ViewMode::Side => self.side(cx),
            ViewMode::Wipe => self.wipe_view(cx),
            ViewMode::Difference => self.difference(cx),
            ViewMode::Onion => message(Icon::Gallery, "Ctrl+click another output to lay it over this one.", tk::ColorRole::Faint).into_any_element(),
            ViewMode::Manifest => self.manifest_table(),
            ViewMode::Mask => self.mask_view(cx),
        }
    }

    fn single(&mut self, cx: &mut Context<Self>) -> AnyElement {
        match self.slot(self.a) {
            Slot::Ready(l, alpha) => {
                let dims = l.rgba.dimensions();
                let spec = self.spec(dims, vec![Layer { image: l.render.clone(), clip: Clip::Full }], alpha, CursorStyle::OpenHand);
                let overlays = overlay::collect(&overlay::OverlayCtx { dims, xform: self.xform, rgba: l.rgba.clone(), bounds: self.bounds.get(), hover: self.hover }, cx);
                Self::fill(self.pane(0, spec, cx).children(overlays))
            }
            other => self.slot_message(&other, "Select an output below.", cx).unwrap_or_else(|| div().into_any_element()),
        }
    }

    fn side(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let (a, b) = (self.slot(self.a), self.slot(self.b));
        let gap = theme::px_space(tk::Space::Gutter);
        let mut row = div().size_full().flex().gap(gap).bg(theme::color(tk::ColorRole::Background));
        if self.compact {
            row = row.flex_col();
        }
        for (n, (slot, label, fill)) in [(a, "A", tk::ColorRole::Accent), (b, "B", tk::ColorRole::Label(3))].into_iter().enumerate() {
            let cell = match slot {
                Slot::Ready(l, alpha) => {
                    let spec = self.spec(l.rgba.dimensions(), vec![Layer { image: l.render.clone(), clip: Clip::Full }], alpha, CursorStyle::OpenHand);
                    let guides = self.guides(l.rgba.dimensions(), l.rgba.clone(), cx);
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
        let (Slot::Ready(la, alpha), Slot::Ready(lb, _)) = (&a, &b) else {
            let (slot, hint) = if matches!(a, Slot::Ready(..)) { (b, "Ctrl+click another output to compare with it.") } else { (a, "Select an output below.") };
            return self.slot_message(&slot, hint, cx).unwrap_or_else(|| div().into_any_element());
        };
        let layers = vec![
            Layer { image: la.render.clone(), clip: Clip::LeftOf(self.wipe) },
            Layer { image: lb.render.clone(), clip: Clip::RightOf(self.wipe) },
        ];
        let mut spec = self.spec(la.rgba.dimensions(), layers, *alpha, CursorStyle::ResizeLeftRight);
        spec.divider = Some(self.wipe);
        let guides = self.guides(la.rgba.dimensions(), la.rgba.clone(), cx);
        let pane = self.pane(0, spec, cx).children(guides).child(Self::corner_tag("A", tk::ColorRole::Accent, false)).child(Self::corner_tag("B", tk::ColorRole::Label(3), true));
        Self::fill(pane)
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
        let result = diff.result.clone();
        let spec = self.spec(result.size, vec![Layer { image: result.image.clone(), clip: Clip::Full }], false, CursorStyle::OpenHand);
        let resampled = if result.cropped { format!(" \u{b7} overlap {}\u{d7}{} only", result.size.0, result.size.1) } else { String::new() };
        let stats = format!(
            "mean \u{394} {:.2} / 255 \u{b7} max {} \u{b7} {:.1} % of pixels differ \u{b7} gain {}{resampled}",
            result.mean,
            result.max,
            result.changed_percent,
            self.gain.label()
        );
        let strip = div()
            .absolute()
            .left(theme::px_space(tk::Space::S))
            .bottom(theme::px_space(tk::Space::S))
            .px(theme::px_space(tk::Space::S))
            .py(theme::px_space(tk::Space::Xs))
            .rounded(theme::px_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .type_role(tk::TypeRole::Value)
            .child(stats);
        let guides = match &a {
            Slot::Ready(la, _) => self.guides(result.size, la.rgba.clone(), cx),
            _ => None,
        };
        let pane = self.pane(0, spec, cx).children(guides).child(strip);
        Self::fill(pane)
    }

    fn mask_view(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let Slot::Ready(l, alpha) = self.slot(self.a) else {
            let slot = self.slot(self.a);
            return self.slot_message(&slot, "Select a PNG output to paint a mask on.", cx).unwrap_or_else(|| div().into_any_element());
        };
        let dims = l.rgba.dimensions();
        let tint = tk::color(tk::ColorRole::Accent);
        let premultiplied = |c: f32| (c * MASK_ALPHA * 255.0).round() as u8;
        let tint = [premultiplied(tint.r), premultiplied(tint.g), premultiplied(tint.b), (MASK_ALPHA * 255.0).round() as u8];
        let overlay = self.mask.as_mut().map(|m| m.overlay(tint));
        let radius_px = self.mask.as_ref().map(|m| {
            let rect = self.xform.rect(self.bounds.get(), dims);
            m.radius * f32::from(rect.size.width) / dims.0.max(1) as f32
        });
        let mut spec = self.spec(dims, vec![Layer { image: l.render.clone(), clip: Clip::Full }], alpha, CursorStyle::Crosshair);
        spec.overlay = overlay;
        spec.brush = self.hover.zip(radius_px).filter(|(at, _)| self.bounds.get().contains(at));
        let toolbar = self.mask_toolbar(cx);
        let guides = self.guides(dims, l.rgba.clone(), cx);
        div().size_full().flex().flex_col().child(toolbar).child(self.pane(0, spec, cx).children(guides)).into_any_element()
    }

    fn mask_toolbar(&self, cx: &mut Context<Self>) -> Div {
        let Some(mask) = self.mask.as_ref() else { return div() };
        let (erase, radius, coverage) = (mask.erase, mask.radius, mask.coverage_percent());
        div()
            .w_full()
            .flex_none()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme::px_space(tk::Space::Xs))
            .px(crate::rows::inset())
            .pb(theme::px_space(tk::Space::Xs))
            .bg(theme::color(tk::ColorRole::Surface))
            .child(text_button("mask-paint", "Paint", !erase, true).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mask_edit(|m| m.erase = false, cx))))
            .child(text_button("mask-erase", "Erase", erase, true).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mask_edit(|m| m.erase = true, cx))))
            .child(text_button("mask-smaller", "\u{2212}", false, true).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mask_edit(|m| m.resize_brush(false), cx))))
            .child(div().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(format!("brush {radius:.0} px")))
            .child(text_button("mask-larger", "+", false, true).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mask_edit(|m| m.resize_brush(true), cx))))
            .child(text_button("mask-invert", "Invert", false, true).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mask_edit(MaskEditor::invert, cx))))
            .child(text_button("mask-clear", "Clear", false, true).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.mask_edit(MaskEditor::clear, cx))))
            .child(div().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(format!("{coverage:.1} % masked")))
            .child(div().flex_1())
            .child(text_button("mask-save", "Save mask", false, true).on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.save_mask(cx))))
    }
}
