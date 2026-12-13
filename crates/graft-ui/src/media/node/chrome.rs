//! The host's element: the body, the loader row (file name, choose button, frame range), the drop
//! zone, the numbers under a list of clips, and the pick and drop handling.

use std::path::{Path, PathBuf};

use gpui_kit::*;
use graft_tokens as tk;

use super::{MediaHost, body::Body, loader::Loader};
use crate::canvas::viewport::Lod;
use crate::media::{
    MediaEvent, MediaSource,
    video::transport_height,
    widgets::{button, label, timecode},
};
use crate::theme;

/// Design height of the loader row (and the range line under it when there is one).
pub(super) fn height(loader: &Loader, has_file: bool) -> f32 {
    let row = tk::size(tk::Size::NodeControl) + tk::space(tk::Space::Xs) * 2.0;
    let range = has_file && loader.range.as_ref().and_then(|r| r.label()).is_some();
    row + if range { tk::size(tk::Size::NodeControl) } else { 0.0 }
}

fn picture_box(width: f32, height: f32, role: tk::ColorRole) -> Div {
    div()
        .relative()
        .flex_none()
        .w(theme::rem_of(width))
        .h(theme::rem_of(height))
        .flex()
        .items_center()
        .justify_center()
        .overflow_hidden()
        .bg(theme::color(role))
}

impl MediaHost {
    /// A video below full detail: its still frame (compact) or a plain box (silhouette).
    fn video_still(&self, width: f32, cx: &App) -> AnyElement {
        let Body::Video(p) = &self.body else { return div().into_any_element() };
        let player = p.read(cx);
        let height = player.preferred_height(width) - transport_height();
        let mut picture = picture_box(width, height, tk::ColorRole::CanvasBlack);
        if let Some(frame) = player.picture_image().filter(|_| self.lod == Lod::Compact) {
            picture = picture.child(img(frame).size_full().object_fit(ObjectFit::Contain));
        }
        div()
            .flex_none()
            .w(theme::rem_of(width))
            .child(picture)
            .child(div().w_full().h(theme::rem_of(transport_height())).bg(theme::color(tk::ColorRole::SurfaceSunken)))
            .into_any_element()
    }

    fn audio_still(&self, width: f32, cx: &App) -> AnyElement {
        let Body::Audio(p) = &self.body else { return div().into_any_element() };
        let player = p.read(cx);
        let text = if self.lod == Lod::Compact { format!("Audio, {}", timecode(player.duration())) } else { String::new() };
        picture_box(width, player.preferred_height(), tk::ColorRole::SurfaceSunken)
            .child(label(text, tk::ColorRole::Muted))
            .into_any_element()
    }

    fn empty(&self, width: f32, cx: &App) -> AnyElement {
        let text = self.loader.as_ref().map_or_else(|| "Nothing to show yet".to_string(), Loader::prompt);
        picture_box(width, self.body_height(width, cx), tk::ColorRole::SurfaceSunken)
            .child(label(text, tk::ColorRole::Muted))
            .into_any_element()
    }

    fn body_element(&self, width: f32, cx: &App) -> AnyElement {
        let live = self.lod == Lod::Full;
        match &self.body {
            Body::Still(v) => v.clone().into_any_element(),
            Body::Compare(v) => v.clone().into_any_element(),
            Body::Video(p) if live => p.clone().into_any_element(),
            Body::Video(_) => self.video_still(width, cx),
            Body::Audio(p) if live => p.clone().into_any_element(),
            Body::Audio(_) => self.audio_still(width, cx),
            Body::Empty => self.empty(width, cx),
        }
    }

    /// The numbers under a list of clips or sounds.
    fn strip(&self, cx: &mut Context<Self>) -> Option<Div> {
        (self.strip_height() > 0.0).then(|| {
            let side = theme::rem_space(tk::Space::Xs);
            div().flex().gap(side).py(side).children((0..self.sources.len()).map(|i| {
                let role = if i == self.selected { tk::ColorRole::Foreground } else { tk::ColorRole::Muted };
                button(("pick-item", i), i == self.selected)
                    .child(label((i + 1).to_string(), role))
                    .on_click(cx.listener(move |this, _, _, cx| this.select(i, cx)))
            }))
        })
    }

    fn loader_row(&self, loader: &Loader, cx: &mut Context<Self>) -> Div {
        let side = theme::rem_space(tk::Space::Xs);
        let name = loader.path.as_deref().map_or_else(
            || "No file".to_string(),
            |p| MediaSource::from_path(p).file_name(),
        );
        let role = if loader.path.is_some() { tk::ColorRole::Foreground } else { tk::ColorRole::Muted };
        let mut column = div().flex_none().flex().flex_col().child(
            div()
                .flex()
                .items_center()
                .gap(side)
                .py(side)
                .child(div().flex_1().min_w_0().overflow_hidden().child(label(name, role).whitespace_nowrap().text_ellipsis_start()))
                .child(
                    button("choose-file", false)
                        .child(label("Choose file", tk::ColorRole::Foreground))
                        .on_click(cx.listener(|this, _, _, cx| this.pick(cx))),
                ),
        );
        if let Some(text) = loader.range.as_ref().filter(|_| loader.path.is_some()).and_then(|r| r.label()) {
            column = column.child(label(text, tk::ColorRole::Muted));
        }
        column
    }

    /// Open the file dialog for the loader's family.
    fn pick(&mut self, cx: &mut Context<Self>) {
        let options = PathPromptOptions { files: true, directories: false, multiple: false, prompt: None };
        let picked = cx.prompt_for_paths(options);
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = picked.await else { return };
            let Some(path) = paths.into_iter().next() else { return };
            this.update(cx, |host, cx| host.choose(path, cx)).ok();
        })
        .detach();
    }

    /// A file arrived by pick or drop: check its family, show it, tell the host.
    pub(super) fn choose(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let Some(loader) = &self.loader else { return };
        match loader.accepts(&path) {
            Ok(()) => {
                let (kind, extensions) = (loader.kind, loader.extensions.clone());
                self.set_input_file(Some(path.clone()), kind, extensions, cx);
                cx.emit(MediaEvent::FileChosen(path));
            }
            Err(why) => cx.emit(MediaEvent::Error(why)),
        }
    }

    fn dropped(&mut self, paths: &[impl AsRef<Path>], cx: &mut Context<Self>) {
        if let Some(path) = paths.first() {
            self.choose(path.as_ref().to_path_buf(), cx);
        }
    }
}

impl Render for MediaHost {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let width = self.width();
        let mut root = div()
            .id("media-host")
            .flex_none()
            .w(theme::rem_of(width))
            .flex()
            .flex_col()
            .child(self.body_element(width, cx));
        if let Some(strip) = self.strip(cx) {
            root = root.child(strip);
        }
        if let Some(loader) = self.loader.as_ref() {
            let row = self.loader_row(loader, cx);
            root = root
                .child(row)
                .on_drop(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                    this.dropped(paths.paths(), cx);
                    cx.stop_propagation();
                }))
                .drag_over::<ExternalPaths>(|style, _, _, _| style.bg(theme::color(tk::ColorRole::Field)));
        }
        root
    }
}
