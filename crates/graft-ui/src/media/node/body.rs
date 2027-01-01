//! What the host holds: one entity per media family, and how a list of sources picks it.

use std::path::PathBuf;

use gpui_kit::*;

use super::{HostSize, MediaHost};
use crate::media::{
    CompareView, MediaKind, MediaSource, StillViewer,
    audio::AudioPlayer,
    material::MaterialViewer,
    mesh::MeshViewer,
    svg::SvgViewer,
    splat::SplatViewer,
    video::{VideoPlayer, VideoSource},
};
use graft_tokens as tk;

pub(super) enum Body {
    Empty,
    Still(Entity<StillViewer>),
    Video(Entity<VideoPlayer>),
    Audio(Entity<AudioPlayer>),
    Compare(Entity<CompareView>),
    Mesh(Entity<MeshViewer>),
    Svg(Entity<SvgViewer>),
    Material(Entity<MaterialViewer>),
    Splat(Entity<SplatViewer>),
    /// What the node streams while it runs.
    Live(super::live::Live),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Family {
    Still,
    Video,
    Audio,
    Mesh,
    Svg,
    Material,
    Splat,
}

fn family(kind: MediaKind) -> Family {
    match kind {
        MediaKind::Video => Family::Video,
        MediaKind::Audio => Family::Audio,
        MediaKind::Mesh => Family::Mesh,
        MediaKind::Svg => Family::Svg,
        MediaKind::Material => Family::Material,
        MediaKind::Splat => Family::Splat,
        _ => Family::Still,
    }
}

/// Keep the files of the first file's family (an output node has one kind of file).
pub(super) fn same_family(sources: Vec<MediaSource>) -> Vec<MediaSource> {
    let Some(first) = sources.first().map(|s| family(s.kind())) else {
        return sources;
    };
    sources.into_iter().filter(|s| family(s.kind()) == first).collect()
}

/// A clip to play: its path and the poster the producer wrote (`meta.poster`).
pub(super) fn video_source(source: Option<&MediaSource>) -> Option<VideoSource> {
    let source = source?;
    Some(VideoSource {
        path: source.path.clone(),
        poster: source.meta.get("poster").and_then(|p| p.as_str()).map(PathBuf::from),
    })
}

/// The compare view of the body, created when the body is something else.
pub(super) fn compare_view(
    body: &mut Body,
    size: HostSize,
    cx: &mut Context<MediaHost>,
) -> Entity<CompareView> {
    if let Body::Compare(view) = body {
        return view.clone();
    }
    let view = cx.new(|cx| {
        let mut view = CompareView::new(size.player(), cx);
        // A node's mode input picks the mode, and the Outputs panel has its own switcher over the view.
        view.set_mode_bar(false, cx);
        view
    });
    *body = Body::Compare(view.clone());
    view
}

/// Build (or update) the body for the host's sources.
pub(super) fn rebuild(host: &mut MediaHost, cx: &mut Context<MediaHost>) {
    let Some(current) = host.sources.get(host.selected).or(host.sources.first()).cloned() else {
        host.body = Body::Empty;
        return;
    };
    let size = host.size;
    match family(current.kind()) {
        Family::Still => {
            let viewer = match &host.body {
                Body::Still(v) => v.clone(),
                _ => cx.new(|cx| StillViewer::new(size.still(), cx)),
            };
            let (sources, at) = (host.sources.clone(), host.selected);
            viewer.update(cx, |v, cx| {
                v.set_sources(sources, cx);
                v.select(at, cx);
            });
            host.body = Body::Still(viewer);
        }
        Family::Video => {
            let player = match &host.body {
                Body::Video(p) => p.clone(),
                _ => cx.new(|cx| VideoPlayer::new(size.player(), cx)),
            };
            if let Some(source) = video_source(Some(&current)) {
                player.update(cx, |p, cx| p.set_source(source, cx));
            }
            let (overlay, extra) = (host.video_overlay.clone(), host.row_extra.clone());
            player.update(cx, |p, cx| {
                p.set_overlay(overlay, cx);
                p.set_row_extra(extra, cx);
            });
            host.body = Body::Video(player);
        }
        Family::Audio => {
            let player = match &host.body {
                Body::Audio(p) => p.clone(),
                _ => cx.new(|cx| AudioPlayer::new(size.audio(), cx)),
            };
            let extra = host.row_extra.clone();
            player.update(cx, |p, cx| {
                p.set_source(&current.path, cx);
                p.set_row_extra(extra, cx);
            });
            host.body = Body::Audio(player);
        }
        Family::Mesh => {
            let viewer = match &host.body {
                Body::Mesh(v) => v.clone(),
                _ => cx.new(|cx| MeshViewer::new(size.mesh(), cx)),
            };
            let extra = host.row_extra.clone();
            viewer.update(cx, |v, cx| {
                v.set_source(Some(current), cx);
                v.set_row_extra(extra, cx);
            });
            host.body = Body::Mesh(viewer);
        }
        Family::Svg => {
            let viewer = match &host.body {
                Body::Svg(v) => v.clone(),
                _ => cx.new(|cx| SvgViewer::new(size.svg(), cx)),
            };
            let extra = host.row_extra.clone();
            viewer.update(cx, |v, cx| {
                v.set_source(Some(current), cx);
                v.set_row_extra(extra, cx);
            });
            host.body = Body::Svg(viewer);
        }
        Family::Material => {
            let viewer = match &host.body {
                Body::Material(v) => v.clone(),
                _ => cx.new(|cx| MaterialViewer::new(size.material(), cx)),
            };
            let extra = host.row_extra.clone();
            viewer.update(cx, |v, cx| {
                v.set_source(Some(current), cx);
                v.set_row_extra(extra, cx);
            });
            host.body = Body::Material(viewer);
        }
        Family::Splat => {
            let viewer = match &host.body {
                Body::Splat(v) => v.clone(),
                _ => cx.new(|cx| SplatViewer::new(size.mesh(), cx)),
            };
            let extra = host.row_extra.clone();
            viewer.update(cx, |v, cx| {
                v.set_source(Some(current), cx);
                v.set_row_extra(extra, cx);
            });
            host.body = Body::Splat(viewer);
        }
    }
}

impl MediaHost {
    /// The body's height at `width` (design px).
    pub(super) fn body_height(&self, width: f32, cx: &App) -> f32 {
        match &self.body {
            Body::Still(v) => v.read(cx).preferred_height(width),
            Body::Video(p) => p.read(cx).preferred_height(width),
            Body::Audio(p) => p.read(cx).preferred_height(),
            Body::Compare(v) => v.read(cx).preferred_height(width),
            Body::Mesh(v) => v.read(cx).preferred_height(width),
            Body::Svg(v) => v.read(cx).preferred_height(width),
            Body::Material(v) => v.read(cx).preferred_height(width),
            Body::Splat(v) => v.read(cx).preferred_height(width),
            Body::Live(l) => l.height(self.size, width, cx),
            Body::Empty => match self.body_fill() {
                Some(fill) => fill.max(tk::size(tk::Size::NodeControl)),
                None if self.loader.is_some() => tk::size(tk::Size::MediaSlotLoaderEmpty),
                None => tk::size(tk::Size::MediaSlotEmpty),
            },
        }
    }

    /// The row of numbers under a list of clips or sounds.
    pub(super) fn strip_height(&self) -> f32 {
        match (&self.body, self.sources.len()) {
            (Body::Video(_) | Body::Audio(_) | Body::Mesh(_) | Body::Svg(_) | Body::Material(_) | Body::Splat(_), n) if n > 1 => {
                tk::size(tk::Size::NodeControl) + tk::space(tk::Space::Xs) * 2.0
            }
            _ => 0.0,
        }
    }
}
