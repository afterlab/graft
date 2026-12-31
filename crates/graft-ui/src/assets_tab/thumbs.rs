//! The small picture of a file of an asset: a picture, a waveform, the first lines of a text. The library makes them; here
//! they are asked for while drawing, a few at a time, the ones asked for last first, and kept. Every place that shows an
//! asset uses this: the cards, the page, the dialog, a list in a prompt or on a node.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::AssetsExt as _;
use graft_tokens as tk;
use graft_types::{AssetFile, AssetId, AssetThumb, FileKind, FileState, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::gallery::cover::{Peaks, fitted, paint_wave};
use crate::gallery::pictures;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};

/// Files asked for at once, and how many wait: what was scrolled past is asked for again when it is seen again.
const READERS: usize = 4;
const WAITING: usize = 64;

/// What a small place shows of a file.
#[derive(Clone, Debug, PartialEq)]
pub enum Small {
    Picture(Arc<Path>),
    Wave(Peaks),
    /// The first lines, and how many words there are in all.
    Text(SharedString, usize),
    /// There is no picture of it.
    None,
}

impl From<AssetThumb> for Small {
    fn from(t: AssetThumb) -> Self {
        match t {
            AssetThumb::Picture { path } => Self::Picture(path.into()),
            AssetThumb::Waveform { peaks } => {
                let peaks = peaks.iter().map(|p| f32::from(*p) / 255.0).collect();
                Self::Wave(Arc::new(peaks))
            }
            AssetThumb::Text { text } => {
                let words = text.split_whitespace().count();
                Self::Text(text.into(), words)
            }
            AssetThumb::None => Self::None,
        }
    }
}

/// A file as it is known here.
#[derive(Clone, Debug, PartialEq)]
pub struct Seen {
    pub small: Small,
    /// Where the file itself is; none when it is gone, or is no longer what it was.
    pub path: Option<PathBuf>,
}

type Key = (AssetId, Sha256);

#[derive(Default)]
struct Thumbs {
    known: HashMap<Key, Arc<Seen>>,
    waiting: Vec<(Key, FileKind)>,
    reading: HashSet<Key>,
    asked: HashSet<EntityId>,
}

impl Global for Thumbs {}

/// The small picture of a file of the asset `id`; none while it is on its way (the view that asked is drawn again then).
/// Called while drawing.
pub fn seen(id: &AssetId, file: &AssetFile, window: &Window, cx: &mut App) -> Option<Arc<Seen>> {
    seen_as(id, &file.sha256, file.kind, window, cx)
}

/// The same for a file of which only this is known.
pub fn seen_as(
    id: &AssetId,
    sha256: &Sha256,
    kind: FileKind,
    window: &Window,
    cx: &mut App,
) -> Option<Arc<Seen>> {
    let view = window.current_view();
    let key = (id.clone(), sha256.clone());
    let all = cx.default_global::<Thumbs>();
    if let Some(known) = all.known.get(&key) {
        return Some(known.clone());
    }
    all.asked.insert(view);
    if !all.reading.contains(&key) {
        all.waiting.retain(|(k, _)| *k != key);
        all.waiting.push((key, kind));
        let excess = all.waiting.len().saturating_sub(WAITING);
        all.waiting.drain(..excess);
    }
    read_on(cx);
    None
}

/// The small picture of a file that a workflow names: from the library, or from the copy the workflow brought.
pub fn of(
    id: &AssetId,
    face: &crate::canvas::names::Face,
    window: &Window,
    cx: &mut App,
) -> Option<Small> {
    if let (Some(path), FileKind::Picture) = (&face.path, face.kind) {
        return Some(Small::Picture(path.as_path().into()));
    }
    seen_as(id, &face.sha256, face.kind, window, cx).map(|s| s.small.clone())
}

fn read_on(cx: &mut App) {
    let Some(engine) = crate::models::downloads::engine(cx) else {
        return;
    };
    loop {
        let all = cx.default_global::<Thumbs>();
        if all.reading.len() >= READERS {
            return;
        }
        let Some((key, kind)) = all.waiting.pop() else {
            return;
        };
        all.reading.insert(key.clone());
        let engine = engine.clone();
        let (id, sha) = key.clone();
        let answer = crate::rt::spawn(async move {
            let assets = engine.assets();
            let thumb = assets.thumb(id.clone(), sha.clone()).await;
            // A film and a sound are played from their file; the words of a text are counted in it.
            let path = match kind {
                FileKind::Picture | FileKind::Other => None,
                _ => place_of(&engine, id, &sha).await,
            };
            let mut small = thumb.map_or(Small::None, Small::from);
            if let (Small::Text(_, words), Some(path)) = (&mut small, &path)
                && let Ok(text) = tokio::fs::read(path).await
            {
                *words = String::from_utf8_lossy(&text).split_whitespace().count();
            }
            Seen { small, path }
        });
        cx.spawn(async move |cx| {
            let seen = answer.recv().await.ok();
            cx.update(|cx| {
                let all = cx.default_global::<Thumbs>();
                all.reading.remove(&key);
                if let Some(seen) = seen {
                    all.known.insert(key, Arc::new(seen));
                }
                for view in std::mem::take(&mut all.asked) {
                    cx.notify(view);
                }
                read_on(cx);
            });
        })
        .detach();
    }
}

/// Where a file of any version is, when it is there and as it was.
async fn place_of(engine: &graft_core::LocalEngine, id: AssetId, sha: &Sha256) -> Option<PathBuf> {
    let asset = engine.assets().get(id.clone()).await.ok()??;
    let has = |v: &&graft_types::AssetVersion| v.files.iter().any(|f| f.sha256 == *sha);
    let n = asset.versions.iter().rev().find(has)?.n;
    let files = engine.assets().files(id, Some(n)).await.ok()?;
    files
        .into_iter()
        .find(|f| f.sha256 == *sha)
        .and_then(|f| match f.state {
            FileState::Ready { path } => Some(path),
            _ => None,
        })
}

/// The library changed: what had no picture, or no file, is looked at again.
pub fn look_again(ids: &[AssetId], cx: &mut App) {
    let all = cx.default_global::<Thumbs>();
    all.known.retain(|(id, _), seen| {
        !ids.contains(id) || (seen.small != Small::None && seen.path.is_some())
    });
}

/// The colour of a sound, as its sockets have it.
pub fn sound_ink() -> Hsla {
    theme::hsla(tk::socket(tk::SocketRole::Audio))
}

/// A quiet field behind a waveform.
pub fn sound_field() -> Hsla {
    let field = tk::color(tk::ColorRole::Surface);
    theme::hsla(field.mix(tk::socket(tk::SocketRole::Audio), tk::assets::WAVE_FIELD))
}

/// The waveform across its parent.
pub fn wave(peaks: Peaks, ink: Hsla) -> impl IntoElement {
    canvas(
        |_, _, _| {},
        move |bounds, (), window, _| {
            let bars = fitted(&peaks, bounds.size.width);
            paint_wave(bounds, &bars, 0.0..1.1, ink, window);
        },
    )
    .size_full()
}

/// What `seen` shows, filling `place`. `large`: with the lines of a text; a small place shows an icon for it.
pub fn face(
    small: Option<&Small>,
    kind: FileKind,
    place: Size<Pixels>,
    corners: Corners<Pixels>,
    large: bool,
    window: &Window,
    cx: &mut App,
) -> Div {
    let rounded = |mut d: Div| {
        let radii = &mut d.style().corner_radii;
        radii.top_left = Some(corners.top_left.into());
        radii.top_right = Some(corners.top_right.into());
        radii.bottom_left = Some(corners.bottom_left.into());
        radii.bottom_right = Some(corners.bottom_right.into());
        d
    };
    let field = rounded(
        div()
            .flex_none()
            .w(place.width)
            .h(place.height)
            .overflow_hidden(),
    );
    let plain = |glyph: Icon| {
        let size = if large {
            tk::Size::IconLarge
        } else {
            tk::Size::Icon
        };
        rounded(div().size_full())
            .bg(theme::color(tk::ColorRole::Field))
            .flex()
            .items_center()
            .justify_center()
            .child(icon(glyph, size, tk::ColorRole::Muted))
    };
    let glyph = match kind {
        FileKind::Picture => Icon::Gallery,
        FileKind::Video => Icon::Play,
        FileKind::Sound => Icon::Waveform,
        FileKind::Text => Icon::TextAa,
        FileKind::Other => Icon::File,
    };
    match small {
        // On its way: an empty field, no icon that jumps away.
        None => field.bg(theme::color(tk::ColorRole::Field)),
        Some(Small::Picture(path)) => {
            let shown = pictures::part_of(path, pictures::Part::Upper, place, window, cx);
            field
                .bg(theme::color(tk::ColorRole::Field))
                .children(shown.map(|p| {
                    let mut img = img(p).size_full().object_fit(ObjectFit::Cover);
                    let radii = &mut img.style().corner_radii;
                    radii.top_left = Some(corners.top_left.into());
                    radii.top_right = Some(corners.top_right.into());
                    radii.bottom_left = Some(corners.bottom_left.into());
                    radii.bottom_right = Some(corners.bottom_right.into());
                    img
                }))
        }
        Some(Small::Wave(peaks)) => {
            let inset = theme::px_space(if large { tk::Space::M } else { tk::Space::Xs });
            let high = if large { tk::Space::S } else { tk::Space::Xs };
            field
                .bg(sound_field())
                .px(inset)
                .py(theme::px_space(high))
                .child(wave(peaks.clone(), sound_ink()))
        }
        Some(Small::Text(text, _)) if large => field
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .p(theme::px_space(tk::Space::M))
            .type_role(tk::TypeRole::Value)
            .text_color(theme::color(tk::ColorRole::Foreground).opacity(tk::assets::TEXT_INK))
            .when(text.is_empty(), |d| d.child("An empty text"))
            .child(
                div()
                    .debug_selector(|| "asset-words".into())
                    .child(text.clone()),
            ),
        Some(Small::Text(..) | Small::None) => field.child(plain(glyph)),
    }
}

#[cfg(test)]
mod tests {
    use super::Small;
    use crate::gallery::cover::fitted as bars;
    use gpui_kit::px;
    use graft_types::AssetThumb;

    #[test]
    fn a_waveform_has_as_many_bars_as_fit() {
        let peaks: Vec<f32> = (0..200).map(|i| if i == 150 { 0.5 } else { 0.1 }).collect();
        let all = bars(&peaks, px(100.0));
        assert!(all.len() > 10 && all.len() < 40, "{}", all.len());
        assert_eq!(
            all.iter().filter(|p| **p == 1.0).count(),
            1,
            "the loudest fills the height"
        );
        assert_eq!(bars(&[], px(20.0)).iter().sum::<f32>(), 0.0);
        assert!(
            bars(&[1.0, 1.0], px(100.0)).iter().all(|p| *p == 1.0),
            "few peaks, many bars"
        );
    }

    #[test]
    fn a_text_counts_its_words() {
        let small = Small::from(AssetThumb::Text {
            text: "Put the kettle\non".into(),
        });
        assert_eq!(small, Small::Text("Put the kettle\non".into(), 4));
    }
}
