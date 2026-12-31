//! The picture of a card: a file, a plain field with an icon where there is none, a quiet mark in its corner, and for a
//! sound the play button with the real waveform over the picture.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::{collections::HashMap, ops::Range, path::Path, path::PathBuf, sync::Arc};

use super::{pictures, stage::Places};
use crate::icons::{Icon, icon};
use crate::media::audio;
use crate::theme::{self, StyledExt};

/// Bars of a waveform.
const BARS: usize = 72;

/// The height of each bar of a sound, 0 to 1.
pub type Peaks = Arc<Vec<f32>>;

#[derive(Default)]
struct Sounds {
    /// None while it is read, and for a file that cannot be.
    read: HashMap<PathBuf, Option<Peaks>>,
    asked: Vec<EntityId>,
}

impl Global for Sounds {}

/// The waveform of a sound file; none until it was read once in the background.
pub fn peaks(path: &Path, window: &Window, cx: &mut App) -> Option<Peaks> {
    let view = window.current_view();
    let all = cx.default_global::<Sounds>();
    if let Some(found) = all.read.get(path) {
        if found.is_none() && !all.asked.contains(&view) {
            all.asked.push(view);
        }
        return found.clone();
    }
    all.read.insert(path.to_path_buf(), None);
    all.asked.push(view);
    let path = path.to_path_buf();
    let file = path.clone();
    let read = cx.background_executor().spawn(async move {
        audio::outline(&file, BARS)
            .inspect_err(|e| tracing::warn!("no waveform of {}: {e}", file.display()))
            .ok()
    });
    cx.spawn(async move |cx| {
        let Some(found) = read.await else { return };
        cx.update(|cx| {
            let all = cx.default_global::<Sounds>();
            all.read.insert(path, Some(Arc::new(found)));
            for view in std::mem::take(&mut all.asked) {
                cx.notify(view);
            }
        });
    })
    .detach();
    None
}

/// The place of the waveform of the card `id`, beside that of its picture.
pub fn wave_id(id: &str) -> SharedString {
    format!("{id}#wave").into()
}

/// Paints the bars between two parts of the sound, 0 to 1.
pub fn paint_wave(
    bounds: Bounds<Pixels>,
    peaks: &[f32],
    part: Range<f32>,
    ink: Hsla,
    window: &mut Window,
) {
    let count = peaks.len().max(1) as f32;
    let step = bounds.size.width / count;
    let wide = step * tk::library::WAVE_FILL;
    let middle = bounds.center().y;
    for (ix, peak) in peaks.iter().enumerate() {
        let at = (ix as f32 + 0.5) / count;
        if !part.contains(&at) {
            continue;
        }
        let high = (bounds.size.height * *peak).max(wide);
        let left = bounds.origin.x + step * ix as f32 + (step - wide) / 2.0;
        let bar = Bounds::new(point(left, middle - high / 2.0), size(wide, high));
        window.paint_quad(fill(bar, ink).corner_radii(wide / 2.0));
    }
}

/// Bars of one width across `width`, from peaks of any number; the loudest fills the height.
pub fn fitted(peaks: &[f32], width: Pixels) -> Vec<f32> {
    let step = f32::from(theme::scaled(tk::assets::WAVE_STEP));
    let count = (f32::from(width) / step).floor().max(1.0) as usize;
    let loudest = peaks.iter().copied().fold(f32::EPSILON, f32::max);
    (0..count)
        .map(|ix| {
            let from = ix * peaks.len() / count;
            let to = ((ix + 1) * peaks.len() / count).max(from + 1);
            let part = &peaks[from.min(peaks.len())..to.min(peaks.len())];
            part.iter().copied().fold(0.0, f32::max) / loudest
        })
        .collect()
}

/// A sound over the picture: whether it plays, and what a press does.
pub struct Sound<'a> {
    pub path: &'a Path,
    pub plays: bool,
    /// "Play Kokoro 82M", as a screen reader says it.
    pub name: SharedString,
    /// Tab stops at the button.
    pub tab: bool,
    pub press: Box<dyn Fn(&mut Window, &mut App)>,
}

pub struct Cover<'a> {
    /// The card's, for the stage.
    pub id: SharedString,
    pub path: Option<&'a Path>,
    pub alt: SharedString,
    /// Drawn where there is no picture.
    pub icon: Icon,
    /// A quiet word in the corner.
    pub mark: Option<&'static str>,
    pub size: Size<Pixels>,
    pub corners: Corners<Pixels>,
    pub sound: Option<Sound<'a>>,
}

/// A dark field under words and buttons on a picture.
fn shade() -> Hsla {
    theme::color(tk::ColorRole::CanvasBlack).opacity(tk::library::SHADE)
}

/// The quiet word on a picture.
pub fn mark(text: &'static str) -> Div {
    div()
        .px(theme::px_space(tk::Space::Xs))
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(shade())
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::CanvasWhite).opacity(tk::library::MARK_INK))
        .child(text)
}

/// The play button and the waveform of a sound, as they lie on its picture.
pub fn player(
    id: &SharedString,
    sound: Sound,
    places: &Places,
    window: &Window,
    cx: &mut App,
) -> Div {
    let waves = peaks(sound.path, window, cx);
    let ink = theme::color(tk::ColorRole::CanvasWhite);
    let glyph = match sound.plays {
        true => Icon::PauseFilled,
        false => Icon::PlayFilled,
    };
    let verb = if sound.plays { "Pause" } else { "Play" };
    let press = sound.press;
    let button_id = SharedString::from(format!("{id}#play"));
    let selector = button_id.clone();
    let button = div()
        .id(button_id)
        .debug_selector(move || selector.to_string())
        .role(Role::Button)
        .aria_label(SharedString::from(format!("{verb} {}", sound.name)))
        .size(theme::scaled(tk::library::PLAY))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::px_radius(tk::Radius::Full))
        .border_1()
        .border_color(transparent_black())
        .bg(theme::color(tk::ColorRole::Accent))
        .when(sound.tab, |b| b.tab_index(0))
        .cursor_pointer()
        .hover(|s| s.bg(theme::color(tk::ColorRole::AccentHover)))
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Foreground)))
        .child(icon(glyph, tk::Size::Icon, tk::ColorRole::OnAccent))
        .on_click(move |_, window, cx| {
            cx.stop_propagation();
            press(window, cx)
        });
    let wave = canvas(
        |_, _, _| {},
        move |bounds, (), window, _| {
            if let Some(waves) = &waves {
                paint_wave(bounds, waves, 0.0..1.1, ink, window);
            }
        },
    )
    .absolute()
    .inset_0();
    div()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .p(theme::px_space(tk::Space::Xs))
        .pr(theme::px_space(tk::Space::M))
        .rounded(theme::px_radius(tk::Radius::Full))
        .bg(shade())
        .child(button)
        .child(
            div()
                .relative()
                .flex_1()
                .min_w_0()
                .h(theme::scaled(tk::library::WAVE))
                .child(wave)
                .child(places.mark(wave_id(id), Corners::default())),
        )
}

/// A picture as every page shows it: cut to its place, with its quiet word in the corner; the icon where there is none.
pub struct Picture<'a> {
    pub path: Option<&'a Path>,
    pub alt: SharedString,
    /// Drawn where there is no picture.
    pub icon: Icon,
    /// A quiet word in the corner.
    pub mark: Option<&'static str>,
    pub size: Size<Pixels>,
    pub corners: Corners<Pixels>,
}

pub fn still(p: Picture, window: &Window, cx: &mut App) -> Div {
    let picture = p
        .path
        .and_then(|path| pictures::picture(path, p.size, window, cx));
    let has = p.path.is_some();
    let inset = theme::px_space(tk::Space::S);
    let round = |mut img: Img| {
        let radii = &mut img.style().corner_radii;
        radii.top_left = Some(p.corners.top_left.into());
        radii.top_right = Some(p.corners.top_right.into());
        radii.bottom_left = Some(p.corners.bottom_left.into());
        radii.bottom_right = Some(p.corners.bottom_right.into());
        img
    };
    div()
        .relative()
        .flex_none()
        .w(p.size.width)
        .h(p.size.height)
        .flex()
        .items_center()
        .justify_center()
        .children(picture.map(|image| round(img(image).size_full().object_fit(ObjectFit::Cover))))
        .when(!has, |d| {
            d.child(icon(p.icon, tk::Size::IconLarge, tk::ColorRole::Muted))
        })
        .when(has, |d| {
            // For whoever hears the card: what the picture shows.
            d.child(
                div()
                    .id("picture")
                    .role(Role::Image)
                    .aria_label(p.alt)
                    .absolute()
                    .inset_0(),
            )
        })
        .children(
            p.mark
                .map(|text| div().absolute().top(inset).right(inset).child(mark(text))),
        )
}

pub fn cover(c: Cover, places: &Places, window: &Window, cx: &mut App) -> Div {
    let inset = theme::px_space(tk::Space::S);
    let sound = c
        .sound
        .map(|sound| player(&c.id, sound, places, window, cx));
    let picture = Picture {
        path: c.path,
        alt: c.alt,
        icon: c.icon,
        mark: c.mark,
        size: c.size,
        corners: c.corners,
    };
    still(picture, window, cx)
        .child(places.mark(c.id, c.corners))
        .children(sound.map(|s| {
            div()
                .absolute()
                .left(inset)
                .right(inset)
                .bottom(inset)
                .child(s)
        }))
}
