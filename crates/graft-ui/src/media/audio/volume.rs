//! The listener's volume: one for every audio player of the app, until it closes. A speaker button mutes, and the bar beside
//! it sets the level by a click or a drag.

use gpui_kit::*;
use graft_tokens as tk;

use super::player::AudioPlayer;
use crate::icons::{Icon, icon_rem};
use crate::media::widgets::{ScrubBounds, button};
use crate::{popup, theme};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Volume {
    /// 0 to 1, as the bar shows it.
    pub level: f32,
    pub muted: bool,
}

impl Global for Volume {}

impl Default for Volume {
    fn default() -> Self {
        Self {
            level: 1.0,
            muted: false,
        }
    }
}

impl Volume {
    /// The factor for the samples. The bar's square: the ear hears that as even steps.
    pub fn linear(self) -> f32 {
        if self.muted {
            0.0
        } else {
            self.level * self.level
        }
    }

    /// As it is now. (`default_global` would tell every player of a change, and be asked again by the paint that follows.)
    pub fn now(cx: &App) -> Self {
        cx.try_global::<Self>().copied().unwrap_or_default()
    }

    fn shown(self) -> f32 {
        if self.muted { 0.0 } else { self.level }
    }
}

/// Mutes or unmutes; a volume of 0 comes back at full.
pub fn toggle_mute(cx: &mut App) {
    let v = cx.default_global::<Volume>();
    v.muted = v.shown() > 0.0;
    if v.level == 0.0 {
        v.level = 1.0;
    }
}

pub fn set_level(level: f32, cx: &mut App) {
    *cx.default_global::<Volume>() = Volume {
        level: level.clamp(0.0, 1.0),
        muted: false,
    };
}

impl AudioPlayer {
    /// The speaker button, and the bar where there is room for it.
    pub(super) fn volume_controls(&self, bar: bool, cx: &mut Context<Self>) -> Div {
        let volume = Volume::now(cx);
        let silent = volume.shown() == 0.0;
        let (icon, tip) = if silent {
            (Icon::Muted, "Unmute")
        } else {
            (Icon::Speaker, "Mute")
        };
        let mute = button("mute", false)
            .child(icon_rem(icon, tk::Size::IconSmall, tk::ColorRole::Muted))
            .tooltip(move |window, cx| popup::tooltip(tip, window, cx))
            .on_click(|_, _, cx| toggle_mute(cx));
        div()
            .flex_none()
            .flex()
            .items_center()
            .gap(theme::rem_space(tk::Space::Xxs))
            .child(mute)
            .children(bar.then(|| level_bar(volume.shown(), &self.volume_bounds)))
    }
}

fn level_bar(level: f32, bounds: &ScrubBounds) -> Stateful<Div> {
    let (seen, down, moved) = (bounds.clone(), bounds.clone(), bounds.clone());
    let line = theme::rem_space(tk::Space::Xxs);
    let track = |role| div().h(line).rounded(theme::rem_radius(tk::Radius::Small)).bg(theme::color(role));
    div()
        .id("volume")
        .relative()
        .w(theme::rem_of(tk::size(tk::Size::NodeControl) * 2.0))
        .h(theme::rem_size(tk::Size::NodeControl))
        .flex()
        .items_center()
        .cursor_pointer()
        .child(canvas(move |b, _, _| seen.set(b), |_, (), _, _| ()).absolute().size_full())
        .child(track(tk::ColorRole::Field).w_full().child(track(tk::ColorRole::Accent).w(relative(level))))
        .tooltip(|window, cx| popup::tooltip("Volume", window, cx))
        .on_mouse_down(MouseButton::Left, move |e, _, cx| {
            if let Some(f) = down.fraction(e.position.x) {
                set_level(f, cx);
            }
            cx.stop_propagation();
        })
        .on_mouse_move(move |e, _, cx| {
            if e.pressed_button == Some(MouseButton::Left)
                && let Some(f) = moved.fraction(e.position.x)
            {
                set_level(f, cx);
                cx.stop_propagation();
            }
        })
}
