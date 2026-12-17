//! Preferences > Appearance: the interface scale and the high-contrast colours. Both apply at once
//! and are kept in `<data dir>/ui/appearance.json` (read at start-up, before the first window).

use gpui_kit::component::setting::SettingGroup;
use gpui_kit::*;
use graft_tokens as tk;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use super::PrefsWindow;
use super::rows::{choice, section};
use crate::theme;

/// The scales offered, as fractions of the design size.
pub const SCALES: [(f32, &str); 8] = [
    (0.75, "75%"),
    (0.9, "90%"),
    (1.0, "100%"),
    (1.1, "110%"),
    (1.25, "125%"),
    (1.5, "150%"),
    (1.75, "175%"),
    (2.0, "200%"),
];

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Appearance {
    pub scale: f32,
    pub high_contrast: bool,
}

impl Default for Appearance {
    fn default() -> Self {
        Self {
            scale: 1.0,
            high_contrast: false,
        }
    }
}

impl Appearance {
    fn sanitized(self) -> Self {
        let scale = if self.scale.is_finite() {
            self.scale.clamp(theme::SCALE_MIN, theme::SCALE_MAX)
        } else {
            1.0
        };
        Self { scale, ..self }
    }

    /// Make this the live setting (the next draw of every window uses it).
    fn set_live(self) {
        theme::set_ui_scale(self.scale);
        tk::set_high_contrast(self.high_contrast);
    }
}

/// `<data_dir>/ui/appearance.json`.
pub fn path_in(data_dir: &Path) -> PathBuf {
    data_dir.join("ui").join("appearance.json")
}

pub fn load(data_dir: &Path) -> Appearance {
    let Ok(text) = std::fs::read_to_string(path_in(data_dir)) else {
        return Appearance::default();
    };
    serde_json::from_str::<Appearance>(&text)
        .map(Appearance::sanitized)
        .unwrap_or_else(|e| {
            tracing::warn!("ignoring unreadable appearance settings: {e}");
            Appearance::default()
        })
}

fn save(data_dir: &Path, a: &Appearance) -> std::io::Result<()> {
    graft_types::fs_util::write_atomic(
        &path_in(data_dir),
        &serde_json::to_vec_pretty(a).map_err(std::io::Error::other)?,
    )
}

/// Read the saved settings and apply them (call once, before the first window).
pub fn init(data_dir: &Path, cx: &mut App) {
    load(data_dir).set_live();
    theme::apply(cx);
}

impl PrefsWindow {
    fn data_dir(&self, cx: &App) -> PathBuf {
        crate::layout_store::resolve_data_dir(
            self.engine(cx)
                .as_ref()
                .map(|e| e.config.data_dir.as_path()),
        )
    }

    fn change_appearance(
        &mut self,
        row: &'static str,
        cx: &mut Context<Self>,
        f: impl FnOnce(&mut Appearance),
    ) {
        let dir = self.data_dir(cx);
        let mut a = load(&dir);
        f(&mut a);
        let a = a.sanitized();
        a.set_live();
        theme::apply(cx);
        cx.refresh_windows();
        if let Err(e) = save(&dir, &a) {
            self.say(
                row,
                format!("Applied, but could not be saved: {e}"),
                tk::ColorRole::Warn,
                cx,
            );
        }
    }

    pub(super) fn appearance_page(&self, cx: &Context<Self>) -> Vec<SettingGroup> {
        let (scale, contrast) = (theme::ui_scale(), tk::high_contrast());
        let same = |s: f32| (scale - s).abs() < 0.005;
        let scales = SCALES.into_iter().map(|(s, name)| choice(name, same(s)));
        let size = self
            .row(
                "scale",
                "Interface size",
                "The size of text and controls. The node canvas keeps its own zoom.",
                cx,
            )
            .words("scale zoom font text bigger smaller dpi percent")
            .dropdown(scales.collect(), |this, i, cx| {
                this.change_appearance("scale", cx, |a| a.scale = SCALES[i].0)
            })
            .reset(!same(1.0), |this, cx| {
                this.change_appearance("scale", cx, |a| a.scale = 1.0)
            });
        let colours = self
            .row(
                "contrast",
                "High contrast",
                "Black surfaces, white text, brighter borders and accent.",
                cx,
            )
            .words("colour color theme dark accessibility")
            .switch(contrast, |this, on, cx| {
                this.change_appearance("contrast", cx, |a| a.high_contrast = on)
            })
            .reset(contrast, |this, cx| {
                this.change_appearance("contrast", cx, |a| a.high_contrast = false)
            });
        let readers = self
            .row(
                "screen-readers",
                "Screen readers",
                "Menus, dialogs, settings, sidebars and buttons are exposed to them (AT-SPI on Linux, UI Automation on Windows, VoiceOver on macOS). The node canvas is drawn, not described: use the keyboard to move between nodes.",
                cx,
            )
            .words("accessibility voiceover orca nvda narrator");
        vec![
            section("Interface", [size, colours]),
            section("Accessibility", [readers]),
        ]
    }
}
