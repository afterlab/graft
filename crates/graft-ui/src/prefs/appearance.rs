//! Preferences > Appearance: the interface scale and the high-contrast colours. Both apply at once
//! and are kept in `<data dir>/ui/appearance.json` (read at start-up, before the first window).

use gpui_kit::*;
use graft_tokens as tk;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use super::PrefsWindow;
use super::ui::{group, heading, note, row, segment, switch, text_button};
use crate::theme;

/// The scales offered, as fractions of the design size.
pub const SCALES: [(f32, &'static str); 8] = [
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

    fn change_appearance(&mut self, cx: &mut Context<Self>, f: impl FnOnce(&mut Appearance)) {
        let dir = self.data_dir(cx);
        let mut a = load(&dir);
        f(&mut a);
        let a = a.sanitized();
        a.set_live();
        theme::apply(cx);
        cx.refresh_windows();
        match save(&dir, &a) {
            Ok(()) => self.say("Saved.", tk::ColorRole::Ok, cx),
            Err(e) => self.say(
                format!("Applied, but could not be saved: {e}"),
                tk::ColorRole::Warn,
                cx,
            ),
        }
    }

    pub(super) fn appearance_page(&mut self, cx: &mut Context<Self>) -> Div {
        let now = Appearance {
            scale: theme::ui_scale(),
            high_contrast: tk::high_contrast(),
        };
        let mut sizes = div()
            .flex()
            .flex_wrap()
            .gap(theme::px_space(tk::Space::Xxs));
        for (i, (s, name)) in SCALES.into_iter().enumerate() {
            let active = (now.scale - s).abs() < 0.005;
            sizes = sizes.child(segment(("prefs-scale", i), name, active).on_click(
                cx.listener(move |this, _, _, cx| this.change_appearance(cx, |a| a.scale = s)),
            ));
        }
        let contrast = switch("prefs-contrast", now.high_contrast, "High contrast colours")
            .on_click(cx.listener(|this, _, _, cx| {
                this.change_appearance(cx, |a| a.high_contrast = !a.high_contrast)
            }));
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(heading("Appearance", "Size and colour of the interface. The node canvas keeps its own zoom."))
            .child(group("Interface size").child(row("Scale", sizes)))
            .child(group("Colour").child(contrast).child(note("Black surfaces, white text, brighter borders and accent.", tk::ColorRole::Faint)))
            .child(
                group("Screen readers").child(note(
                    "Menus, dialogs, settings, sidebars and buttons are exposed to screen readers (AT-SPI on Linux, UI Automation on Windows, VoiceOver on macOS). The node canvas is drawn, not described: use the keyboard to move between nodes.",
                    tk::ColorRole::Muted,
                )),
            )
            .child(div().flex().child(text_button("prefs-appearance-reset", "Reset to Defaults", false, now != Appearance::default()).on_click(cx.listener(|this, _, _, cx| this.change_appearance(cx, |a| *a = Appearance::default())))))
    }
}
