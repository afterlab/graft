//! Embedded assets: the vendored fonts and one icon set. The controls of gpui-kit draw icons by the paths of its
//! own Lucide bundle; each of those paths is served here with the Phosphor icon that means the same, so every icon
//! in the window has one drawing style.

use anyhow::Result;
use gpui_kit::{App, AssetSource, SharedString};
use std::borrow::Cow;

use crate::icons::Icon;

/// Inter (three static faces, and the italic of preview tabs) and Geist Mono. The platform fonts never reach the
/// UI.
const FONTS: [&[u8]; 5] = [
    include_bytes!("../../../assets/fonts/Inter-Regular.ttf"),
    include_bytes!("../../../assets/fonts/Inter-Medium.ttf"),
    include_bytes!("../../../assets/fonts/Inter-MediumItalic.ttf"),
    include_bytes!("../../../assets/fonts/Inter-SemiBold.ttf"),
    include_bytes!("../../../assets/fonts/GeistMono-Variable.ttf"),
];

/// Register the vendored fonts with the text system. Call before the first window opens.
pub fn register_fonts(cx: &App) -> Result<()> {
    cx.text_system()
        .add_fonts(FONTS.iter().map(|f| Cow::Borrowed(*f)).collect())?;
    Ok(())
}

macro_rules! kit_icons {
    ($($kit:literal => $file:literal),* $(,)?) => {
        /// The kit's icon paths and the Phosphor icon each one is drawn with: every icon a component of the kit
        /// puts on screen by itself (the arrow of a select and its empty list, the x and the eye of a field, the
        /// search bar and the menu of a text field, spinners, dialogs, tables). To add one, copy the SVG into
        /// `assets/icons` and add a line.
        const KIT_ICONS: &[(&str, &[u8])] = &[$((
            concat!("icons/", $kit, ".svg"),
            include_bytes!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/icons/", $file, ".svg")),
        )),*];
    };
}

kit_icons! {
    "arrow-down" => "arrow-down",
    "arrow-up" => "arrow-up",
    "arrow-left" => "arrow-left",
    "arrow-right" => "arrow-right",
    "asterisk" => "asterisk",
    "ban" => "prohibit",
    "book-open" => "book-open",
    "calendar" => "calendar-blank",
    "case-sensitive" => "text-aa",
    "check" => "check",
    "chevron-down" => "caret-down",
    "chevron-left" => "caret-left",
    "chevron-right" => "caret-right",
    "chevron-up" => "caret-up",
    "chevrons-up-down" => "caret-up-down",
    "circle-alert" => "warning-circle",
    "circle-check" => "check-circle",
    "circle-x" => "x-circle",
    "close" => "x",
    "copy" => "copy",
    "dash" => "minus",
    "delete" => "backspace",
    "ellipsis" => "dots-three",
    "external-link" => "arrow-square-out",
    "eye" => "eye",
    "eye-off" => "eye-slash",
    "file" => "file",
    "inbox" => "tray",
    "info" => "info",
    "loader" => "spinner",
    "loader-circle" => "circle-notch",
    "maximize" => "corners-out",
    "minimize" => "corners-in",
    "minus" => "minus",
    "plus" => "plus",
    "refresh-cw" => "arrow-clockwise",
    "replace" => "swap",
    "search" => "magnifying-glass",
    "sort-ascending" => "sort-ascending",
    "sort-descending" => "sort-descending",
    "star" => "star",
    "triangle-alert" => "warning",
    "undo-2" => "arrow-u-up-left",
    "user" => "user",
    "window-close" => "x",
    "window-maximize" => "square",
    "window-minimize" => "minus",
    "window-restore" => "copy-simple",
}

/// The application's asset source: Graft's icons, the kit's icons in Graft's style, then the rest of the kit's
/// bundle (icons no part of the window draws).
pub struct AppAssets;

impl AssetSource for AppAssets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        if let Some(icon) = Icon::from_path(path) {
            return Ok(Some(Cow::Borrowed(icon.svg_bytes())));
        }
        match KIT_ICONS.iter().find(|(kit, _)| *kit == path) {
            Some((_, svg)) => Ok(Some(Cow::Borrowed(svg))),
            None => gpui_kit::assets::Assets.load(path),
        }
    }

    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        let mut out: Vec<SharedString> = Icon::ALL
            .iter()
            .map(|i| SharedString::from(i.path()))
            .filter(|p| p.starts_with(path))
            .collect();
        out.extend(gpui_kit::assets::Assets.list(path)?);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::{AppAssets, KIT_ICONS};
    use crate::icons::Icon;
    use gpui_kit::AssetSource as _;

    /// Icons of the kit's bundle that nothing in Graft's window draws: no component of the kit uses them, or only
    /// one Graft does not have (the dock's own toggle buttons, which `frame` replaces; ratings; speech input; the
    /// element inspector). An icon the kit starts to use goes to [`KIT_ICONS`] instead.
    const NOT_DRAWN: &[&str] = &[
        "a-large-small",
        "battery-charging",
        "battery-full",
        "battery-low",
        "battery-medium",
        "battery-warning",
        "battery",
        "bell",
        "bot",
        "building-2",
        "chart-pie",
        "circle-user",
        "cpu",
        "ellipsis-vertical",
        "file-text",
        "folder-closed",
        "folder-open",
        "folder",
        "frame",
        "gallery-vertical-end",
        "github",
        "globe",
        "hard-drive",
        "heart-off",
        "heart",
        "inspector",
        "layout-dashboard",
        "map",
        "memory-stick",
        "menu",
        "mic",
        "moon",
        "network",
        "palette",
        "panel-bottom-open",
        "panel-bottom",
        "panel-left-close",
        "panel-left-open",
        "panel-left",
        "panel-right-close",
        "panel-right-open",
        "panel-right",
        "pause",
        "play",
        "redo-2",
        "redo",
        "resize-corner",
        "rotate-cw",
        "settings-2",
        "settings",
        "square-terminal",
        "square",
        "star-fill",
        "star-off",
        "sun",
        "thumbs-down",
        "thumbs-up",
        "undo",
    ];

    /// Phosphor draws in a 256 box filled with the text colour; Lucide strokes in a 24 box.
    fn is_phosphor(svg: &[u8]) -> bool {
        let text = String::from_utf8_lossy(svg);
        text.contains("viewBox=\"0 0 256 256\"") && text.contains("fill=\"currentColor\"")
    }

    #[test]
    fn every_kit_icon_the_window_can_show_is_drawn_in_graft_s_style() {
        let bundle = gpui_kit::assets::Assets
            .list("icons/")
            .expect("the kit's icons");
        assert!(!bundle.is_empty());
        for path in &bundle {
            let name = path.trim_start_matches("icons/").trim_end_matches(".svg");
            let served = KIT_ICONS.iter().any(|(kit, _)| *kit == path.as_ref());
            assert!(
                served != NOT_DRAWN.contains(&name),
                "{name}: give the kit's icon its Phosphor file in KIT_ICONS, or list it in NOT_DRAWN"
            );
        }
        for (path, _) in KIT_ICONS {
            assert!(
                bundle.iter().any(|p| p.as_ref() == *path),
                "{path} is no icon of the kit"
            );
            let svg = AppAssets.load(path).expect("an asset").expect("an icon");
            assert!(is_phosphor(&svg), "{path}");
        }
    }

    #[test]
    fn graft_s_own_icons_are_one_set() {
        for icon in Icon::ALL.iter().filter(|i| **i != Icon::Brand) {
            assert!(is_phosphor(icon.svg_bytes()), "{icon:?}");
        }
    }
}
