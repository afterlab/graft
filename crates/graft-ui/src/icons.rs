//! The typed icon set: a vendored subset of an MIT icon library (`assets/icons/`, regular weight).
//! The UI names icons only through [`Icon`]; add one by copying the SVG and adding a line below.

use gpui_kit::*;
use graft_tokens as tk;

use crate::theme;

macro_rules! icons {
    ($($variant:ident => $file:literal),* $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Icon { $($variant),* }

        impl Icon {
            pub const ALL: &'static [Icon] = &[$(Icon::$variant),*];

            /// The asset path the SVG is served under.
            pub fn path(self) -> &'static str {
                match self { $(Icon::$variant => concat!("graft/icons/", $file, ".svg")),* }
            }

            pub fn svg_bytes(self) -> &'static [u8] {
                match self {
                    $(Icon::$variant => include_bytes!(concat!(
                        env!("CARGO_MANIFEST_DIR"), "/../../assets/icons/", $file, ".svg"
                    ))),*
                }
            }
        }
    };
}

icons! {
    Back => "arrow-left",
    Forward => "arrow-right",
    Pin => "push-pin",
    Undo => "arrow-counter-clockwise",
    OpenExternal => "arrow-square-out",
    CaretDown => "caret-down",
    CaretLeft => "caret-left",
    CaretRight => "caret-right",
    CaretUp => "caret-up",
    Check => "check",
    Clock => "clock",
    Eye => "eye",
    FolderOpen => "folder-open",
    Filter => "funnel-simple",
    Settings => "gear",
    Image => "image",
    Gallery => "images",
    Info => "info",
    Bolt => "lightning",
    List => "list",
    Search => "magnifying-glass",
    Minus => "minus",
    More => "dots-three",
    MoreVertical => "dots-three-vertical",
    Copy => "copy",
    // What the app is about, one icon per meaning (the tests below hold it).
    Assets => "cube",
    Models => "robot",
    Workflow => "tree-structure",
    Mesh => "cube-focus",
    Object => "package",
    Pause => "pause",
    Play => "play",
    PlayFilled => "play-filled",
    PauseFilled => "pause-filled",
    Stop => "stop",
    StopFilled => "stop-filled",
    Plus => "plus",
    Sliders => "sliders-horizontal",
    Stack => "stack",
    Terminal => "terminal-window",
    Trash => "trash-simple",
    Warning => "warning",
    ErrorCircle => "warning-circle",
    Close => "x",
    Edit => "pencil-simple",
    Plug => "plugs-connected",
    Lock => "lock-simple",
    Brand => "graft-icon",
    Repeat => "repeat",
    StepBack => "skip-back",
    StepForward => "skip-forward",
    Shuffle => "shuffle",
    SortUp => "sort-ascending",
    Fit => "corners-out",
    Shrink => "corners-in",
    Redo => "arrow-clockwise",
    Erase => "backspace",
    Swap => "swap",
    Grid => "dots-nine",
    Magnet => "magnet-straight",
    Minimap => "minimap",
    Star => "star",
    TextAa => "text-aa",
    Frame => "browser",
    Shield => "shield",
    Waveform => "waveform",
    Chat => "chat-circle",
    Send => "arrow-up",
    ToNewest => "arrow-down",
    Download => "download-simple",
    Globe => "globe",
    Keyboard => "keyboard",
    Person => "user",
    File => "file",
    Asterisk => "asterisk",
}

impl Icon {
    pub fn from_path(path: &str) -> Option<Icon> {
        Icon::ALL.iter().copied().find(|i| i.path() == path)
    }
}

/// An icon's name as a screen reader says it ("CaretDown" is "Caret Down"): the label of an icon-only button.
pub fn spoken(icon: Icon) -> String {
    let name = format!("{icon:?}");
    let mut out = String::with_capacity(name.len() + 2);
    for (i, c) in name.chars().enumerate() {
        if i > 0 && c.is_uppercase() {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

/// An icon sized in rems (scales with the canvas zoom inside node cards).
pub fn icon_rem(icon: Icon, size: tk::Size, color: tk::ColorRole) -> Svg {
    svg()
        .path(icon.path())
        .size(theme::rem_size(size))
        .flex_none()
        .text_color(theme::color(color))
}

/// An icon at a token size in a token colour.
pub fn icon(icon: Icon, size: tk::Size, color: tk::ColorRole) -> Svg {
    let side = theme::px_size(size);
    svg()
        .path(icon.path())
        .size(side)
        .flex_none()
        .text_color(theme::color(color))
}

#[cfg(test)]
mod tests {
    use super::Icon;
    use crate::assets_tab::words;
    use crate::pages::PageKind;
    use crate::panels::PanelKind;
    use graft_types::AssetKind;

    #[test]
    fn one_icon_for_each_meaning() {
        for (i, a) in Icon::ALL.iter().enumerate() {
            for b in &Icon::ALL[i + 1..] {
                assert_ne!(a.path(), b.path(), "{a:?} and {b:?} are one drawing");
            }
        }
        let drawn = |i: Icon| i.path().rsplit('/').next().unwrap_or_default();
        assert_eq!(drawn(PageKind::Assets.icon()), "cube.svg");
        assert_eq!(drawn(PageKind::Models.icon()), "robot.svg");
        assert_eq!(PanelKind::Models.icon(), PageKind::Models.icon());
        assert_eq!(drawn(PanelKind::Workflows.icon()), "tree-structure.svg");
        assert_eq!(drawn(words::icon(AssetKind::Object)), "package.svg");
        assert_eq!(drawn(Icon::Mesh), "cube-focus.svg");
        // A panel or a page is not drawn as another one.
        let places: Vec<Icon> = [
            PanelKind::Workflows,
            PanelKind::Templates,
            PanelKind::Queue,
            PanelKind::Log,
            PanelKind::Outputs,
            PanelKind::Models,
            PanelKind::Assistant,
            PanelKind::Graph,
        ]
        .map(PanelKind::icon)
        .into_iter()
        .chain([PageKind::Assets.icon()])
        .collect();
        for (i, a) in places.iter().enumerate() {
            assert!(!places[i + 1..].contains(a), "{a:?} names two places");
        }
    }
}
