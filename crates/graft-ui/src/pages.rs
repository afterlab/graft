//! The large pages beside the canvas, for the Start page and the Window menu. A page that is not in this Graft has no
//! action and is shown in neither place.

use gpui_kit::Action;

use crate::icons::Icon;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BigPage {
    Library,
    Assets,
}

impl BigPage {
    const ALL: [Self; 2] = [Self::Library, Self::Assets];

    /// The pages there are, in the order both places list them.
    pub fn there() -> impl Iterator<Item = (Self, Box<dyn Action>)> {
        Self::ALL.into_iter().filter_map(|p| Some((p, p.action()?)))
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Library => "Model library",
            Self::Assets => "Assets",
        }
    }

    pub fn icon(self) -> Icon {
        match self {
            Self::Library => Icon::Stack,
            Self::Assets => Icon::Pin,
        }
    }

    /// What opens it; `None` until the page exists.
    fn action(self) -> Option<Box<dyn Action>> {
        match self {
            Self::Library | Self::Assets => None,
        }
    }
}
