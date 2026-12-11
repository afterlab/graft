//! The node canvas (A2): `CanvasElement` draws the graph with viewport culling through a grid
//! index, three levels of detail, wires batched into one path per colour, reroutes and frames;
//! at the full level of detail node cards hold real controls laid out in rems inside the rem-zoom
//! wrapper, so they scale with the zoom. Geometry comes from tokens, never from layout.
//!
//! | Module | Role |
//! |---|---|
//! | `model` | what the canvas draws (graph units) |
//! | `geometry` | node, row and socket positions from tokens |
//! | `viewport` | pan/zoom transform and level-of-detail bands |
//! | `index` | uniform-grid spatial index for culling |
//! | `wires` | Bézier wires through reroutes, batched per colour; hover hit-testing |
//! | `paint` | grid, frames, painted nodes, sockets, reroutes |
//! | `rem_zoom` | the rem-zoom wrapper around a card's layout, prepaint and paint |
//! | `card`, `controls` | full-detail node cards and their controls (gpui-kit or rem-only) |
//! | `select_menu` | the option list a rem select trigger opens |
//! | `element`, `view` | the element and the panel view (input, cards, actions) |
//! | `overlay`, `probe`, `fixture` | frame-time overlay, evidence probes, the 1,200-node fixture |

mod card;
pub mod controls;
mod element;
pub mod fixture;
pub mod geometry;
mod index;
pub mod model;
mod overlay;
mod paint;
mod probe;
mod rem_zoom;
mod select_menu;
mod view;
pub mod viewport;
mod wires;

pub use controls::WidgetSet;
pub use view::{CanvasOptions, CanvasView};

use gpui_kit::*;
use leaxer_tokens::{self as tk, ColorRole, Space, TypeRole};

use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};

/// The graph panel's empty state.
fn empty_state() -> impl IntoElement {
    div()
        .size_full()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap(theme::px_space(Space::S))
        .bg(theme::color(ColorRole::Canvas))
        .text_color(theme::color(ColorRole::Faint))
        .child(icon(Icon::Graph, tk::Size::IconLarge, ColorRole::Faint))
        .child(div().type_role(TypeRole::Ui).child("No graph open. Press Space to add a node."))
}
