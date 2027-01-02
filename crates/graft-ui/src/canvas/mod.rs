//! The node canvas: `CanvasElement` draws one scope of the open document with viewport culling
//! through a grid index, three levels of detail, wires batched into one path per colour, reroutes
//! and frames; at the full level of detail node cards hold real controls laid out in rems inside
//! the rem-zoom wrapper, so they scale with the zoom. Geometry comes from tokens, never from
//! layout. Every edit is a transaction on the core session: one gesture state machine turns
//! presses and drags into selections and edits; commands, palette and context menus do the rest.
//!
//! | Module | Role |
//! |---|---|
//! | `model` | what the canvas draws (graph units) |
//! | `project`, `values` | the session's document as the view-model; widget values ⇄ JSON constants |
//! | `hit`, `gesture`, `finish` | hit priority, the gesture state machine, what each gesture commits |
//! | `commit`, `commands`, `labels` | the write path (transactions, selection, widget values), editing commands, history labels |
//! | `file_moves` | workflow files renamed, moved or thrown away: the tabs and the input files follow |
//! | `palette`, `find`, `context`, `panes`, `decor` | add-node palette and its find mode (nodes of the graph), context menus, tabs/history/notice, editing paint |
//! | `sockets` | the "+" rows: adding and removing list parts, and a subgraph's sockets (add, rename, move, remove) |
//! | `socket_control` | how a subgraph's String input is shown on its cards: text or a dropdown with named options |
//! | `borders` | the one border of a card, painted after every fill |
//! | `align` | Graph > Align to Grid: the selection (or everything) onto the grid in one step |
//! | `node_commands`, `frame_commands`, `rename` | node menu commands (colour, collapse, lock, dissolve), frame menu commands (fit, select contents, lock, bypass, mute, convert, remove, delete with contents, colour) and the rename field |
//! | `blocked` | a Run refused for a needed node: the status line, the socket pulse, the Log lines |
//! | `activity`, `activity_paint`, `activity_edge`, `runinfo` | the run look of nodes (glow, outline, progress, tags, previews), the off-screen indicator, what the engine reported per node |
//! | `recovered` | unsaved work of the last session: its tabs, the line that says so, Discard |
//! | `map_card`, `minimap`, `zoom_controls`, `settings` | the minimap card, what its map shows, the canvas side of it, settings kept between sessions |
//! | `geometry`, `header` | node, row and socket positions from tokens; the header's title and category split |
//! | `media_slots`, `clearance` | previews, compares and loader files in node bodies; grown nodes push the nodes below them clear |
//! | `viewport` | pan/zoom transform and level-of-detail bands |
//! | `index` | uniform-grid spatial index for culling |
//! | `wires` | wires through reroutes in three styles (spline, angled, straight), batched per colour; hit-testing |
//! | `paint` | grid, frames, painted nodes, sockets, reroutes |
//! | `rem_zoom` | the rem-zoom wrapper around a card's layout, prepaint and paint |
//! | `card`, `controls` | full-detail node cards and their controls (gpui-kit or rem-only) |
//! | `select_menu` | the option list a rem select trigger opens |
//! | `follow` | a new projection numbers the cards anew: the running gesture, the open menus and the hover go along or end |
//! | `element`, `view` | the element and the panel view (input, cards, actions) |
//! | `harness`, `overlay`, `probe`, `fixture`, `fixture_doc` | development examples only (`--features dev`): frame-time overlay, history list, evidence probes, the 1,200-node fixture (as a document) |

mod activity;
mod own_templates;
mod agent;
mod align;
mod asset_drop;
mod asset_link;
mod asset_node;
mod assets;
mod result_assets;
pub(crate) mod assist;
mod blocked;
mod work;
mod activity_edge;
mod activity_paint;
mod card;
mod card_views;
mod clearance;
mod commands;
mod compact;
mod commit;
mod context;
mod context_menu;
mod curve;
mod curve_edit;
mod publish_acts;
pub mod controls;
mod decor;
mod drop;
mod element;
mod events;
mod file_moves;
mod find;
mod follow;
mod finish;
mod header;
pub(crate) use activity_paint::clock;
pub(crate) use header::measure;
#[cfg(feature = "dev")]
mod harness;
mod frame_commands;
mod notes;
#[cfg(feature = "dev")]
mod fixture;
#[cfg(feature = "dev")]
mod fixture_doc;
pub mod geometry;
mod gesture;
mod hit;
mod hovercard;
mod index;
mod jobs;
mod interface;
pub(crate) mod labels;
mod layers;
mod live;
mod living;
mod loader;
mod motion;
pub mod locate;
mod media_slots;
mod menu_tree;
mod map_card;
mod minimap;
pub mod model;
mod node_commands;
mod node_help;
mod field_keys;
mod number_edits;
mod name_acts;
mod name_dialogs;
pub(crate) mod names;
#[cfg(feature = "dev")]
mod overlay;
mod paint;
mod place;
mod runpaths;
mod palette;
mod panes;
mod borders;
#[cfg(test)]
mod borders_tests;
#[cfg(test)]
mod living_tests;
#[cfg(test)]
mod outside_tests;
#[cfg(test)]
mod clear_tests;
#[cfg(test)]
mod history_tests;
#[cfg(test)]
mod map_tests;
#[cfg(test)]
mod number_tests;
#[cfg(test)]
mod pace_tests;
#[cfg(test)]
mod parts_tests;
#[cfg(test)]
mod size_tests;
#[cfg(test)]
mod socket_control_tests;
#[cfg(test)]
mod sockets_tests;
#[cfg(test)]
mod stage;
mod tab_book;
pub(crate) use self::assets::AssetUser;
pub(crate) use drop::write_new;
pub(crate) use file_moves::Move;
pub(crate) use tab_book::tell_apart;
mod tab_commands;
mod paste;
#[cfg(feature = "dev")]
mod probe;
mod prompt;
pub mod project;
mod recovered;
mod rem_zoom;
mod rename;
mod reset;
mod row_acts;
mod runinfo;
pub mod rows;
pub mod run_dock;
pub mod widgets;
mod seed_mode;
mod select_menu;
mod snap;
mod socket_control;
mod sockets;
pub mod settings;
#[cfg(test)]
mod arranging_tests;
#[cfg(test)]
pub(crate) mod editing_tests;
#[cfg(test)]
mod finding_tests;
#[cfg(test)]
mod fitting_tests;
#[cfg(test)]
mod settings_tests;
#[cfg(test)]
mod stream_tests;
pub mod values;
#[cfg(test)]
mod untouched_tests;
mod view;
mod viewer_hooks;
mod arranging;
mod prompt_panel;
mod suggest;
mod travel;
#[cfg(test)]
mod travel_tests;
pub mod viewport;
mod wires;
mod workflows;
mod zoom_controls;

pub use blocked::{BlockAction, Here, RunBlock};
pub use runinfo::duration_text;
pub(crate) use runinfo::render_rgb;
pub(crate) use notes::markdown;
pub(crate) use panes::notice_toast;
pub(crate) use runpaths::resolve as resolve_run_path;
#[cfg(feature = "dev")]
pub use controls::WidgetSet;
pub use events::{CanvasEvent, InputTarget, ModelName};
pub use jobs::RunTicket;
pub use run_dock::RunDock;
pub use wires::WireStyle;
pub use tab_commands::CloseTabs;
pub(crate) use own_templates::TemplateSource;
pub(crate) use tab_commands::{copy_title, name_problem, renamed};
pub use workflows::{TabActivity, WorkflowInfo};
pub use view::{CanvasOptions, CanvasView};
#[cfg(feature = "dev")]
pub use harness::Harness;
#[cfg(feature = "dev")]
pub use fixture::NODES as FIXTURE_NODES;

use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Space};

use crate::icons::{Icon, icon};
use crate::theme;

/// The graph panel's empty state, in the middle of what the cards at the bottom leave of a canvas this high. Its lines wrap
/// in a narrow one; in a low one only the way to add a node stays.
fn empty_state(height: Pixels) -> impl IntoElement {
    let roomy = height > theme::scaled(360.0);
    let key = |label: &'static str| {
        div()
            .h(theme::scaled(24.0))
            .min_w(theme::scaled(24.0))
            .px(theme::px_space(Space::S))
            .flex()
            .items_center()
            .justify_center()
            .rounded(theme::px_radius(tk::Radius::Small))
            .border_1()
            .border_color(theme::color(ColorRole::Border))
            .bg(theme::color(ColorRole::SurfaceRaised))
            .text_color(theme::color(ColorRole::Muted))
            .child(label)
    };
    div()
        .absolute()
        .inset_0()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .px(theme::px_space(Space::L))
        .pb(theme::scaled(tk::canvas::run_pill::ROW + 2.0 * tk::canvas::run_pill::INSET))
        .gap(theme::px_space(Space::L))
        .children(roomy.then(|| icon(Icon::Brand, tk::Size::IconLarge, ColorRole::Faint).flex_none().size(theme::scaled(72.0))))
        .child(
            div()
                .debug_selector(|| "canvas-empty".into())
                .max_w_full()
                .text_center()
                .flex()
                .flex_col()
                .items_center()
                .gap(theme::px_space(Space::S))
                .child(div().text_size(theme::scaled(20.0)).font_weight(FontWeight::SEMIBOLD).text_color(theme::color(ColorRole::Muted)).child("This workflow is empty"))
                .child(
                    div()
                        .max_w_full()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .justify_center()
                        .gap(theme::px_space(Space::S))
                        .text_size(theme::scaled(14.0))
                        .text_color(theme::color(ColorRole::Faint))
                        .child("Double-click the canvas or press")
                        .child(key("Space"))
                        .child("to add a node"),
                )
                .children(roomy.then(|| {
                    div()
                        .max_w_full()
                        .text_size(theme::scaled(12.0))
                        .text_color(theme::color(ColorRole::Faint))
                        .child("Hold Space and drag to move around; the wheel zooms, Shift and the wheel move sideways")
                })),
        )
}
