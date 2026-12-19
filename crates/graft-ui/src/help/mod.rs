//! TR: the first-run tour and Help content; `overlay` draws over the canvas.
//!
//! ND (node help and publish) lives here too: a plugin's page `docs/nodes/<id>.md` opens in a dialog with F1 or
//! Help > Node Help (and the node's context menu); `pack` writes a subgraph to the user's own node pack.
//!
//! The tour is a short dismissable card over the canvas: Add Node, Run, the outputs and the models.
//! It shows once (a marker file under the data directory records that it was seen) and Help > Take
//! the Tour opens it again.
//!
//! Mounts: `install` runs once at start-up (register actions and key handlers there) and
//! `menu_items` adds rows to the menu named by the section (`crate::mounts`).

mod pack;
#[cfg(test)]
mod pack_tests;

use std::path::PathBuf;

use gpui_kit::prelude::FluentBuilder;
use gpui_kit::*;
use graft_tokens as tk;

use crate::{layout_store, mounts::Section, theme, widgets};

actions!(graft, [ShowTour, ShowNodeHelp, PublishSubgraph]);

/// The open node help page (title and Markdown text), if any.
#[derive(Default)]
struct NodeHelp {
    page: Option<(String, String)>,
}

impl Global for NodeHelp {}

/// A help page is a short text file; anything larger is refused rather than read.
const MAX_PAGE_BYTES: u64 = 256 << 10;

// `NODE_PAGES`: the pages of the Rust packs (`crates/graft-std/docs/nodes/*.md`), embedded by build.rs.
include!(concat!(env!("OUT_DIR"), "/node_pages.rs"));

/// The built-in Rust packs: no plugin folder, their pages are embedded.
const RUST_PACKS: &[&str] = &["graft.std", "graft.flow"];

/// Where a node's help page is.
pub(crate) enum Page {
    /// `<plugin folder>/docs/nodes/<id>.md`.
    File(PathBuf),
    /// A built-in Rust pack's page.
    Embedded(&'static str),
}

/// The help page a plugin ships for a node type: `<plugin folder>/docs/nodes/<id>.md`, or the embedded page of a
/// built-in Rust pack's node.
pub(crate) fn node_page(
    catalog: &crate::editor::Catalog,
    ty: &graft_types::NodeTypeRef,
) -> Option<Page> {
    let graft_types::NodeTypeRef::Plugin { plugin, name, .. } = ty else {
        return None;
    };
    if !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        return None;
    }
    let info = catalog.registry().plugin(plugin)?;
    match info.root.clone() {
        Some(root) => {
            let path = root.join("docs").join("nodes").join(format!("{name}.md"));
            path.is_file().then_some(Page::File(path))
        }
        None if RUST_PACKS.contains(&plugin.to_string().as_str()) => NODE_PAGES
            .iter()
            .find(|(id, _)| id == name)
            .map(|(_, text)| Page::Embedded(text)),
        None => None,
    }
}

/// Opens `page` in the help dialog.
pub(crate) fn show_page(title: &str, page: &Page, cx: &mut App) -> Result<(), String> {
    let text = match page {
        Page::File(path) => crate::editor::read_bounded(path, MAX_PAGE_BYTES, "a help page")?,
        Page::Embedded(text) => (*text).to_owned(),
    };
    let text = without_heading(&text, title).to_owned();
    cx.default_global::<NodeHelp>().page = Some((title.to_owned(), text));
    cx.refresh_windows();
    Ok(())
}

/// A page starts with the node's title as its heading; the dialog shows the title itself.
fn without_heading<'a>(text: &'a str, title: &str) -> &'a str {
    let (first, rest) = text.split_once('\n').unwrap_or((text, ""));
    let heading = first.strip_prefix("# ").map(str::trim);
    if heading.is_some_and(|h| h.eq_ignore_ascii_case(title)) {
        rest.trim_start()
    } else {
        text
    }
}

/// Whether a help page or the tour is on screen.
pub(crate) fn is_open(cx: &App) -> bool {
    cx.try_global::<NodeHelp>()
        .is_some_and(|h| h.page.is_some())
        || cx.try_global::<Tour>().is_some_and(|t| t.step.is_some())
}

/// Closes the help page, or the tour (as Skip does).
pub(crate) fn close(cx: &mut App) {
    if cx.default_global::<NodeHelp>().page.take().is_some() {
        cx.refresh_windows();
    } else {
        set_step(None, cx);
    }
}

/// Publishes subgraph `id` of `doc` to the user's node pack; the message says what happened.
pub(crate) fn publish_subgraph(
    doc: &graft_graph::GraphDoc,
    id: &graft_types::SubgraphId,
) -> Result<String, String> {
    let root = layout_store::resolve_data_dir(None).join("plugins");
    let done = pack::publish(doc, id, &root)?;
    let mut said = format!(
        "Published {} to your node pack. Reload Plugins (Window menu) to add it from Add Node, category My nodes.",
        done.title
    );
    if !done.gone.is_empty() {
        said.push_str(&format!(
            " It no longer has {}: workflows that use the node lose what they have there.",
            done.gone.join(", ")
        ));
    }
    Ok(said)
}

/// Each step: a title and one or two sentences.
const STEPS: [(&str, &str); 4] = [
    (
        "Add a node",
        "Press Space or Shift+A on the canvas, or choose Edit > Add Node, to search every node. Drag from a socket to connect two nodes.",
    ),
    (
        "Run the graph",
        "Press Ctrl+Enter or use the Run menu. Progress shows on the nodes and in the queue, and Ctrl+. cancels.",
    ),
    (
        "Find your results",
        "Finished images, video and audio collect in Outputs, in the right sidebar (Ctrl+3). Pick one to view it, right-click it for more, or drag it back onto the canvas.",
    ),
    (
        "Get models",
        "Press Ctrl+5 for Models, in the right sidebar, to see what is installed and download more. Help > Take the Tour shows this again.",
    ),
];

/// Where the tour stands: the step on screen (`None` = closed) and the marker file.
struct Tour {
    step: Option<usize>,
    marker: PathBuf,
}

impl Global for Tour {}

fn marker_path() -> PathBuf {
    layout_store::resolve_data_dir(None)
        .join("ui")
        .join("tour-seen")
}

fn mark_seen(tour: &Tour) {
    if let Some(dir) = tour.marker.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Err(e) = std::fs::write(&tour.marker, b"1") {
        tracing::warn!("could not record that the tour was seen: {e}");
    }
}

pub(crate) fn install(cx: &mut App) {
    let marker = marker_path();
    // A window under test starts without it: it would lie over everything the pointer does.
    let skip = cfg!(test) || std::env::var_os("GRAFT_NO_TOUR").is_some();
    let step = (!skip && !marker.exists()).then_some(0);
    cx.set_global(Tour { step, marker });
    cx.on_action(|_: &ShowTour, cx| {
        cx.global_mut::<Tour>().step = Some(0);
        cx.refresh_windows();
    });
}

pub(crate) fn menu_items(section: Section) -> Vec<MenuItem> {
    match section {
        Section::Help => vec![
            MenuItem::action("Node Help", ShowNodeHelp),
            MenuItem::action("Take the Tour", ShowTour),
        ],
        Section::Graph => vec![MenuItem::action(
            "Publish Subgraph to My Nodes",
            PublishSubgraph,
        )],
        _ => Vec::new(),
    }
}

fn set_step(step: Option<usize>, cx: &mut App) {
    let tour = cx.global_mut::<Tour>();
    tour.step = step;
    if step.is_none() {
        mark_seen(tour);
    }
    cx.refresh_windows();
}

fn button(
    id: &'static str,
    label: &'static str,
    primary: bool,
    on: impl Fn(&mut App) + 'static,
) -> Stateful<Div> {
    let (ink, fill) = if primary {
        (tk::ColorRole::OnAccent, tk::ColorRole::Accent)
    } else {
        (tk::ColorRole::Muted, tk::ColorRole::Field)
    };
    div()
        .id(id)
        .cursor_pointer()
        .px(theme::px_space(tk::Space::M))
        .py(theme::px_space(tk::Space::S))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .bg(theme::color(fill))
        .text_color(theme::color(ink))
        .child(label)
        .on_click(move |_, _, cx| on(cx))
}

/// A dismissable overlay over the canvas (the first-run tour). The shell draws it above the canvas; `None` draws nothing.
pub(crate) fn overlay(_window: &mut Window, cx: &mut App) -> Option<AnyElement> {
    if let Some((title, text)) = cx.try_global::<NodeHelp>().and_then(|h| h.page.clone()) {
        let body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .child(widgets::section_title(title))
            .child(
                div()
                    .id("node-help-text")
                    .max_h(px(520.0))
                    .overflow_y_scroll()
                    .child(crate::canvas::markdown(&text, px(14.0))),
            )
            .child(div().flex().justify_end().child(button(
                "node-help-close",
                "Close",
                true,
                close,
            )));
        return Some(widgets::modal("node-help", 1.6, body).into_any_element());
    }
    let step = cx.try_global::<Tour>()?.step?;
    let (title, text) = STEPS[step.min(STEPS.len() - 1)];
    let last = step + 1 >= STEPS.len();
    let body = div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::M))
        .child(widgets::section_title(title))
        .child(
            div()
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(text),
        )
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .child(
                    div()
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(format!("{} of {}", step + 1, STEPS.len())),
                )
                .child(
                    div()
                        .flex()
                        .gap(theme::px_space(tk::Space::S))
                        .child(button(
                            "tour-skip",
                            if last { "Close" } else { "Skip" },
                            false,
                            |cx| set_step(None, cx),
                        ))
                        .when(!last, |d| {
                            d.child(button("tour-next", "Next", true, move |cx| {
                                set_step(Some(step + 1), cx)
                            }))
                        }),
                ),
        );
    Some(widgets::modal("tour", 1.4, body).into_any_element())
}

#[cfg(test)]
mod tests {
    use super::without_heading;

    #[test]
    fn a_help_page_does_not_say_its_title_twice() {
        let page = "# Load image\n\nReads a picture.\n\n# More\n";
        let body = "Reads a picture.\n\n# More\n";
        assert_eq!(without_heading(page, "Load Image"), body);
        assert_eq!(without_heading(page, "Another node"), page);
        assert_eq!(without_heading("No heading", "No heading"), "No heading");
    }
}
