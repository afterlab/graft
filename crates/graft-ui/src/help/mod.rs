//! TR: the first-run tour and Help content; `overlay` draws over the canvas.
//!
//! ND (node help and publish) lives here too: a plugin's page `docs/nodes/<id>.md` opens in a dialog with F1 or
//! Help > Node Help (and the node's context menu); `pack` writes a subgraph to the user's own node pack.
//!
//! The tour (`tour`) points at the parts of the window one after the other.
//!
//! Mounts: `install` runs once at start-up (register actions and key handlers there) and
//! `menu_items` adds rows to the menu named by the section (`crate::mounts`).

mod news;
mod pack;
#[cfg(test)]
mod pack_tests;
mod tour;

use std::path::PathBuf;

use gpui_kit::*;

pub(crate) use tour::{Ground, begin, first_workflow, mark};

use crate::dialog::{Dialog, While, Width};
use crate::{layout_store, mounts::Section};

actions!(graft, [ShowTour, ShowNodeHelp, ShowNews, PublishSubgraph]);

/// The open node help page (title and Markdown text), if any.
#[derive(Default)]
struct NodeHelp {
    page: Option<(String, String)>,
    /// Where all of it can be read, in the browser.
    more: Option<String>,
    held: While,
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
    open_page(
        title.to_owned(),
        without_heading(&text, title).to_owned(),
        None,
        cx,
    );
    Ok(())
}

fn open_page(title: String, text: String, more: Option<String>, cx: &mut App) {
    let help = cx.default_global::<NodeHelp>();
    (help.page, help.more) = (Some((title, text)), more);
    cx.refresh_windows();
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
        || tour::is_on(cx)
}

/// Closes the help page, or the tour (as Skip does).
pub(crate) fn close(cx: &mut App) {
    if cx.default_global::<NodeHelp>().page.take().is_some() {
        cx.refresh_windows();
    } else {
        tour::end(cx);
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

pub(crate) fn install(cx: &mut App) {
    tour::install(cx);
    news::install(cx);
    cx.on_action(|_: &ShowNews, cx| news::show(cx));
}

pub(crate) fn menu_items(section: Section) -> Vec<MenuItem> {
    match section {
        Section::Help => vec![
            MenuItem::action("Node Help", ShowNodeHelp),
            MenuItem::action("Take the Tour", ShowTour),
            MenuItem::action("What's New", ShowNews),
        ],
        Section::Graph => vec![MenuItem::action(
            "Publish Subgraph to My Nodes",
            PublishSubgraph,
        )],
        _ => Vec::new(),
    }
}

/// The open help page or the step of the tour, over the window; `None` draws nothing.
pub(crate) fn overlay(ground: Ground, window: &mut Window, cx: &mut App) -> Option<Dialog> {
    let page = cx.try_global::<NodeHelp>().and_then(|h| h.page.clone());
    let step = tour::step(cx).filter(|_| !ground.covered);
    let mut held = std::mem::take(&mut cx.default_global::<NodeHelp>().held);
    let open = held.open(page.is_some() || step.is_some(), window, cx);
    cx.default_global::<NodeHelp>().held = held;
    let held = open?;
    if let Some((title, text)) = page {
        let page = Dialog::new("node-help", title, &held)
            .width(Width::Medium)
            .child(crate::canvas::markdown(&text, px(14.0)))
            .cancel("Close", |_, _, cx| close(cx));
        let more = cx.global::<NodeHelp>().more.clone();
        return Some(match more {
            Some(address) => {
                page.other("all", "All Changes", move |_, _, cx| cx.open_url(&address))
            }
            None => page,
        });
    }
    Some(tour::dialog(step?, &ground, &held, cx))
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
