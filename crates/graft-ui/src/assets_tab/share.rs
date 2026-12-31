//! The question of Export Workflow: which assets go along. Nobody gives a picture or a voice away without having read it.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_graph::assets::AssetTable;
use graft_tokens as tk;
use graft_types::fs_util::size_label;
use graft_types::{AssetKind, FileState};
use std::path::Path;
use std::rc::Rc;

use super::card::tick_box;
use super::{engine, words};
use crate::dialog::{self, Dialog, Held, Width};
use crate::icons::icon;
use crate::models::controls::small;
use crate::theme::{self, StyledExt};

/// An asset the workflow uses.
struct Line {
    name: String,
    kind: AssetKind,
    holds: String,
    /// None: its files are not on this PC, so only its name can go.
    bytes: Option<u64>,
    take: bool,
}

type Then = Rc<dyn Fn(Vec<String>, &mut Window, &mut App)>;

pub struct ShareDialog {
    lines: Vec<Line>,
    held: Held,
    then: Then,
}

/// Asks about the assets of `table`; `then` gets the names of those that stay out. `folder`: where the workflow is.
pub fn ask(
    table: &AssetTable,
    folder: Option<&Path>,
    window: &mut Window,
    cx: &mut App,
    then: impl Fn(Vec<String>, &mut Window, &mut App) + 'static,
) {
    let library = engine(cx);
    let line = |(name, binding): (&String, &graft_types::AssetBinding)| {
        let asset = library
            .as_ref()
            .and_then(|e| e.asset_library().get(&binding.id));
        let versions = || asset.iter().flat_map(|a| &a.versions);
        let size = |file: &graft_types::BoundFile| {
            let mut known = versions().flat_map(|v| &v.files);
            let known = known.find(|f| f.sha256 == file.sha256);
            let state = known
                .zip(library.as_ref())
                .map(|(f, e)| e.asset_library().file_state(f));
            if let Some(FileState::Ready { path }) = state {
                return std::fs::metadata(path).ok().map(|m| m.len());
            }
            // The copy the workflow brought along.
            let copy = folder?.join(file.path.as_ref()?);
            std::fs::metadata(copy).ok().map(|m| m.len())
        };
        let bytes = binding.files.iter().map(size).sum::<Option<u64>>();
        let files = binding.files.iter().map(|f| (f.kind, f.label.as_str()));
        Line {
            name: name.clone(),
            kind: binding.kind,
            holds: words::kinds_of(files),
            bytes,
            take: bytes.is_some(),
        }
    };
    let lines: Vec<Line> = table.iter().map(line).collect();
    dialog::open(window, cx, |held, _, _| ShareDialog {
        lines,
        held,
        then: Rc::new(then),
    });
}

#[cfg(test)]
pub(crate) fn top(window: &Window, cx: &App) -> Option<Entity<ShareDialog>> {
    dialog::top_view(window, cx)
}

impl ShareDialog {
    pub(crate) fn go(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let out = self.lines.iter().filter(|l| !l.take);
        let out: Vec<String> = out.map(|l| l.name.clone()).collect();
        let then = self.then.clone();
        dialog::close(window, cx);
        window.defer(cx, move |window, cx| then(out, window, cx));
    }

    pub(crate) fn turn(&mut self, ix: usize, cx: &mut Context<Self>) {
        if let Some(line) = self.lines.get_mut(ix).filter(|l| l.bytes.is_some()) {
            line.take = !line.take;
            cx.notify();
        }
    }

    fn line(&self, ix: usize, cx: &mut Context<Self>) -> Stateful<Div> {
        let l = &self.lines[ix];
        let size = match l.bytes {
            Some(bytes) => size_label(bytes),
            None => "not on this PC, so only its name goes along".to_owned(),
        };
        let facts = [words::kind(l.kind).to_owned(), l.holds.clone(), size].join(" · ");
        div()
            .id(("share-asset", ix))
            .debug_selector(move || format!("share-asset-{ix}"))
            .role(Role::CheckBox)
            .aria_label(format!("Include @{}, {facts}", l.name))
            .aria_toggled(if l.take {
                Toggled::True
            } else {
                Toggled::False
            })
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::S))
            .rounded(theme::px_radius(tk::Radius::Small))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Divider))
            .when(l.bytes.is_some(), |d| {
                d.tab_index(0)
                    .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::AccentHover)))
                    .hover(|s| s.border_color(theme::color(tk::ColorRole::BorderHover)))
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| this.turn(ix, cx)))
            })
            .child(tick_box(l.take))
            .child(icon(
                words::icon(l.kind),
                tk::Size::Icon,
                tk::ColorRole::Muted,
            ))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .truncate()
                            .type_role(tk::TypeRole::RowTitle)
                            .child(format!("@{}", l.name)),
                    )
                    .child(small(facts, tk::ColorRole::Muted)),
            )
    }
}

impl Render for ShareDialog {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let title = match self.lines.len() {
            1 => "This workflow uses 1 asset. Include it?".to_owned(),
            n => format!("This workflow uses {n} assets. Include them?"),
        };
        let taken = self.lines.iter().filter(|l| l.take);
        let bytes: u64 = taken.filter_map(|l| l.bytes).sum();
        let size = match bytes {
            0 => "No asset goes along".to_owned(),
            n => format!("{} of assets", size_label(n)),
        };
        let rows: Vec<_> = (0..self.lines.len()).map(|ix| self.line(ix, cx)).collect();
        Dialog::new("share", title, &self.held)
            .width(Width::Medium)
            .text("Whoever gets the file has the pictures and voices of those you include, with their descriptions. Of the others only the name and the fingerprints of their files go along.")
            .child(
                div()
                    .id("share-list")
                    .role(Role::Group)
                    .aria_label("Assets to include")
                    .max_h(theme::scaled(tk::assets::SHARE_LIST_HEIGHT))
                    .overflow_y_scroll()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xs))
                    .children(rows),
            )
            .aside(super::explains("share-size", size))
            .cancel("Cancel", |_, window, cx| dialog::close(window, cx))
            .main("Export…", true, cx.listener(|this, _: &(), window, cx| this.go(window, cx)))
    }
}
