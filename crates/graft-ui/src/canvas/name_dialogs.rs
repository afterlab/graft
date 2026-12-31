//! The details of a name in a prompt, and "What the model gets": the text as it is sent, with the numbered files.

use gpui_kit::*;
use graft_graph::PromptAssets;
use graft_graph::assets::AssetTable;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole};
use graft_types::{AssetId, FileKind, Sha256};
use std::ops::Range;
use std::path::PathBuf;
use std::rc::Rc;

use super::events::InputTarget;
use super::names::{self, Chip, Face, Way};
use super::view::CanvasView;
use crate::assets_tab::{thumbs, words};
use crate::dialog::{self, Dialog, Held, Width};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_space};
use crate::widgets::{self, ButtonKind};

/// A file with what stands under it.
struct Shown {
    id: Option<AssetId>,
    face: Option<Face>,
    kind: FileKind,
    title: SharedString,
    under: SharedString,
}

impl Shown {
    fn draw(&self, n: usize, folder: &Option<PathBuf>, window: &mut Window, cx: &mut App) -> AnyElement {
        let side = px(tk::canvas::SENT_PICTURE);
        let small = (self.id.as_ref().zip(self.face.as_ref())).and_then(|(id, face)| thumbs::of(id, face, folder, window, cx));
        let none = thumbs::Small::None;
        let small = if self.face.is_none() { Some(&none) } else { small.as_ref() };
        let label: SharedString = format!("{}: {}", self.title, self.under).into();
        div()
            .id(("sent-file", n))
            .role(Role::Image)
            .aria_label(label)
            .w(side)
            .flex()
            .flex_col()
            .gap(px_space(Space::Xxs))
            .child(thumbs::face(small, self.kind, size(side, side), Corners::all(px_radius(Radius::Small)), false, window, cx))
            .child(div().truncate().type_role(TypeRole::UiSmallStrong).child(self.title.clone()))
            .child(div().truncate().type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(self.under.clone()))
            .into_any_element()
    }
}

fn row(files: &[Shown], folder: &Option<PathBuf>, window: &mut Window, cx: &mut App) -> Div {
    let files: Vec<AnyElement> = files.iter().enumerate().map(|(n, f)| f.draw(n, folder, window, cx)).collect();
    div().flex().flex_wrap().gap(px_space(Space::S)).children(files)
}

/// "Picture 1" of "<Picture 1>".
fn plain(sent_as: &str) -> String {
    sent_as.trim_matches(['<', '>', '[', ']']).to_owned()
}

fn quiet(id: impl Into<ElementId>, text: impl Into<SharedString>) -> Stateful<Div> {
    let text = text.into();
    div().id(id).role(Role::Paragraph).aria_label(text.clone()).type_role(TypeRole::UiSmall).text_color(theme::color(ColorRole::Muted)).child(text)
}

// ----- what the model gets -----

struct Gets {
    held: Held,
    gets: Rc<PromptAssets>,
    folder: Option<PathBuf>,
    scroll: ScrollHandle,
    copied: bool,
}

pub(super) fn gets(gets: Rc<PromptAssets>, folder: Option<PathBuf>, window: &mut Window, cx: &mut App) {
    dialog::open(window, cx, |held, _, _| Gets { held, gets, folder, scroll: ScrollHandle::new(), copied: false });
}

/// Where the labels of the files stand in the text that is sent.
fn labels(p: &PromptAssets) -> Vec<Range<usize>> {
    let mut all: Vec<&str> = p.references.iter().filter_map(|r| r.sent_as.as_deref()).filter(|l| !l.is_empty()).collect();
    // "image 12" before "image 1".
    all.sort_by_key(|l| std::cmp::Reverse(l.len()));
    all.dedup();
    let mut out: Vec<Range<usize>> = Vec::new();
    for label in all {
        for (at, _) in p.sent.match_indices(label) {
            let here = at..at + label.len();
            if out.iter().all(|r| r.end <= here.start || here.end <= r.start) {
                out.push(here);
            }
        }
    }
    out.sort_by_key(|r| r.start);
    out
}

impl Render for Gets {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let p = self.gets.clone();
        let id_of = |name: &Option<String>| p.names.iter().find(|n| Some(&n.asset.name) == name.as_ref()).map(|n| n.asset.id.clone());
        let files: Vec<Shown> = (p.references.iter())
            .map(|r| {
                let from = match (&r.name, &r.label) {
                    (Some(name), Some(label)) => format!("{name}.{label}"),
                    (Some(name), None) => name.clone(),
                    _ => "wired by hand".to_owned(),
                };
                let id = id_of(&r.name);
                Shown {
                    face: r.sha256.clone().filter(|_| id.is_some()).map(|sha256| Face { sha256, kind: r.kind, path: None }),
                    id,
                    kind: r.kind,
                    title: r.sent_as.as_deref().map_or_else(|| words::file_kind(r.kind).to_owned(), plain).into(),
                    under: from.into(),
                }
            })
            .collect();
        let style = HighlightStyle { color: Some(theme::color(tk::canvas::NAME_ROLE)), font_weight: Some(FontWeight::BOLD), ..Default::default() };
        let marks: Vec<_> = labels(&p).into_iter().map(|r| (r, style)).collect();
        let sent: SharedString = p.sent.clone().into();
        let loras = p.names.iter().flat_map(|n| n.asset.loras.iter().filter(|l| l.used).map(move |l| format!("LoRA {} of @{}, strength {}", l.name, n.asset.name, l.strength)));
        let loras: Vec<_> = loras.enumerate().map(|(n, l)| quiet(("sent-lora", n), l)).collect();
        let text = div()
            .id("sent-text")
            .role(Role::Paragraph)
            .aria_label(sent.clone())
            .max_h(px(tk::canvas::SENT_TEXT_HEIGHT))
            .overflow_y_scroll()
            .track_scroll(&self.scroll)
            .p(px_space(Space::S))
            .rounded(px_radius(Radius::Small))
            .bg(theme::color(ColorRole::Field))
            .child(StyledText::new(sent.clone()).with_highlights(marks));
        let me = cx.entity().downgrade();
        Dialog::new("model-gets", names::GETS, &self.held)
            .width(Width::Large)
            .text(names::limits(&p))
            .children((!files.is_empty()).then(|| row(&files, &self.folder, window, cx)))
            .child(div().type_role(TypeRole::UiSmallStrong).child("Text"))
            .child(text)
            .children(loras)
            .cancel("Close", |_, window, cx| dialog::close(window, cx))
            .main(if self.copied { "Copied" } else { "Copy text" }, true, move |_, _, cx| {
                cx.write_to_clipboard(ClipboardItem::new_string(sent.to_string()));
                me.update(cx, |this, cx| {
                    this.copied = true;
                    cx.notify();
                })
                .ok();
            })
    }
}

// ----- the details of a name -----

struct Details {
    held: Held,
    canvas: WeakEntity<CanvasView>,
    target: InputTarget,
    chip: Chip,
    gets: Option<Rc<PromptAssets>>,
    files: Vec<Shown>,
    folder: Option<PathBuf>,
}

/// Every file of the name, with what became of it.
fn files_of(chip: &Chip, table: &AssetTable) -> Vec<Shown> {
    let bound = table.get(chip.name.as_ref()).map(|b| b.files.as_slice()).unwrap_or_default();
    let used = |sha: &Sha256, label: &str| chip.said.iter().flat_map(|s| &s.asset.files).find(|f| f.sha256 == *sha && f.label == label);
    let shown = |f: &graft_types::BoundFile| {
        let under = match used(&f.sha256, &f.label) {
            Some(u) if u.used => u.sent_as.as_deref().map_or_else(|| "sent".to_owned(), plain),
            Some(_) => "stays out".to_owned(),
            None => words::file_kind(f.kind).to_owned(),
        };
        Shown { id: Some(chip.id.clone()), face: Some(Face { sha256: f.sha256.clone(), kind: f.kind, path: f.path.clone() }), kind: f.kind, title: f.label.clone().into(), under: under.into() }
    };
    bound.iter().map(shown).collect()
}

pub(super) fn details(canvas: &Entity<CanvasView>, target: InputTarget, chip: Chip, gets: Option<Rc<PromptAssets>>, window: &mut Window, cx: &mut Context<CanvasView>) {
    let canvas = canvas.downgrade();
    // The canvas is being updated: it is read when that is done.
    window.defer(cx, move |window, cx| {
        let Some(view) = canvas.upgrade() else { return };
        let (files, folder) = {
            let view = view.read(cx);
            (files_of(&chip, &view.editor.doc().assets), view.actions.folder.borrow().clone())
        };
        dialog::open(window, cx, |held, _, _| Details { held, canvas, target, chip, gets, files, folder });
    });
}

impl Details {
    /// The way out of here to what a button does.
    fn way(&self, n: usize, way: Way) -> Stateful<Div> {
        let (canvas, target, name) = (self.canvas.clone(), self.target.clone(), self.chip.name.clone());
        let kind = if n == 0 && !self.chip.ways.is_empty() { ButtonKind::Primary } else { ButtonKind::Secondary };
        widgets::button(("name-way", n), way.label(), kind, true).on_click(move |_, window, cx| {
            dialog::close(window, cx);
            canvas.update(cx, |v, cx| v.name_way(&target, &name, &way, window, cx)).ok();
        })
    }
}

impl Render for Details {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let chip = self.chip.clone();
        let mut ways = chip.ways.clone();
        let missing = ways.contains(&Way::Import);
        for more in [Way::Open, Way::Choose, Way::Plain] {
            if !ways.contains(&more) && !(more == Way::Open && (missing || ways.contains(&Way::Keep))) {
                ways.push(more);
            }
        }
        let ways: Vec<_> = ways.into_iter().enumerate().map(|(n, w)| self.way(n, w)).collect();
        let said = chip.said.clone();
        let notes = said.iter().flat_map(|s| &s.notes).filter(|n| !n.message.is_empty());
        let notes: Vec<_> = notes.enumerate().map(|(n, note)| quiet(("name-note", n), note.message.clone())).collect();
        let loras = said.iter().flat_map(|s| &s.asset.loras).enumerate().map(|(n, l)| {
            let state = match (l.used, l.wired) {
                (true, true) => "used, as the workflow loads it".to_owned(),
                (true, false) => format!("used, strength {}", l.strength),
                (false, _) => "not used here".to_owned(),
            };
            let glyph = if l.used { Icon::Check } else { Icon::Minus };
            div().flex().items_center().gap(px_space(Space::Xs)).child(icon(glyph, Size::IconSmall, ColorRole::Muted)).child(quiet(("name-lora", n), format!("LoRA {}: {state}", l.name)))
        });
        let loras: Vec<_> = loras.collect();
        let gets = self.gets.clone().map(|gets| {
            let folder = self.folder.clone();
            let open = widgets::button("name-gets", names::GETS, ButtonKind::Secondary, true);
            widgets::with_icon(open, Icon::Eye, ColorRole::Muted).on_click(move |_, window, cx| {
                dialog::close(window, cx);
                super::name_dialogs::gets(gets.clone(), folder.clone(), window, cx);
            })
        });
        let files = std::mem::take(&mut self.files);
        let shown = row(&files, &self.folder, window, cx);
        self.files = files;
        Dialog::new("name-details", format!("@{}", chip.name), &self.held)
            .width(Width::Large)
            .text(format!("{}, version {}. {}", words::kind(chip.kind), chip.version, chip.line))
            .child(shown)
            .children(loras)
            .children(notes)
            .child(div().flex().flex_wrap().gap(px_space(Space::S)).children(ways))
            .children(gets.map(|g| div().flex().child(g)))
            .cancel("Close", |_, window, cx| dialog::close(window, cx))
    }
}

#[cfg(test)]
mod tests {
    use super::labels;

    #[test]
    fn labels_are_found_whole() {
        let r = |sent_as: &str| serde_json::json!({"kind": "picture", "sent_as": sent_as});
        let p = serde_json::json!({"scope": "root", "node": "n", "port": "text", "path": "n", "written_in": [], "text": "",
            "sent": "image 1 and image 12", "names": [], "references": [r("image 1"), r("image 12")]});
        assert_eq!(labels(&serde_json::from_value(p).unwrap()), [0..7, 12..20]);
    }
}
