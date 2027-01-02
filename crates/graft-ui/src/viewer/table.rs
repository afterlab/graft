//! Manifest diff view: what differs between A and B (or every field of A alone).

use std::collections::HashMap;

use gpui_kit::*;
use graft_tokens as tk;
use graft_types::NodeTypeRef;

use super::item::{ManifestState, OutputItem};
use super::manifest_diff::{self, Change, Section};
use super::panel::OutputsPanel;
use super::ui::message;
use crate::icons::Icon;
use crate::theme::{self, StyledExt};

fn cell(text: Option<&str>, ink: tk::ColorRole) -> Div {
    let body = div().flex_1().min_w_0().type_role(tk::TypeRole::Value).text_color(theme::color(ink));
    match text {
        Some(t) => body.child(t.to_owned()),
        None => body.child("\u{2014}").text_color(theme::color(tk::ColorRole::Faint)),
    }
}

fn label_cell(text: &str) -> Div {
    div()
        .w(theme::px_size(tk::Size::ViewerLabelColumn))
        .flex_none()
        .type_role(tk::TypeRole::Value)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child(text.to_owned())
}

fn section_header(section: Section) -> Div {
    div()
        .mt(theme::px_space(tk::Space::S))
        .pb(theme::px_space(tk::Space::Xxs))
        .border_b_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .type_role(tk::TypeRole::UiSmallStrong)
        .text_color(theme::color(tk::ColorRole::Foreground))
        .child(section.title())
}

fn row() -> Div {
    div().w_full().flex().gap(theme::px_space(tk::Space::S)).py(theme::px_space(tk::Space::Xxs))
}

fn title_row(columns: &[&str]) -> Div {
    let mut head = row().type_role(tk::TypeRole::UiSmallStrong).text_color(theme::color(tk::ColorRole::Muted)).child(div().w(theme::px_size(tk::Size::ViewerLabelColumn)).flex_none());
    for name in columns {
        head = head.child(div().flex_1().min_w_0().overflow_hidden().text_ellipsis().whitespace_nowrap().child((*name).to_owned()));
    }
    head
}

fn scroller() -> Stateful<Div> {
    div()
        .id("manifest-scroll")
        .size_full()
        .overflow_y_scroll()
        .flex()
        .flex_col()
        .p(theme::px_space(tk::Space::M))
        .bg(theme::color(tk::ColorRole::Surface))
}

impl OutputsPanel {
    fn manifest_of<'a>(item: Option<&'a OutputItem>, which: &str) -> Result<&'a std::sync::Arc<graft_engine::RunManifest>, String> {
        let Some(item) = item else { return Err(format!("Select an output for {which}.")) };
        match &item.manifest {
            ManifestState::Loaded(m) => Ok(m),
            ManifestState::Unread => Err("Reading the details…".into()),
            ManifestState::Missing => Err(format!("What made {} is not known: Graft did not save it, or it was changed since.", item.name)),
            ManifestState::Invalid(e) => Err(format!("The details of {} cannot be read: {e}", item.name)),
        }
    }

    /// The names of the nodes of these runs' graphs, the usual titles as the canvas shows them.
    fn node_names(&self, graphs: &[&serde_json::Value], cx: &App) -> HashMap<String, String> {
        let registry = self._bridge.read(cx).engine().map(|e| e.registry());
        manifest_diff::names(graphs, |graph, ty| {
            let ty = ty.parse::<NodeTypeRef>().ok()?;
            match &ty {
                NodeTypeRef::Subgraph(id) => {
                    let sub = graph.get("subgraphs")?.get(id.to_string())?;
                    Some(sub.get("title")?.as_str()?.to_owned())
                }
                NodeTypeRef::Plugin { .. } => registry
                    .as_ref()?
                    .resolve(&ty)
                    .map(|s| crate::display::title(&s.title)),
            }
        })
    }

    pub(super) fn manifest_table(&self, cx: &App) -> AnyElement {
        let (a, b) = (self.selected(self.a), self.selected(self.b));
        let ma = match Self::manifest_of(a, "A") {
            Ok(m) => m,
            Err(text) => return message(Icon::Info, text, tk::ColorRole::Muted).into_any_element(),
        };
        let Some(b) = b else { return self.single_manifest(a.map_or("", |i| i.name.as_str()), ma, cx) };
        let mb = match Self::manifest_of(Some(b), "B") {
            Ok(m) => m,
            Err(text) => return message(Icon::Info, text, tk::ColorRole::Muted).into_any_element(),
        };
        let diff = manifest_diff::diff(ma, mb);
        let names = self.node_names(&[&ma.graph, &mb.graph], cx);
        let name_a = a.map_or("A", |i| i.name.as_str());
        let mut list = scroller()
            .child(div().type_role(tk::TypeRole::Ui).text_color(theme::color(tk::ColorRole::Muted)).child(format!(
                "{} fields differ, {} are the same",
                diff.rows.len(),
                diff.same
            )))
            .child(title_row(&[&format!("A  {name_a}"), &format!("B  {}", b.name)]));
        if diff.rows.is_empty() {
            list = list.child(div().mt(theme::px_space(tk::Space::M)).text_color(theme::color(tk::ColorRole::Ok)).child("The two manifests are identical in every compared field."));
        }
        let mut current: Option<Section> = None;
        for r in &diff.rows {
            if current != Some(r.section) {
                current = Some(r.section);
                list = list.child(section_header(r.section));
            }
            let (ink_a, ink_b) = match r.change {
                Change::Changed => (tk::ColorRole::Muted, tk::ColorRole::Warn),
                Change::Added => (tk::ColorRole::Faint, tk::ColorRole::Ok),
                Change::Removed => (tk::ColorRole::Error, tk::ColorRole::Faint),
            };
            let named = |v: &Option<String>| v.as_deref().map(|v| manifest_diff::named_value(v, &names));
            let (va, vb) = (named(&r.a), named(&r.b));
            list = list.child(row().child(label_cell(&manifest_diff::named_label(&r.label, &names))).child(cell(va.as_deref(), ink_a)).child(cell(vb.as_deref(), ink_b)));
        }
        list.into_any_element()
    }

    fn single_manifest(&self, name: &str, manifest: &graft_engine::RunManifest, cx: &App) -> AnyElement {
        let names = self.node_names(&[&manifest.graph], cx);
        let mut list = scroller()
            .child(div().type_role(tk::TypeRole::Ui).text_color(theme::color(tk::ColorRole::Muted)).child("Manifest of A. Ctrl+click another thumbnail to compare."))
            .child(title_row(&[name]));
        let mut current: Option<Section> = None;
        for (section, key, value) in manifest_diff::describe(manifest) {
            if current != Some(section) {
                current = Some(section);
                list = list.child(section_header(section));
            }
            let value = manifest_diff::named_value(&value, &names);
            list = list.child(row().child(label_cell(&manifest_diff::named_label(&key, &names))).child(cell(Some(&value), tk::ColorRole::Foreground)));
        }
        list.into_any_element()
    }
}
