//! Drawing the library: tabs, search, tag chips, the list and the selected entry's actions.

use gpui_kit::component::Sizable;
use gpui_kit::component::input::Input;
use gpui_kit::*;
use graft_tokens as tk;

use super::panel::{LibraryPanel, Pick, Tab};
use super::scan::Source;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, icon_text_button, message, text_button};

/// One list entry's text, already cut for drawing.
struct Row {
    pick: Pick,
    title: String,
    description: String,
    detail: String,
    tags: Vec<String>,
}

impl LibraryPanel {
    fn header(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let search = self.search_state(window, cx);
        let tab = |id: &'static str, label: &'static str, tab: Tab, cx: &mut Context<Self>| {
            text_button(id, label, self.tab == tab, true)
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.set_tab(tab, cx)))
        };
        let tabs = div()
            .flex()
            .gap(theme::px_space(tk::Space::Xxs))
            .child(tab("library-templates", "Templates", Tab::Templates, cx))
            .child(tab("library-workflows", "Workflows", Tab::Workflows, cx))
            .child(tab("library-projects", "Projects", Tab::Projects, cx));
        let mut tags = div()
            .flex()
            .flex_wrap()
            .gap(theme::px_space(tk::Space::Xxs));
        for (ix, name) in self.tags().into_iter().enumerate() {
            let active = self.tag.as_ref() == Some(&name);
            let pick = if active { None } else { Some(name.clone()) };
            tags = tags.child(
                text_button(
                    ("library-tag", ix),
                    crate::display::words(&name),
                    active,
                    true,
                )
                .on_click(
                    cx.listener(move |this, _: &ClickEvent, _, cx| this.set_tag(pick.clone(), cx)),
                ),
            );
        }
        let mut top = div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::Xs))
            .child(
                div()
                    .flex_1()
                    .child(Input::new(&search).small().prefix(icon(
                        Icon::Search,
                        tk::Size::IconSmall,
                        tk::ColorRole::Faint,
                    ))),
            );
        if self.tab == Tab::Projects {
            top = top.child(
                icon_button("library-add-project", Icon::FolderOpen, false, true)
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.add_project(cx))),
            );
        }
        if self.tab != Tab::Templates {
            top = top.child(
                icon_button("library-refresh", Icon::Repeat, false, !self.loading)
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| this.reload(cx))),
            );
        }
        div()
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .p(theme::px_space(tk::Space::S))
            .border_b_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .child(tabs)
            .child(top)
            .child(tags)
    }

    fn rows(&self) -> Vec<Row> {
        match self.tab {
            Tab::Templates => self
                .visible_templates()
                .into_iter()
                .map(|t| Row {
                    pick: Pick::Template(t.name.clone()),
                    title: t.title.clone(),
                    description: t.description.clone(),
                    detail: if t.needs.is_empty() {
                        String::new()
                    } else {
                        format!("Needs: {}", t.needs.join(", "))
                    },
                    tags: t.tags.clone(),
                })
                .collect(),
            Tab::Workflows => self
                .visible_flows()
                .into_iter()
                .map(|f| Row {
                    pick: Pick::Workflow(f.path.clone()),
                    title: f.title.clone(),
                    description: f.description.clone(),
                    detail: match f.source {
                        Source::Recent => format!("Recent \u{b7} {}", f.path.display()),
                        Source::Example => "Example".to_owned(),
                        Source::Project => format!("Project \u{b7} {}", f.path.display()),
                    },
                    tags: f.tags.clone(),
                })
                .collect(),
            Tab::Projects => self
                .projects
                .iter()
                .filter(|p| {
                    let key = format!("{} {}", p.name, p.path.display()).to_lowercase();
                    self.matches(&key, &[])
                })
                .map(|p| Row {
                    pick: Pick::Project(p.path.clone()),
                    title: p.name.clone(),
                    description: format!(
                        "Outputs go to {}",
                        p.path.join(graft_core::project::OUTPUTS).display()
                    ),
                    detail: p.path.display().to_string(),
                    tags: Vec::new(),
                })
                .collect(),
        }
    }

    fn card(&self, ix: usize, row: Row, cx: &mut Context<Self>) -> Stateful<Div> {
        let selected = self.selected.as_ref() == Some(&row.pick);
        let pick = row.pick.clone();
        let tags = row.tags.iter().fold(
            div()
                .flex()
                .flex_wrap()
                .gap(theme::px_space(tk::Space::Xxs)),
            |d, tag| d.child(chip(crate::display::words(tag), tk::ColorRole::Muted)),
        );
        div()
            .id(("library-entry", ix))
            .w_full()
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .p(theme::px_space(tk::Space::S))
            .rounded(theme::px_radius(tk::Radius::Medium))
            .border_1()
            .border_color(theme::color(if selected {
                tk::ColorRole::Accent
            } else {
                tk::ColorRole::Border
            }))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .cursor_pointer()
            .hover(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
            .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                this.select(pick.clone(), cx);
                if e.click_count() >= 2 {
                    this.open(&pick, window, cx);
                }
            }))
            .child(
                div()
                    .type_role(tk::TypeRole::UiSmallStrong)
                    .child(row.title),
            )
            .children((!row.description.is_empty()).then(|| {
                div()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(row.description)
            }))
            .children((!row.detail.is_empty()).then(|| {
                div()
                    .overflow_hidden()
                    .text_ellipsis()
                    .whitespace_nowrap()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Faint))
                    .child(row.detail)
            }))
            .child(tags)
    }

    /// The selected entry's actions.
    fn footer(&self, pick: &Pick, cx: &mut Context<Self>) -> Div {
        let open_pick = pick.clone();
        let label = match pick {
            Pick::Template(_) => "New from template",
            Pick::Workflow(_) => "Open",
            Pick::Project(_) => "Show workflows",
        };
        let mut buttons = div()
            .flex()
            .flex_wrap()
            .gap(theme::px_space(tk::Space::Xxs))
            .child(
                icon_text_button("library-open", Icon::Graph, label, true).on_click(cx.listener(
                    move |this, _: &ClickEvent, window, cx| this.open(&open_pick, window, cx),
                )),
            );
        if let Pick::Workflow(path) | Pick::Project(path) = pick {
            let path = path.clone();
            buttons = buttons.child(
                icon_text_button("library-reveal", Icon::FolderOpen, "Show in folder", true)
                    .on_click(
                        cx.listener(move |this, _: &ClickEvent, _, cx| this.reveal(&path, cx)),
                    ),
            );
        }
        div()
            .flex_none()
            .p(theme::px_space(tk::Space::S))
            .border_t_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .child(buttons)
    }
}

impl Render for LibraryPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let header = self.header(window, cx);
        let rows = self.rows();
        let any = !rows.is_empty();
        let body = if any {
            let cards: Vec<Stateful<Div>> = rows
                .into_iter()
                .enumerate()
                .map(|(ix, r)| self.card(ix, r, cx))
                .collect();
            div()
                .id("library-list")
                .flex_1()
                .min_h_0()
                .overflow_y_scroll()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(theme::px_space(tk::Space::S))
                        .p(theme::px_space(tk::Space::S))
                        .children(cards),
                )
                .into_any_element()
        } else {
            let text = match (self.tab, self.loading) {
                (Tab::Workflows, true) => "Looking for workflows\u{2026}",
                (Tab::Workflows, false) if self.flows.is_empty() => {
                    "No workflows yet. Graphs you open or save appear here."
                }
                (Tab::Projects, _) if self.projects.is_empty() => {
                    "No projects yet. Add a folder: a workflow saved in a project writes its outputs to the project's outputs folder."
                }
                (Tab::Templates, _) if self.templates.is_empty() => "No templates are installed.",
                _ => "Nothing matches the search and the tag.",
            };
            div()
                .flex_1()
                .child(message(Icon::Graph, text, tk::ColorRole::Faint))
                .into_any_element()
        };
        let footer = self.selected.clone().map(|p| self.footer(&p, cx));
        div()
            .track_focus(&self.focus)
            .size_full()
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::Surface))
            .type_role(tk::TypeRole::Ui)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .child(header)
            .child(body)
            .children(footer)
    }
}
