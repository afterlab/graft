//! Drawing the Workflows panel: the search, the list in dense rows, each row's menu and the header's actions.

use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::*;
use graft_tokens as tk;

use super::panel::{Group, Line, Pick, WorkflowsPanel};
use crate::actions;
use crate::chrome::icon_button;
use crate::icons::Icon;
use crate::popup::{self, Item};
use crate::rows;
use crate::widgets::message;

impl WorkflowsPanel {
    /// The region header's buttons while this panel shows.
    pub fn header_actions(panel: &Entity<Self>) -> Vec<AnyElement> {
        let (adder, panel) = (panel.clone(), panel.clone());
        vec![
            icon_button("workflows-open", Icon::FolderOpen, false, true)
                .tooltip(|window, cx| Tooltip::new("Open a workflow file…").build(window, cx))
                .on_click(|_, window, cx| {
                    window.dispatch_action(Box::new(actions::OpenDocument), cx)
                })
                .into_any_element(),
            icon_button("workflows-add-project", Icon::Plus, false, true)
                .aria_label("Add a project folder")
                .tooltip(|window, cx| {
                    let text = "Add a project folder\u{2026}\nA workflow saved in it writes its outputs to the folder's outputs.";
                    popup::tooltip(text, window, cx)
                })
                .on_click(move |_, _, cx| adder.update(cx, |panel, cx| panel.add_project(cx)))
                .into_any_element(),
            icon_button("workflows-refresh", Icon::Repeat, false, true)
                .tooltip(|window, cx| Tooltip::new("Refresh the list").build(window, cx))
                .on_click(move |_, _, cx| panel.update(cx, |panel, cx| panel.reload(cx)))
                .into_any_element(),
        ]
    }

    fn line(&self, ix: usize, line: Line, cx: &mut Context<Self>) -> AnyElement {
        let (pick, title, about) = match line {
            Line::Heading(group) => return Self::heading(ix, group, cx),
            Line::Entry { pick, title, about } => (pick, title, SharedString::from(about)),
        };
        let glyph = match pick {
            Pick::Template(_) => Icon::Star,
            Pick::Workflow(_) => Icon::Tree,
        };
        let (left, right) = (pick.clone(), pick.clone());
        rows::row(("workflow", ix), self.selected.as_ref() == Some(&pick))
            .child(rows::glyph(glyph))
            .child(rows::name(title))
            .tooltip(move |window, cx| popup::tooltip(about.clone(), window, cx))
            .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                window.focus(&this.focus, cx);
                this.select(left.clone(), cx);
                // One click looks at the workflow in the preview tab (a setting), a second one keeps it.
                match e.click_count() {
                    1 => this.open(&left, true, window, cx),
                    2 => this.open(&left, false, window, cx),
                    _ => {}
                }
            }))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                    this.select(right.clone(), cx);
                    popup::open(this.menu(&right, cx), e.position, window, cx);
                }),
            )
            .into_any_element()
    }

    /// A group's heading: a press folds it, a right click on a project's has its folders.
    fn heading(ix: usize, group: Group, cx: &mut Context<Self>) -> AnyElement {
        let root = group.project.clone();
        let row = rows::fold_heading(
            ("workflow-group", ix),
            group.title.clone(),
            group.open,
            group.count,
        )
        .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
            window.focus(&this.focus, cx);
            this.fold(&group, cx);
        }));
        let Some(root) = root else {
            return row.into_any_element();
        };
        let about = SharedString::from(format!(
            "{}\nWorkflows saved here write to its outputs folder.",
            root.display()
        ));
        row.tooltip(move |window, cx| popup::tooltip(about.clone(), window, cx))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |_, e: &MouseDownEvent, window, cx| {
                    let outputs = root.join(graft_core::project::OUTPUTS);
                    let show = |label: &'static str, dir: std::path::PathBuf| {
                        let there = dir.is_dir();
                        Item::new(label, move |_, cx| cx.open_with_system(&dir)).enabled(there)
                    };
                    let items = vec![
                        show("Show Project Folder", root.clone()),
                        show("Show Outputs Folder", outputs),
                    ];
                    popup::open(items, e.position, window, cx);
                }),
            )
            .into_any_element()
    }

    /// A row's right-click menu.
    fn menu(&self, pick: &Pick, cx: &mut Context<Self>) -> Vec<Item> {
        let me = cx.entity();
        let (open, opened) = (me.clone(), pick.clone());
        let mut items = vec![Item::new(
            match pick {
                Pick::Template(_) => "New Workflow from Template",
                Pick::Workflow(_) => "Open",
            },
            move |window, cx| open.update(cx, |panel, cx| panel.open(&opened, false, window, cx)),
        )];
        if let Pick::Workflow(path) = pick {
            let (path, copied) = (path.clone(), path.display().to_string());
            items.push(Item::new("Show in Folder", move |_, cx| {
                me.update(cx, |panel, cx| panel.reveal(&path, cx))
            }));
            items.push(Item::new("Copy Path", move |_, cx| {
                cx.write_to_clipboard(ClipboardItem::new_string(copied.clone()))
            }));
        }
        items
    }
}

impl Render for WorkflowsPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let search = self.search_state(window, cx);
        let count = self.lines().len();
        let list = if count == 0 {
            let text = if self.loading {
                "Looking for workflows\u{2026}"
            } else {
                "No workflow matches the search."
            };
            div()
                .flex_1()
                .child(message(Icon::Search, text, tk::ColorRole::Muted))
                .into_any_element()
        } else {
            uniform_list(
                "workflows-list",
                count,
                cx.processor(|this, range: std::ops::Range<usize>, _, cx| {
                    let first = range.start;
                    this.lines()
                        .into_iter()
                        .skip(first)
                        .take(range.len())
                        .enumerate()
                        .map(|(i, line)| this.line(first + i, line, cx))
                        .collect::<Vec<_>>()
                }),
            )
            .track_scroll(&self.scroll)
            .flex_1()
            .min_h_0()
            .w_full()
            .into_any_element()
        };
        rows::body(&self.focus)
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                match e.keystroke.key.as_str() {
                    "up" => this.step(-1, cx),
                    "down" => this.step(1, cx),
                    "enter" => {
                        if let Some(pick) = this.selected.clone() {
                            this.open(&pick, false, window, cx);
                        }
                    }
                    _ => return,
                }
                cx.stop_propagation();
            }))
            .child(rows::search(&search))
            .child(list)
    }
}
