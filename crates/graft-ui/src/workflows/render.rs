//! Drawing the Workflows panel: the search, the tree in dense rows, the menus and the header's buttons.

use gpui_kit::component::Sizable;
use gpui_kit::component::input::{Enter, Escape, Input};
use gpui_kit::*;
use graft_tokens as tk;
use std::path::{Path, PathBuf};

use super::folds;
use super::panel::{Line, Pick, WorkflowsPanel, open_file};
use super::scan::Root;
use crate::actions;
use crate::chrome::icon_button;
use crate::icons::Icon;
use crate::popup::{self, Item};
use crate::rows;
use crate::theme::{self, StyledExt};
use crate::widgets::message;

/// The payload of a file or folder being dragged.
#[derive(Clone)]
struct FileDrag(PathBuf);

/// The name at the pointer; it is drawn from the row's corner, so it has to know where the row was taken.
struct FileGhost(String, Point<Pixels>);

impl Render for FileGhost {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let label = div()
            .px(theme::px_space(tk::Space::S))
            .h(rows::height())
            .flex()
            .items_center()
            .rounded(theme::px_radius(tk::Radius::Small))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .child(self.0.clone());
        div().pl(self.1.x + rows::inset()).pt(self.1.y).child(label)
    }
}

impl WorkflowsPanel {
    /// The region header's buttons while this panel shows.
    pub fn header_actions(panel: &Entity<Self>) -> Vec<AnyElement> {
        let adder = panel.clone();
        vec![
            icon_button("workflows-new", Icon::Plus, false, true)
                .aria_label("New workflow or folder, open a folder")
                .tooltip(|window, cx| {
                    popup::tooltip("New workflow or folder, open a folder", window, cx)
                })
                .on_click(move |e, window, cx| {
                    let dir = adder.read(cx).here(cx);
                    popup::open(top_items(&adder, dir.as_deref()), e.position(), window, cx);
                })
                .into_any_element(),
        ]
    }

    fn line(&self, ix: usize, line: Line, cx: &mut Context<Self>) -> AnyElement {
        let marked = line.pick().is_some() && line.pick() == self.selected;
        match line {
            Line::Recent { count, open } => {
                let mut row = rows::fold_heading(("workflow-row", ix), "Recent", open, count);
                if marked {
                    row = row.bg(theme::hsla(tk::selection_wash()));
                }
                row.aria_selected(marked)
                    .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                        window.focus(&this.focus, cx);
                        this.select(Pick::Recents, cx);
                        this.fold(folds::RECENT, !open, cx);
                    }))
                    .into_any_element()
            }
            Line::Words(words) => {
                let words = div()
                    .h(rows::height())
                    .flex()
                    .items_center()
                    .px(rows::inset())
                    .child(rows::name(words).text_color(theme::color(tk::ColorRole::Muted)));
                rows::inside(1, words).into_any_element()
            }
            Line::Root { root, count, open } => {
                let (path, menu_root) = (root.path.clone(), root.clone());
                let mut row =
                    rows::fold_heading(("workflow-row", ix), root.name.clone(), open, count);
                if marked {
                    row = row.bg(theme::hsla(tk::selection_wash()));
                }
                let about = SharedString::from(match root.project {
                    true => format!(
                        "{}\nIts workflows save into its outputs folder.",
                        path.display()
                    ),
                    false => path.display().to_string(),
                });
                let row = row
                    .tooltip(move |window, cx| popup::tooltip(about.clone(), window, cx))
                    .on_mouse_down(
                        MouseButton::Right,
                        cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                            cx.stop_propagation();
                            this.select(Pick::Tree(menu_root.path.clone()), cx);
                            popup::open(
                                root_menu(&cx.entity(), &menu_root),
                                e.position,
                                window,
                                cx,
                            );
                        }),
                    );
                let row = row.aria_selected(marked);
                self.folder_row(row, 0, path, open, cx)
            }
            Line::Folder {
                path,
                name,
                depth,
                open,
            } => {
                let glyph = if open {
                    Icon::CaretDown
                } else {
                    Icon::CaretRight
                };
                let row = self.entry_row(ix, &path, name, glyph, marked, cx);
                self.folder_row(row, depth, path, open, cx)
            }
            Line::File {
                pick,
                name,
                depth,
                note,
            } => {
                let path = pick.path().to_path_buf();
                let tip = SharedString::from(path.display().to_string());
                let into = path.parent().map(Path::to_path_buf).unwrap_or_default();
                let mut row = match &pick {
                    Pick::Tree(_) => self.entry_row(ix, &path, name, Icon::Workflow, marked, cx),
                    Pick::Recent(_) | Pick::Recents => {
                        let (path, pick) = (path.clone(), pick.clone());
                        rows::row(("workflow-row", ix), marked)
                            .child(rows::glyph(Icon::Workflow))
                            .child(rows::name(name))
                            .on_mouse_down(
                                MouseButton::Right,
                                cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                                    cx.stop_propagation();
                                    this.select(pick.clone(), cx);
                                    let me = cx.entity();
                                    let items = [open_item(&path), template_item(&path)]
                                        .into_iter()
                                        .chain(place_items(&me, &path));
                                    popup::open(items.collect(), e.position, window, cx);
                                }),
                            )
                    }
                };
                // A long folder gives way to the name.
                if let Some(note) = note {
                    let note = rows::name(note)
                        .flex_shrink(2.0)
                        .text_right()
                        .type_role(tk::TypeRole::UiSmall);
                    row = row.child(note.text_color(theme::color(tk::ColorRole::Muted)));
                }
                if matches!(pick, Pick::Tree(_)) {
                    row = self.drop_target(row, into, cx);
                }
                let row = rows::tree_item(row, depth, None)
                    .aria_selected(marked)
                    .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
                    .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                        window.focus(&this.focus, cx);
                        this.select(pick.clone(), cx);
                        // One click looks at the workflow in the preview tab (a setting), a second one keeps it.
                        if e.click_count() <= 2 {
                            open_file(pick.path(), e.click_count() == 1, window, cx);
                        }
                    }));
                rows::inside(depth, row).into_any_element()
            }
        }
    }

    /// A file or folder in the tree: its name or the name field, its menu, and dragging it.
    #[allow(clippy::too_many_arguments)]
    fn entry_row(
        &self,
        ix: usize,
        path: &Path,
        name: String,
        glyph: Icon,
        marked: bool,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let row = rows::row(("workflow-row", ix), marked).child(rows::glyph(glyph));
        if let Some(rename) = self.rename.as_ref().filter(|r| r.path == path) {
            let field = div()
                .id("workflow-rename")
                .flex_1()
                .min_w_0()
                .occlude()
                .capture_action(cx.listener(|this, _: &Enter, window, cx| {
                    this.finish_rename(true, true, window, cx);
                    cx.stop_propagation();
                }))
                .capture_action(cx.listener(|this, _: &Escape, window, cx| {
                    this.finish_rename(false, true, window, cx);
                    cx.stop_propagation();
                }))
                .on_mouse_down_out(
                    cx.listener(|this, _, window, cx| this.finish_rename(true, true, window, cx)),
                )
                .child(Input::new(&rename.input).xsmall().aria_label("Name"));
            return row.child(field);
        }
        let (menu_path, ghost) = (path.to_path_buf(), name.clone());
        row.child(rows::name(name))
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |this, e: &MouseDownEvent, window, cx| {
                    cx.stop_propagation();
                    this.select(Pick::Tree(menu_path.clone()), cx);
                    popup::open(entry_menu(&cx.entity(), &menu_path), e.position, window, cx);
                }),
            )
            .on_drag(FileDrag(path.to_path_buf()), move |_, at, _, cx| {
                cx.new(|_| FileGhost(ghost.clone(), at))
            })
    }

    /// What every folder row does: a press opens or closes it, and things are dropped into it.
    fn folder_row(
        &self,
        row: Stateful<Div>,
        depth: usize,
        path: PathBuf,
        open: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let dir = path.clone();
        let row = rows::tree_item(row, depth, Some(open));
        let row = self.drop_target(row, path, cx).on_click(cx.listener(
            move |this, _: &ClickEvent, window, cx| {
                window.focus(&this.focus, cx);
                this.select(Pick::Tree(dir.clone()), cx);
                this.fold(&folds::dir(&dir), !open, cx);
            },
        ));
        rows::inside(depth, row).into_any_element()
    }

    fn drop_target(
        &self,
        row: Stateful<Div>,
        dir: PathBuf,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        row.drag_over::<FileDrag>(|s, _, _, _| s.bg(theme::hsla(tk::selection_wash())))
            .on_drop(cx.listener(move |this, drag: &FileDrag, _, cx| {
                cx.stop_propagation();
                this.drop_into(&dir, &drag.0, cx);
            }))
    }
}

type Run = fn(&mut WorkflowsPanel, &Path, &mut Window, &mut Context<WorkflowsPanel>);

/// A menu row that does `run` with `path`.
fn item(me: &Entity<WorkflowsPanel>, path: &Path, label: &str, run: Run) -> Item {
    let (me, path) = (me.clone(), path.to_path_buf());
    Item::new(label.to_owned(), move |window, cx| {
        me.update(cx, |this, cx| run(this, &path, window, cx))
    })
}

fn open_item(path: &Path) -> Item {
    let path = path.to_path_buf();
    Item::new("Open", move |window, cx| {
        open_file(&path, false, window, cx)
    })
}

fn template_item(path: &Path) -> Item {
    let path = path.to_path_buf();
    Item::new("Save as Template\u{2026}", move |window, cx| {
        let path = path.clone();
        window.dispatch_action(Box::new(actions::SaveFileAsTemplate { path }), cx)
    })
}

fn new_items(me: &Entity<WorkflowsPanel>, dir: &Path) -> Vec<Item> {
    vec![
        item(me, dir, "New Workflow", |this, dir, window, cx| {
            this.new_workflow(dir, window, cx)
        }),
        item(me, dir, "New Folder", |this, dir, window, cx| {
            this.new_folder(dir, window, cx)
        }),
    ]
}

fn place_items(me: &Entity<WorkflowsPanel>, path: &Path) -> Vec<Item> {
    vec![
        item(me, path, "Show in Folder", |this, path, _, cx| {
            this.reveal(path, cx)
        }),
        item(me, path, "Copy Path", |_, path, _, cx| {
            cx.write_to_clipboard(ClipboardItem::new_string(path.display().to_string()))
        }),
    ]
}

/// The right-click menu of a file or folder in the tree.
fn entry_menu(me: &Entity<WorkflowsPanel>, path: &Path) -> Vec<Item> {
    let folder = path.is_dir();
    let mut items = if folder {
        new_items(me, path)
    } else {
        vec![open_item(path)]
    };
    items.push(Item::separator());
    items.push(
        item(me, path, "Rename\u{2026}", |this, path, window, cx| {
            this.start_rename(path.into(), window, cx)
        })
        .keys("F2"),
    );
    if !folder {
        items.push(item(me, path, "Duplicate", |this, path, _, cx| {
            this.duplicate(path, cx)
        }));
        items.push(template_item(path));
    }
    items.push(
        item(me, path, "Move to Trash", |this, path, _, cx| {
            this.trash(path.into(), cx)
        })
        .keys("Del"),
    );
    items.push(Item::separator());
    items.extend(place_items(me, path));
    items
}

/// The right-click menu of a folder at the top of the tree.
fn root_menu(me: &Entity<WorkflowsPanel>, root: &Root) -> Vec<Item> {
    let path = &root.path;
    let mut items = new_items(me, path);
    items.push(Item::separator());
    items.extend(place_items(me, path));
    items.push(Item::separator());
    let outputs: Run = match root.project {
        true => |this, dir, _, cx| this.keep_outputs(dir, false, cx),
        false => |this, dir, _, cx| this.keep_outputs(dir, true, cx),
    };
    items.push(item(me, path, "Keep Outputs in This Folder", outputs).checked(root.project));
    if !root.own {
        items.push(item(me, path, "Remove from Sidebar", |this, dir, _, cx| {
            this.forget_folder(dir, cx)
        }));
    }
    items
}

impl Render for WorkflowsPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let search = self.search_state(window, cx);
        let count = self.lines().len();
        let list = if count == 0 && !self.query.trim().is_empty() {
            let text = if self.looking() {
                "Looking for workflows\u{2026}"
            } else {
                "No workflow matches the search."
            };
            div()
                .flex_1()
                .child(message(Icon::Search, text, tk::ColorRole::Muted))
                .into_any_element()
        } else {
            let list = uniform_list(
                "workflows-list",
                count,
                cx.processor(|this, range: std::ops::Range<usize>, _, cx| {
                    let lines = this.lines().into_iter().enumerate();
                    let shown = lines.skip(range.start).take(range.len());
                    shown
                        .map(|(ix, line)| this.line(ix, line, cx))
                        .collect::<Vec<_>>()
                }),
            )
            .track_scroll(&self.scroll)
            .size_full();
            rows::tree("workflows-tree", "Workflows")
                .flex_1()
                .min_h_0()
                .w_full()
                .child(list)
                .into_any_element()
        };
        rows::body(&self.focus)
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                // The name field and the search have their own keys.
                let key = e.keystroke.key.as_str();
                let ours = this.focus.is_focused(window) || matches!(key, "up" | "down" | "enter");
                if ours
                    && this.rename.is_none()
                    && !e.keystroke.modifiers.modified()
                    && this.key(key, window, cx)
                {
                    cx.stop_propagation();
                }
            }))
            // The room under the rows is the workflows folder's.
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|this, e: &MouseDownEvent, window, cx| {
                    let items = top_items(&cx.entity(), this.own(cx).as_deref());
                    popup::open(items, e.position, window, cx);
                }),
            )
            .child(rows::search(&search))
            .child(list)
    }
}
/// The menu of the header and of the room under the rows: what is made goes into `dir`.
fn top_items(panel: &Entity<WorkflowsPanel>, dir: Option<&Path>) -> Vec<Item> {
    let mut items = dir.map(|dir| new_items(panel, dir)).unwrap_or_default();
    if !items.is_empty() {
        items.push(Item::separator());
    }
    items.push(Item::new("Open Folder\u{2026}", |window, cx| {
        window.dispatch_action(Box::new(actions::OpenFolder), cx)
    }));
    let panel = panel.clone();
    items.push(Item::new("Refresh", move |_, cx| {
        panel.update(cx, |panel, cx| panel.reload(cx))
    }));
    items
}
