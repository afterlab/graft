//! The button under the box that names the model, and the picker that opens from it (`list`), with a search field.
//! Mouse and keyboard: arrows, pages, Home and End move the highlight, Enter takes the row, Delete asks to remove a
//! model.

use gpui_kit::component::Sizable as _;
use gpui_kit::component::input::{
    Delete, Enter, Escape, Input, MoveDown, MoveEnd, MoveHome, MoveLeft, MovePageDown, MovePageUp,
    MoveRight, MoveUp,
};
use gpui_kit::component::skeleton::Skeleton;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::models::Fit;
use graft_tokens as tk;

use super::hub::{Dl, Go, Hub, Problem};
use super::list::{self, Item, Pick, Section};
use super::words;
use crate::assistant::panel::AssistantPanel;
use crate::assistant::transcript;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt as _};
use crate::widgets::{chip, progress_bar};

type Cx<'a> = Context<'a, AssistantPanel>;

/// `Picked::id` of the model that answers now.
fn current(panel: &AssistantPanel) -> Option<String> {
    match &panel.model {
        Some(Ok(model)) => Some(model.id.clone()),
        _ => None,
    }
}

/// The model's name under the box; a press opens the picker.
pub(in crate::assistant) fn model_button(
    panel: &AssistantPanel,
    window: &Window,
    cx: &mut Cx,
) -> AnyElement {
    let hub = panel.hub.clone();
    let (name, label) = match &panel.model {
        None => {
            return Skeleton::new()
                .w(theme::px_size(tk::Size::ChatDetailLabel))
                .h(theme::px_size(tk::Size::IconSmall))
                .rounded(theme::px_radius(tk::Radius::Small))
                .into_any_element();
        }
        Some(Ok(model)) => (
            list::short(&model.title).to_owned(),
            match model.agent {
                Some(agent) => format!(
                    "Model: {}. Messages go to {}. Change it",
                    model.title,
                    agent.company()
                ),
                None => format!("Model: {}, on this PC. Change it", model.title),
            },
        ),
        Some(Err(_)) => match hub.read(cx).loading(cx) {
            Some(percent) => (
                format!("Downloading {percent} %"),
                format!("A model is downloading, {percent} %. Show it"),
            ),
            None => (
                "Choose a model".to_owned(),
                "No model yet. Choose one".to_owned(),
            ),
        },
    };
    // Its messages leave this PC.
    let leaves = matches!(&panel.model, Some(Ok(model)) if model.agent.is_some());
    let tip: SharedString = label.clone().into();
    let open = hub.read(cx).picker.is_some();
    let toggle = hub.clone();
    let button = div()
        .id("assistant-model")
        .role(Role::Button)
        .aria_label(label)
        .tab_index(0)
        .min_w_0()
        .h(theme::px_size(tk::Size::ChatAction))
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::Xxs))
        .px(theme::px_space(tk::Space::Xs))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(transparent_black())
        .cursor_pointer()
        .hover(|s| s.bg(theme::color(tk::ColorRole::Field)))
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Muted))
        .when(!open, |b| {
            b.tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
        })
        .when(leaves, |b| {
            b.child(icon(
                Icon::OpenExternal,
                tk::Size::IconSmall,
                tk::ColorRole::Muted,
            ))
        })
        .child(div().min_w_0().truncate().child(name))
        .child(icon(
            if open { Icon::CaretUp } else { Icon::CaretDown },
            tk::Size::IconSmall,
            tk::ColorRole::Muted,
        ))
        .on_click(move |_, window, cx| {
            cx.stop_propagation();
            toggle.update(cx, |hub, cx| match hub.picker.is_some() {
                true => hub.close_picker(cx),
                false => hub.open_picker(window, cx),
            });
        });
    div()
        .relative()
        .min_w_0()
        .child(button)
        .children(open.then(|| picker(panel, window, cx)))
        .into_any_element()
}

/// The way out where the model cannot see the pictures in the box: one that is ready and can, else the picker.
pub(in crate::assistant) fn switch_model(
    panel: &AssistantPanel,
    cx: &mut Cx,
) -> Option<AnyElement> {
    let hub = panel.hub.clone();
    let ready = hub.read(cx).known(None).and_then(|k| list::seeing(&k));
    let button = match ready {
        Some((choice, title)) => transcript::words("assistant-use-seeing", format!("Use {title}"))
            .on_click(move |_, _, cx| {
                cx.stop_propagation();
                hub.update(cx, |hub, cx| hub.use_choice(choice.clone(), cx));
            }),
        None => transcript::words("assistant-switch-model", "Choose another").on_click(
            move |_, window, cx| {
                cx.stop_propagation();
                hub.update(cx, |hub, cx| hub.open_picker(window, cx));
            },
        ),
    };
    Some(button.into_any_element())
}

// ---- the picker ------------------------------------------------------------------------------------------------------

fn picker(panel: &AssistantPanel, window: &Window, cx: &mut Cx) -> AnyElement {
    let hub = panel.hub.clone();
    let now = current(panel);
    let state = hub.read(cx);
    let Some(open) = state.picker.as_ref() else {
        return div().into_any_element();
    };
    let (search, at, scroll) = (open.search.clone(), open.at, open.scroll.clone());
    let query = state.query(cx);
    let body = match &state.pc {
        None => vec![skeleton().into_any_element()],
        Some(pc) => {
            let items = state.items(now.as_deref(), cx);
            let card = pc.card.as_ref().map(|c| c.name.clone());
            rows(&hub, state, &items, at, card, cx)
        }
    };
    let said = state.said.clone();
    // In a low window the list gets what is left of it.
    let most = theme::px_size(tk::Size::ChatPickerMax)
        .min(window.viewport_size().height * tk::chat::PICKER_SHARE);
    let go = |to: Go| {
        let (hub, now) = (hub.clone(), now.clone());
        move |cx: &mut App| {
            hub.update(cx, |h, cx| h.go(to, now.as_deref(), cx));
            cx.stop_propagation();
        }
    };
    let (up, down) = (go(Go::Up), go(Go::Down));
    let (page_up, page_down) = (go(Go::PageUp), go(Go::PageDown));
    let (first, last) = (go(Go::First), go(Go::Last));
    // Home, End and Delete belong to the words in the search field, when there are some.
    let typed = !query.is_empty();
    let (turning, turned) = (hub.clone(), now.clone());
    let turn = move |open: bool, cx: &mut App| {
        if turning.update(cx, |h, cx| h.turn(open, turned.as_deref(), cx)) {
            cx.stop_propagation();
        }
    };
    let turn = std::rc::Rc::new(turn);
    let (enter, delete, escape) = (hub.clone(), hub.clone(), hub.clone());
    let (now_enter, now_delete) = (now.clone(), now);
    // The keyboard goes back to the box.
    let (leave, chosen) = (cx.entity(), cx.entity());
    let panel_box = div()
        .id("assistant-picker")
        .role(Role::ListBox)
        .aria_label("Models")
        .occlude()
        .w(theme::px_size(tk::Size::ChatPicker))
        .max_w(relative(1.0))
        .flex()
        .flex_col()
        .rounded(theme::px_radius(tk::Radius::Large))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .bg(theme::color(tk::ColorRole::SurfaceRaised))
        .elevation(tk::Elevation::Popup)
        .type_role(tk::TypeRole::Ui)
        .text_color(theme::color(tk::ColorRole::Foreground))
        .capture_action(move |_: &MoveUp, _, cx| up(cx))
        .capture_action(move |_: &MoveDown, _, cx| down(cx))
        .capture_action(move |_: &MovePageUp, _, cx| page_up(cx))
        .capture_action(move |_: &MovePageDown, _, cx| page_down(cx))
        .when(!typed, |b| {
            let left = turn.clone();
            let b = b
                .capture_action(move |_: &MoveRight, _, cx| turn(true, cx))
                .capture_action(move |_: &MoveLeft, _, cx| left(false, cx));
            b.capture_action(move |_: &MoveHome, _, cx| first(cx))
                .capture_action(move |_: &MoveEnd, _, cx| last(cx))
                .capture_action(move |_: &Delete, _, cx| {
                    delete.update(cx, |h, cx| h.ask_remove_at(now_delete.as_deref(), cx));
                    cx.stop_propagation();
                })
        })
        .capture_action(move |_: &Enter, window, cx| {
            cx.stop_propagation();
            let closed = enter.update(cx, |h, cx| {
                h.take_at(now_enter.as_deref(), cx);
                h.picker.is_none()
            });
            if closed {
                chosen.update(cx, |p, cx| p.focus_box(window, cx));
            }
        })
        .capture_action(move |_: &Escape, window, cx| {
            cx.stop_propagation();
            // First the question whether to remove a model, then the picker.
            let asked = escape.update(cx, |h, cx| {
                cx.notify();
                h.confirm.take().is_some()
            });
            if !asked {
                escape.update(cx, |h, cx| h.close_picker(cx));
                leave.update(cx, |p, cx| p.focus_box(window, cx));
            }
        })
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .on_scroll(|_, _, cx| cx.stop_propagation())
        .child(
            div()
                .p(theme::px_space(tk::Space::S))
                .child(Input::new(&search).small()),
        )
        .child(
            // Its rows are its own (they download, pause and ask); it scrolls like every other list.
            div()
                .relative()
                .flex_1()
                .min_h_0()
                .flex()
                .flex_col()
                .child(
                    div()
                        .id("assistant-picker-list")
                        .flex_1()
                        .min_h_0()
                        .max_h(most)
                        .overflow_y_scroll()
                        .track_scroll(&scroll)
                        .flex()
                        .flex_col()
                        .pb(theme::px_space(tk::Space::Xs))
                        .children(body),
                )
                .child(crate::pick_list::scrollbar(&scroll)),
        )
        .children(said.map(|text| {
            div()
                .p(theme::px_space(tk::Space::S))
                .border_t_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Error))
                .child(text)
        }));
    // Above the button, its bottom left corner on the button's top left.
    div()
        .absolute()
        .left_0()
        .top_0()
        .child(
            deferred(
                anchored()
                    .anchor(Anchor::BottomLeft)
                    .snap_to_window_with_margin(theme::px_space(tk::Space::S))
                    .child(div().pb(theme::px_space(tk::Space::Xs)).child(panel_box)),
            )
            .with_priority(9),
        )
        .into_any_element()
}

fn skeleton() -> Div {
    let bone = |share: f32, high: tk::Size| {
        Skeleton::new()
            .w(relative(share))
            .h(theme::px_size(high))
            .rounded(theme::px_radius(tk::Radius::Small))
    };
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::M))
        .p(theme::px_space(tk::Space::M))
        .children((0..3).map(|_| {
            div()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xs))
                .child(bone(0.5, tk::Size::IconSmall))
                .child(bone(0.9, tk::Size::IconSmall))
        }))
}

/// Each heading and each row is a child of its own: `list::place` counts them.
fn rows(
    hub: &Entity<Hub>,
    state: &Hub,
    items: &[Item],
    at: usize,
    card: Option<String>,
    cx: &App,
) -> Vec<AnyElement> {
    if items.is_empty() {
        let none = div()
            .p(theme::px_space(tk::Space::M))
            .type_role(tk::TypeRole::UiSmall)
            .text_color(theme::color(tk::ColorRole::Muted))
            .child("No model matches");
        return vec![none.into_any_element()];
    }
    let folds = items.iter().any(|i| i.pick == Pick::Fold);
    let mut out = Vec::new();
    let mut section = None;
    for (ix, item) in items.iter().enumerate() {
        if section != Some(item.section) {
            section = Some(item.section);
            let title = item.section.title();
            out.extend(title.map(|t| heading(t).into_any_element()));
        }
        let row = row(hub, state, item, ix, ix == at, card.as_deref(), cx);
        out.push(
            match item.section == Section::NotHere && item.pick != Pick::Fold && folds {
                true => under_fold(row).into_any_element(),
                false => row,
            },
        );
    }
    out
}

/// A model behind the fold, under the words of its line, with a guide down from the caret.
fn under_fold(row: AnyElement) -> Div {
    let caret = theme::px_size(tk::Size::ChatIcon);
    let start = theme::px_space(tk::Space::Xs) + theme::px_space(tk::Space::S);
    div()
        .relative()
        .flex_none()
        .pl(caret + theme::px_space(tk::Space::S))
        .child(
            div()
                .absolute()
                .top_0()
                .bottom_0()
                .left(start + caret / 2.0)
                .border_l_1()
                .border_color(theme::color(tk::ColorRole::Border)),
        )
        .child(row)
}

fn heading(title: &'static str) -> Div {
    div()
        .flex_none()
        .px(theme::px_space(tk::Space::M))
        .pt(theme::px_space(tk::Space::S))
        .pb(theme::px_space(tk::Space::Xxs))
        .type_role(tk::TypeRole::UiSmallStrong)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child(title)
}

/// A row, inset from the edges: the highlight is a rounded shape in the list, not a bar across it.
fn frame(hub: &Entity<Hub>, ix: usize, selected: bool) -> Stateful<Div> {
    let hub = hub.clone();
    div()
        .id(("assistant-pick", ix))
        .role(Role::ListItem)
        .flex_none()
        .mx(theme::px_space(tk::Space::Xs))
        .px(theme::px_space(tk::Space::S))
        .py(theme::px_space(tk::Space::Xs))
        .flex()
        .items_start()
        .gap(theme::px_space(tk::Space::S))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .when(selected, |r| r.bg(theme::hsla(tk::selection_wash())))
        // One highlight for the pointer and the keyboard. Only a pointer that moves takes it: rows that scroll under
        // a still one do not.
        .on_mouse_move(move |_, _, cx| hub.update(cx, |h, cx| h.point_at(ix, cx)))
}

/// A row that is no model: the fold, the file, where the programs are explained.
fn plain_row(hub: &Entity<Hub>, state: &Hub, item: &Item, ix: usize, selected: bool) -> AnyElement {
    let glyph = match item.pick {
        Pick::Fold if state.picker.as_ref().is_some_and(|p| p.open) => Icon::CaretDown,
        Pick::Fold => Icon::CaretRight,
        Pick::OwnFile => Icon::FolderOpen,
        _ => Icon::OpenExternal,
    };
    let ink = match item.pick {
        Pick::Fold => tk::ColorRole::Muted,
        _ => tk::ColorRole::Foreground,
    };
    let (choose, take) = (hub.clone(), item.clone());
    frame(hub, ix, selected)
        .when(item.pick == Pick::OwnFile, |r| {
            r.mt(theme::px_space(tk::Space::Xs))
        })
        .items_center()
        .aria_label(item.title.clone())
        .cursor_pointer()
        .when(item.pick == Pick::Fold, |r| {
            r.aria_expanded(state.picker.as_ref().is_some_and(|p| p.open))
        })
        .child(icon(glyph, tk::Size::ChatIcon, tk::ColorRole::Muted))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .text_color(theme::color(ink))
                        .child(item.title.clone()),
                )
                .when(!item.about.is_empty(), |b| {
                    b.child(small(item.about.clone(), tk::ColorRole::Muted).truncate())
                }),
        )
        .on_click(move |_, _, cx| choose.update(cx, |h, cx| h.pick(&take, cx)))
        .into_any_element()
}

fn small(text: impl Into<SharedString>, ink: tk::ColorRole) -> Div {
    div()
        .min_w_0()
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(ink))
        .child(text.into())
}

fn row(
    hub: &Entity<Hub>,
    state: &Hub,
    item: &Item,
    ix: usize,
    selected: bool,
    card: Option<&str>,
    cx: &App,
) -> AnyElement {
    if item.pick.choice().is_none() {
        return plain_row(hub, state, item, ix, selected);
    }
    let id = match &item.pick {
        Pick::Listed(id) => Some(id.clone()),
        _ => None,
    };
    let dl = id.as_deref().map_or(Dl::Idle, |id| state.dl(id, cx));
    let asking = id.is_some() && state.confirm.as_deref() == id.as_deref();
    let button = |name: &'static str, glyph: Icon, label: &'static str| {
        transcript::press((name, ix), glyph, label)
    };
    let act = |f: fn(&mut Hub, &str, &mut Context<Hub>)| {
        let (hub, id) = (hub.clone(), id.clone().unwrap_or_default());
        move |_: &ClickEvent, _: &mut Window, cx: &mut App| {
            cx.stop_propagation();
            hub.update(cx, |h, cx| f(h, &id, cx));
        }
    };
    let mut actions = div()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::Xxs));
    // Where its files are, whatever group it stands in.
    let away = id.is_some() && !item.here;
    match (&dl, away) {
        (Dl::Running { .. } | Dl::Starting, _) => {
            actions = actions
                .child(button("pick-pause", Icon::Pause, "Pause").on_click(act(Hub::pause)))
                .child(button("pick-cancel", Icon::Close, "Cancel").on_click(act(Hub::cancel)));
        }
        (Dl::Stopping, _) => {}
        (Dl::Waiting, _) => {
            actions = actions
                .child(button("pick-cancel", Icon::Close, "Cancel").on_click(act(Hub::cancel)));
        }
        (Dl::Paused { .. }, _) => {
            actions = actions
                .child(button("pick-resume", Icon::Play, "Resume").on_click(act(Hub::download)))
                .child(button("pick-cancel", Icon::Close, "Cancel").on_click(act(Hub::cancel)));
        }
        (Dl::Failed(_), _) => {
            let no_room = matches!(
                id.as_deref().and_then(|i| state.problems.get(i)),
                Some(Problem::NoRoom { .. })
            );
            if no_room {
                let folder = |_: &ClickEvent, _: &mut Window, cx: &mut App| {
                    cx.stop_propagation();
                    if let Some(view) = crate::models::downloads::get_view() {
                        view.update(cx, |get, cx| get.change_target(cx));
                    }
                };
                actions = actions.child(
                    transcript::words(("pick-folder", ix), "Change folder").on_click(folder),
                );
            }
            actions = actions
                .child(transcript::words(("pick-retry", ix), "Retry").on_click(act(Hub::download)));
        }
        (Dl::Idle, true) if item.runs() => {
            actions = actions.child(
                button("pick-download", Icon::Download, "Download").on_click(act(Hub::download)),
            );
        }
        // On the row of the highlight only: a list of bins says nothing.
        (Dl::Idle, false) if id.is_some() && !asking => {
            let ask = {
                let (hub, id) = (hub.clone(), id.clone().unwrap_or_default());
                move |_: &ClickEvent, _: &mut Window, cx: &mut App| {
                    cx.stop_propagation();
                    hub.update(cx, |h, cx| {
                        h.confirm = Some(id.clone());
                        cx.notify();
                    });
                }
            };
            let bin = button("pick-remove", Icon::Trash, "Delete").on_click(ask);
            actions = actions.child(bin.when(!selected, |b| b.invisible()));
        }
        _ => {}
    }
    // Line 2: whether it runs well here and what it is good at, or how far the download is.
    let size = (item.size > 0).then(|| words::size(item.size));
    let fit = item.fit.map(|f| words::fit(f, card));
    let fit_ink = match item.fit {
        Some(Fit::Slow) => tk::ColorRole::Warn,
        _ => tk::ColorRole::Muted,
    };
    let meta = match &dl {
        Dl::Running { done, total, rate } => {
            Some((words::progress(*done, *total, *rate), tk::ColorRole::Muted))
        }
        Dl::Starting => Some(("Starting".to_owned(), tk::ColorRole::Muted)),
        Dl::Stopping => Some(("Stopping".to_owned(), tk::ColorRole::Muted)),
        Dl::Waiting => Some((
            "Waits for the download before it".to_owned(),
            tk::ColorRole::Muted,
        )),
        Dl::Paused { done, total } => Some((words::paused(*done, *total), tk::ColorRole::Muted)),
        Dl::Failed(why) => Some((why.clone(), tk::ColorRole::Error)),
        Dl::Idle => None,
    };
    let program = matches!(item.pick, Pick::Program(_));
    let second = match meta {
        Some((text, ink)) => small(text, ink),
        // Whole: where the messages go is never cut off.
        None if program => small(item.about.clone(), tk::ColorRole::Muted),
        None => small("", tk::ColorRole::Muted)
            .flex()
            .overflow_hidden()
            .whitespace_nowrap()
            .children(fit.clone().map(|f| {
                div().flex_none().text_color(theme::color(fit_ink)).child(
                    match item.about.is_empty() {
                        true => f,
                        false => format!("{f} · "),
                    },
                )
            }))
            .child(div().min_w_0().truncate().child(item.about.clone())),
    };
    let bar = match &dl {
        Dl::Running { done, total, .. } | Dl::Paused { done, total } => Some((
            *done as f32 / (*total).max(1) as f32,
            matches!(dl, Dl::Paused { .. }),
        )),
        _ => None,
    };
    let lead = if item.current {
        icon(Icon::Check, tk::Size::ChatIcon, tk::ColorRole::Accent)
    } else {
        icon(Icon::Check, tk::Size::ChatIcon, tk::ColorRole::Canvas).invisible()
    };
    let (choose, take) = (hub.clone(), item.clone());
    let title = item.title.clone();
    // Signed out, as its last answer said: the vendor's command, to copy.
    let sign_in = match &item.pick {
        Pick::Program(agent) if state.signed_in.get(agent) == Some(&false) => {
            Some(agent.sign_in().command)
        }
        _ => None,
    };
    let mut body = div()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xxs))
        .child(
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .child(div().min_w_0().child(title.clone()))
                .children(
                    item.recommended
                        .then(|| chip("Recommended", tk::ColorRole::Accent)),
                ),
        )
        .child(second)
        .children(bar.map(|(fraction, paused)| {
            let ink = if paused {
                tk::ColorRole::Faint
            } else {
                tk::ColorRole::Accent
            };
            div()
                .w_full()
                .py(theme::px_space(tk::Space::Xxs))
                .child(progress_bar(fraction, ink))
        }))
        .children(
            (item.download.clone()).map(|d| small(format!("Downloads {d}"), tk::ColorRole::Muted)),
        )
        .children(sign_in.map(|command| {
            let copied = command.to_string();
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .child(small("Sign in with", tk::ColorRole::Muted))
                .child(
                    div()
                        .type_role(tk::TypeRole::Value)
                        .child(command.to_string()),
                )
                .child(
                    button("pick-copy-command", Icon::Copy, "Copy the command").on_click(
                        move |_, _, cx| {
                            cx.stop_propagation();
                            cx.write_to_clipboard(ClipboardItem::new_string(copied.clone()));
                        },
                    ),
                )
        }));
    if asking {
        body = body.child(removal(hub, state, item, ix, cx));
    }
    let runs = item.runs();
    // One that is not here is downloaded with its button, never by a press beside it.
    let clickable = runs && !asking && !away && matches!(dl, Dl::Idle);
    let mut spoken = vec![item.title.clone()];
    spoken.extend(fit);
    if item.current {
        spoken.push("in use".into());
    }
    if away {
        spoken.push(format!("to download, {}", words::size(item.size)));
    }
    let tip: SharedString = match &item.notice {
        Some(notice) => notice.clone().into(),
        None => item.about.clone().into(),
    };
    frame(hub, ix, selected)
        .aria_label(spoken.join(", "))
        .when(clickable, |r| r.cursor_pointer())
        .when(!runs, |r| r.opacity(tk::DIM_OPACITY))
        .when(!asking, |r| {
            r.tooltip(move |window, cx| Tooltip::new(tip.clone()).build(window, cx))
        })
        .child(div().pt(theme::px_space(tk::Space::Xxs)).child(lead))
        .child(body)
        .child(
            div()
                .flex_none()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .children(
                    size.filter(|_| matches!(dl, Dl::Idle))
                        .map(|s| small(s, tk::ColorRole::Muted)),
                )
                .child(actions),
        )
        .on_click(move |_, _, cx| {
            if clickable {
                choose.update(cx, |h, cx| h.pick(&take, cx));
            }
        })
        .into_any_element()
}

/// "Move … to the trash?" inside the row; the model in use is unloaded first, by the same button.
fn removal(hub: &Entity<Hub>, state: &Hub, item: &Item, ix: usize, cx: &App) -> Div {
    let Pick::Listed(id) = &item.pick else {
        return div();
    };
    let _ = (state, cx);
    let (yes, no) = (hub.clone(), hub.clone());
    let id = id.clone();
    let (say, yes_label) = list::removal(item);
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xs))
        .pt(theme::px_space(tk::Space::Xs))
        .child(small(say, tk::ColorRole::Foreground))
        .child(
            div()
                .flex()
                .flex_wrap()
                .gap(theme::px_space(tk::Space::Xs))
                .child(
                    transcript::words(("pick-trash-yes", ix), yes_label).on_click(
                        move |_, _, cx| {
                            cx.stop_propagation();
                            yes.update(cx, |h, cx| h.remove(&id, cx));
                        },
                    ),
                )
                .child(transcript::words(("pick-trash-no", ix), "Cancel").on_click(
                    move |_, _, cx| {
                        cx.stop_propagation();
                        no.update(cx, |h, cx| {
                            h.confirm = None;
                            cx.notify();
                        });
                    },
                )),
        )
}
