//! The button under the box that names the model, and the picker that opens from it: the models of this PC, the ones to
//! download, the user's own Claude Agent and Codex, "Choose a file…", with a search field. Mouse and keyboard.

use gpui_kit::component::Sizable as _;
use gpui_kit::component::input::{Enter, Escape, Input, MoveDown, MoveUp};
use gpui_kit::component::skeleton::Skeleton;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_assistant::models::Fit;
use graft_tokens as tk;

use super::hub::{Dl, Hub, Problem};
use super::list::{self, Item, Known, Pick, Section};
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
pub(in crate::assistant) fn model_button(panel: &AssistantPanel, cx: &mut Cx) -> AnyElement {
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
            model.title.clone(),
            format!("Model: {}. Change it", model.title),
        ),
        Some(Err(_)) => (
            "No model yet".to_owned(),
            "No model yet. Choose one".to_owned(),
        ),
    };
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
        .children(open.then(|| picker(panel, cx)))
        .into_any_element()
}

/// "This model cannot see pictures." and the way out: another model.
pub(in crate::assistant) fn switch_model(
    panel: &AssistantPanel,
    cx: &mut Cx,
) -> Option<AnyElement> {
    let hub = panel.hub.clone();
    let button = transcript::words("assistant-switch-model", "Switch model").on_click(
        move |_, window, cx| {
            cx.stop_propagation();
            hub.update(cx, |hub, cx| hub.open_picker(window, cx));
        },
    );
    let _ = cx;
    Some(button.into_any_element())
}

// ---- the picker ------------------------------------------------------------------------------------------------------

fn picker(panel: &AssistantPanel, cx: &mut Cx) -> AnyElement {
    let hub = panel.hub.clone();
    let now = current(panel);
    let state = hub.read(cx);
    let Some(open) = state.picker.as_ref() else {
        return div().into_any_element();
    };
    let (search, at) = (open.search.clone(), open.at);
    let query = state.query(cx);
    let body = match &state.pc {
        None => skeleton().into_any_element(),
        Some(pc) => {
            let known = Known {
                pc,
                current: now.as_deref(),
                found: &state.found,
                here: &state.here,
                programs: state.programs(),
            };
            let items = list::items(&known, &query);
            rows(
                &hub,
                state,
                &items,
                at,
                pc.card.as_ref().map(|c| c.name.clone()),
                cx,
            )
        }
    };
    let (up, down, enter, escape) = (hub.clone(), hub.clone(), hub.clone(), hub.clone());
    let (now_up, now_down, now_enter) = (now.clone(), now.clone(), now);
    let said = state.said.clone();
    let choose = hub.clone();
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
        .capture_action(move |_: &MoveUp, _, cx| {
            up.update(cx, |h, cx| h.step_at(-1, now_up.as_deref(), cx));
            cx.stop_propagation();
        })
        .capture_action(move |_: &MoveDown, _, cx| {
            down.update(cx, |h, cx| h.step_at(1, now_down.as_deref(), cx));
            cx.stop_propagation();
        })
        .capture_action(move |_: &Enter, _, cx| {
            enter.update(cx, |h, cx| h.take_at(now_enter.as_deref(), cx));
            cx.stop_propagation();
        })
        .capture_action(move |_: &Escape, window, cx| {
            escape.update(cx, |h, cx| h.close_picker(cx));
            window.focus_next(cx);
            cx.stop_propagation();
        })
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .on_scroll(|_, _, cx| cx.stop_propagation())
        .child(
            div()
                .p(theme::px_space(tk::Space::S))
                .child(Input::new(&search).small()),
        )
        .child(
            div()
                .id("assistant-picker-list")
                .flex_1()
                .min_h_0()
                .max_h(theme::px_size(tk::Size::ChatPickerMax))
                .overflow_y_scroll()
                .pb(theme::px_space(tk::Space::Xs))
                .child(body),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xs))
                .p(theme::px_space(tk::Space::S))
                .border_t_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .children(said.map(|text| {
                    div()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Error))
                        .child(text)
                }))
                .child(
                    transcript::words("assistant-choose-file", "Choose a file…").on_click(
                        move |_, _, cx| {
                            choose.update(cx, |h, cx| h.choose_file(cx));
                        },
                    ),
                ),
        );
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

fn rows(
    hub: &Entity<Hub>,
    state: &Hub,
    items: &[Item],
    at: usize,
    card: Option<String>,
    cx: &App,
) -> AnyElement {
    if items.is_empty() {
        return div()
            .p(theme::px_space(tk::Space::M))
            .type_role(tk::TypeRole::UiSmall)
            .text_color(theme::color(tk::ColorRole::Muted))
            .child("No model matches")
            .into_any_element();
    }
    let mut out = div().flex().flex_col();
    let mut section = None;
    for (ix, item) in items.iter().enumerate() {
        if section != Some(item.section) {
            section = Some(item.section);
            out = out.child(heading(item.section));
        }
        out = out.child(row(hub, state, item, ix, ix == at, card.as_deref(), cx));
    }
    out.into_any_element()
}

fn heading(section: Section) -> Div {
    div()
        .px(theme::px_space(tk::Space::M))
        .pt(theme::px_space(tk::Space::M))
        .pb(theme::px_space(tk::Space::Xxs))
        .type_role(tk::TypeRole::UiSmallStrong)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child(section.title())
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
    match (&dl, item.section) {
        (Dl::Running { .. } | Dl::Starting, _) => {
            actions = actions
                .child(button("pick-pause", Icon::Pause, "Pause").on_click(act(Hub::pause)))
                .child(button("pick-cancel", Icon::Close, "Cancel").on_click(act(Hub::cancel)));
        }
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
        (Dl::Idle, Section::ToDownload) => {
            let fits = !matches!(item.fit, Some(Fit::No));
            if fits {
                actions = actions.child(
                    transcript::words(("pick-download", ix), "Download")
                        .on_click(act(Hub::download)),
                );
            }
        }
        (Dl::Idle, Section::OnThisPc) if id.is_some() => {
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
            actions = actions.child(button("pick-remove", Icon::Trash, "Remove").on_click(ask));
        }
        _ => {}
    }
    // Line 2: what it is good at. Line 3: size and fit, or how far the download is.
    let size = (item.size > 0).then(|| words::size(item.size));
    let fit = item.fit.map(|f| words::fit(f, card));
    let fit_ink = match item.fit {
        Some(Fit::Slow) => tk::ColorRole::Warn,
        Some(Fit::No) => tk::ColorRole::Faint,
        _ => tk::ColorRole::Muted,
    };
    let meta = match &dl {
        Dl::Running { done, total, rate } => {
            Some((words::progress(*done, *total, *rate), tk::ColorRole::Muted))
        }
        Dl::Starting => Some(("Starting".to_owned(), tk::ColorRole::Muted)),
        Dl::Waiting => Some((
            "Waits for the download before it".to_owned(),
            tk::ColorRole::Muted,
        )),
        Dl::Paused { done, total } => Some((words::paused(*done, *total), tk::ColorRole::Muted)),
        Dl::Failed(why) => Some((why.clone(), tk::ColorRole::Error)),
        Dl::Idle => {
            let parts: Vec<String> = size.into_iter().chain(fit.clone()).collect();
            (!parts.is_empty()).then(|| (parts.join(" · "), fit_ink))
        }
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
    let pick = item.pick.clone();
    let choose = hub.clone();
    let title = item.title.clone();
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
                .child(div().min_w_0().truncate().child(title.clone()))
                .children(
                    item.recommended
                        .then(|| chip("Recommended", tk::ColorRole::Accent)),
                ),
        )
        .child(small(item.about.clone(), tk::ColorRole::Muted))
        .children(meta.map(|(text, ink)| small(text, ink)))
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
        .children(item.notice.clone().map(|n| small(n, tk::ColorRole::Faint)))
        .children(
            item.download
                .clone()
                .map(|d| small(format!("Needs a download of {d}"), tk::ColorRole::Faint)),
        );
    if asking {
        body = body.child(removal(hub, state, item, ix, cx));
    }
    let on_pc = item.section != Section::ToDownload;
    let clickable = on_pc && !asking;
    div()
        .id(("assistant-pick", ix))
        .role(Role::ListItem)
        .aria_label(match &fit {
            Some(f) => format!("{}, {}", item.title, f),
            None => item.title.clone(),
        })
        .w_full()
        .flex()
        .items_start()
        .gap(theme::px_space(tk::Space::S))
        .px(theme::px_space(tk::Space::M))
        .py(theme::px_space(tk::Space::S))
        .bg(if selected {
            theme::hsla(tk::selection_wash())
        } else {
            transparent_black()
        })
        .when(clickable, |r| {
            r.cursor_pointer()
                .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
        })
        .child(div().pt(theme::px_space(tk::Space::Xxs)).child(lead))
        .child(body)
        .child(actions)
        .on_click(move |_, _, cx| {
            if clickable {
                choose.update(cx, |h, cx| h.pick(&pick, cx));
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
