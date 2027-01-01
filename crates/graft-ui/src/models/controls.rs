//! The controls the library, the side panel and the picker share: the card and its lines, the maker's tile, chips, and a
//! download with its bar and buttons. Words and states come from [`super::words`]; a press goes to
//! [`super::downloads`], the one way to download. `dev_app --library-controls` shows every one in every state.
//!
//! - [`card`], [`table`] with [`table_row`], [`tile`], [`tag`], [`about_line`] (fits, licence), [`size_line`].
//! - [`download_button`]: Download with its size, or how far that download is, live.
//! - [`download_card`]: one download of the Downloads page. [`download_row`]: the same in the side panel.
//! - [`finished_row`], [`token_note`].

use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{Fit, Preparation, PrepareState};
use graft_tokens as tk;
use graft_types::{LicenseInfo, LicenseTerms, fs_util::size_label};
use std::rc::Rc;

use super::downloads;
pub(crate) use super::library::card::tile;
use super::words::{self, Press};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button, progress_bar, with_icon};

/// A raised card with rounded corners: a model, a download, a table.
pub(crate) fn card() -> Div {
    div()
        .w_full()
        .flex()
        .flex_col()
        .rounded(theme::px_radius(tk::Radius::Large))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .bg(theme::color(tk::ColorRole::Surface))
        .overflow_hidden()
}

/// Lines under each other with a hairline between them; fill it with [`table_row`].
pub(crate) fn table(rows: impl IntoIterator<Item = Div>) -> Div {
    let rows = rows.into_iter().enumerate().map(|(ix, row)| {
        row.when(ix > 0, |r| {
            r.border_t_1()
                .border_color(theme::color(tk::ColorRole::Border))
        })
    });
    card().children(rows)
}

pub(crate) fn table_row() -> Div {
    div()
        .w_full()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::M))
        .px(theme::px_space(tk::Space::M))
        .py(theme::px_space(tk::Space::S))
}

/// The maker's initials on a label colour, for a model without a picture ([`tile`]). No logos.
pub(crate) fn initials(maker: &str, side: f32) -> Div {
    let ink = words::label_of(maker);
    let role = match side >= tk::library::TILE_DOWNLOAD {
        true => tk::TypeRole::Title,
        false => tk::TypeRole::UiSmallStrong,
    };
    div()
        .flex_none()
        .size(theme::scaled(side))
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::px_radius(tk::Radius::Medium))
        .bg(theme::hsla(
            tk::color(ink).with_alpha(tk::library::TILE_FILL),
        ))
        .type_role(role)
        .text_color(theme::color(ink))
        .child(words::initials(maker))
}

/// A quiet word on a card or a page: "fast", "photo", the name of a version.
#[cfg_attr(not(feature = "dev"), allow(dead_code))]
pub(crate) fn tag(text: impl Into<SharedString>) -> Div {
    crate::widgets::chip(text, tk::ColorRole::Muted)
}

pub(crate) fn small(text: impl Into<SharedString>, ink: tk::ColorRole) -> Div {
    div()
        .min_w_0()
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(ink))
        .child(text.into())
}

/// "Fits your card" and what the licence allows, side by side; they wrap in a narrow place.
pub(crate) fn about_line(fit: Option<Fit>, licence: Option<&LicenseInfo>) -> Div {
    let fit = fit.map(|fit| {
        let ink = match fit {
            Fit::Fits => tk::ColorRole::Ok,
            Fit::Slower | Fit::Processor | Fit::NoCard => tk::ColorRole::Warn,
        };
        small(words::fit(fit), ink)
    });
    let licence = licence.map(|l| {
        let ink = match l.terms {
            Some(LicenseTerms::NonCommercial) => tk::ColorRole::Warn,
            _ => tk::ColorRole::Muted,
        };
        small(words::licence_short(l).to_owned(), ink)
    });
    div()
        .flex()
        .flex_wrap()
        .gap_x(theme::px_space(tk::Space::M))
        .children(fit)
        .children(licence)
}

fn value(text: impl Into<SharedString>, ink: tk::ColorRole) -> Div {
    div()
        .flex_none()
        .whitespace_nowrap()
        .type_role(tk::TypeRole::Value)
        .text_color(theme::color(ink))
        .child(text.into())
}

/// "28 GB to download", what an earlier one left counted off, or "Installed". `python`: see [`words::size_and_python`].
pub(crate) fn size_line(left: u64, whole: u64, python: bool) -> Div {
    match (left, whole) {
        (0, _) => value("Installed", tk::ColorRole::Ok),
        (left, whole) if left < whole => value(
            format!(
                "{} of {} left",
                size_label(left),
                words::size_and_python(whole, python)
            ),
            tk::ColorRole::Muted,
        ),
        (left, _) => value(
            format!("{} to download", words::size_and_python(left, python)),
            tk::ColorRole::Muted,
        ),
    }
}

/// The bar of a download; a screen reader reads its percent.
pub(crate) fn bar(p: &Preparation, ink: tk::ColorRole) -> Stateful<Div> {
    measured(&p.title, p.done_bytes, p.total_bytes, ink)
}

fn measured(title: &str, done: u64, total: u64, ink: tk::ColorRole) -> Stateful<Div> {
    progress_bar(words::fraction(done, total), ink)
        .id("bar")
        .role(Role::ProgressIndicator)
        .aria_label(SharedString::from(title.to_owned()))
        .aria_numeric_value(words::percent(done, total) as f64)
        .aria_min_numeric_value(0.0)
        .aria_max_numeric_value(100.0)
}

fn glyph_of(press: &Press) -> Option<Icon> {
    Some(match press {
        Press::Pause => Icon::Pause,
        Press::Resume => Icon::Play,
        Press::Terms(_) => Icon::OpenExternal,
        _ => return None,
    })
}

/// One button of a download, with words.
pub(crate) fn press_button(p: &Preparation, press: Press) -> Stateful<Div> {
    let main = matches!(press, Press::Resume | Press::Token);
    let (kind, ink) = match main {
        true => (ButtonKind::Primary, tk::ColorRole::OnAccent),
        false => (ButtonKind::Secondary, tk::ColorRole::Foreground),
    };
    let label = press.label();
    let b = button(
        SharedString::from(format!("{label}-{}", p.id)),
        label,
        kind,
        true,
    )
    // Which one, for someone who hears only the button.
    .aria_label(SharedString::from(format!("{label}: {}", p.title)));
    let b = match glyph_of(&press) {
        Some(glyph) => with_icon(b, glyph, ink),
        None => b,
    };
    let p = p.clone();
    b.on_click(move |_, window, cx| {
        cx.stop_propagation();
        downloads::press(&p, &press, window, cx)
    })
}

/// The same as an icon, for a narrow place: Pause, Resume, Cancel.
fn press_icon(p: &Preparation, press: Press) -> Stateful<Div> {
    let glyph = match press {
        Press::Pause => Icon::Pause,
        Press::Resume => Icon::Play,
        _ => Icon::Close,
    };
    let label = press.label();
    let p = p.clone();
    tab_stop(crate::chrome::icon_button(
        SharedString::from(format!("{label}-{}", p.id)),
        glyph,
        false,
        true,
    ))
    .aria_label(SharedString::from(format!("{label}: {}", p.title)))
    .tooltip(move |window, cx| Tooltip::new(label).build(window, cx))
    .on_click(move |_, window, cx| {
        cx.stop_propagation();
        downloads::press(&p, &press, window, cx)
    })
}

/// Tab reaches an icon button and shows where the keyboard is.
pub(crate) fn tab_stop(button: Stateful<Div>) -> Stateful<Div> {
    button
        .tab_index(0)
        .border_1()
        .border_color(transparent_black())
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
}

/// Download with its size beside what it is for. While that download goes on: how far it is, its bar and its buttons, in
/// the same place, so nothing has to be looked for elsewhere.
pub(crate) fn download_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    kind: ButtonKind,
    live: Option<&Live>,
    start: impl Fn(&mut Window, &mut App) + 'static,
) -> AnyElement {
    match live {
        Some(live) => live_line(live).into_any_element(),
        None => button(id, label, kind, true)
            .on_click(move |_, window, cx| {
                cx.stop_propagation();
                start(window, cx)
            })
            .into_any_element(),
    }
}

/// A file of a download that goes on, stands still or failed.
#[derive(Clone, Debug)]
pub(crate) struct Live {
    pub download: Preparation,
    pub at: usize,
}

/// How far a download is, in a row that has its name already. One of several files says only how far it is itself: the
/// buttons are on the download.
pub(crate) fn live_line(live: &Live) -> Div {
    let p = &live.download;
    if p.files.len() > 1 || p.python.is_some() {
        let f = &p.files[live.at];
        let (text, ink) = match &f.problem {
            Some(problem) => (problem.message.clone(), tk::ColorRole::Error),
            None => words::file_state(f),
        };
        let runs = f.state == graft_core::PrepareFileState::Downloading;
        return div()
            .w_full()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(small(text, ink))
            .when(runs && f.bytes > 0, |d| {
                d.child(measured(
                    &f.title,
                    f.done_bytes,
                    f.bytes,
                    tk::ColorRole::Accent,
                ))
            });
    }
    let now = words::standing(p);
    let icons = |x: &Press| matches!(x, Press::Pause | Press::Resume | Press::Cancel);
    let (short, long): (Vec<Press>, Vec<Press>) = now.presses.iter().cloned().partition(icons);
    // What went wrong is read whole; else the numbers say more than the state.
    let (text, ink) = match p.state {
        PrepareState::Downloading => (words::sizes(p), tk::ColorRole::Muted),
        PrepareState::Paused if !p.stopping => {
            (format!("Paused, {}", words::sizes(p)), tk::ColorRole::Muted)
        }
        _ => (now.line.clone(), now.ink),
    };
    div()
        .w_full()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xs))
        .child(
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .child(small(text, ink).flex_1())
                .children(short.into_iter().map(|x| press_icon(p, x))),
        )
        .children(now.bar.map(|ink| bar(p, ink)))
        .when(!long.is_empty(), |d| d.child(presses(p, long)))
}

fn presses(p: &Preparation, all: Vec<Press>) -> Div {
    div()
        .flex()
        .flex_wrap()
        .gap(theme::px_space(tk::Space::S))
        .children(all.into_iter().map(|x| press_button(p, x)))
}

/// The files of a download, each with where it stands and its size.
pub(crate) fn files(p: &Preparation) -> Div {
    let rows = p.files.iter().chain(&p.python).map(|f| {
        let (state, ink) = words::file_state(f);
        let size = match f.bytes {
            0 => String::new(),
            bytes => size_label(bytes),
        };
        table_row()
            .child(div().flex_1().min_w_0().truncate().child(f.title.clone()))
            .child(value(state, ink))
            .child(
                value(size, tk::ColorRole::Muted)
                    .w(theme::scaled(tk::library::SIZE_COLUMN))
                    .flex()
                    .justify_end(),
            )
    });
    table(rows).bg(theme::color(tk::ColorRole::Background))
}

/// One download of the Downloads page. `maker` names the tile (the title without one); `then` says what opens after it
/// ("Then opens “…”").
pub(crate) fn download_card(
    p: &Preparation,
    maker: Option<&str>,
    then: Option<SharedString>,
) -> Stateful<Div> {
    let now = words::standing(p);
    // "Then opens" is the better line while nothing else needs saying.
    let calm = p.state == PrepareState::Downloading && !p.files.iter().any(|f| f.note.is_some());
    let (line, ink) = match then.filter(|_| calm) {
        Some(then) => (then, tk::ColorRole::Muted),
        None => (now.line.clone().into(), now.ink),
    };
    let measured = now.bar.is_some();
    let many = p.files.iter().chain(&p.python).count() > 1;
    card()
        .id(SharedString::from(format!("download-{}", p.id)))
        .role(Role::Group)
        .aria_label(SharedString::from(p.title.clone()))
        .gap(theme::px_space(tk::Space::M))
        .p(theme::px_space(tk::Space::L))
        .child(
            div()
                .w_full()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::M))
                .child(tile(
                    p.card.as_deref(),
                    maker.unwrap_or(&p.title),
                    tk::library::TILE_DOWNLOAD,
                ))
                .child(
                    div()
                        .flex_1()
                        .min_w(theme::px_size(tk::Size::PanelMinWidth))
                        .child(
                            div()
                                .truncate()
                                .type_role(tk::TypeRole::Title)
                                .child(p.title.clone()),
                        )
                        .child(small(line, ink)),
                )
                .when(measured, |d| {
                    d.child(value(words::sizes(p), tk::ColorRole::Muted))
                })
                .child(presses(p, now.presses.clone())),
        )
        .children(now.bar.map(|ink| bar(p, ink)))
        .when(many && !p.state.is_over(), |d| d.child(files(p)))
}

/// One download in the side panel.
pub(crate) fn download_row(p: &Preparation, maker: Option<&str>) -> Stateful<Div> {
    let now = words::standing(p);
    let icons = |x: &Press| matches!(x, Press::Pause | Press::Resume | Press::Cancel);
    let (short, long): (Vec<Press>, Vec<Press>) = now.presses.iter().cloned().partition(icons);
    // In a narrow panel a line breaks between two numbers, never inside one.
    let sizes = now.bar.map(|_| {
        let parts = words::size_parts(p).into_iter();
        div()
            .flex()
            .flex_wrap()
            .gap_x(theme::px_space(tk::Space::S))
            .children(parts.map(|t| small(t, tk::ColorRole::Muted).whitespace_nowrap()))
    });
    card()
        .id(SharedString::from(format!("download-{}", p.id)))
        .role(Role::Group)
        .aria_label(SharedString::from(p.title.clone()))
        .gap(theme::px_space(tk::Space::S))
        .p(theme::px_space(tk::Space::M))
        .child(
            div()
                .w_full()
                .flex()
                .items_start()
                .gap(theme::px_space(tk::Space::S))
                .child(tile(
                    p.card.as_deref(),
                    maker.unwrap_or(&p.title),
                    tk::library::TILE_LIST,
                ))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(
                            div()
                                .line_clamp(2)
                                .type_role(tk::TypeRole::Ui)
                                .child(p.title.clone()),
                        )
                        .child(small(now.line.clone(), now.ink))
                        .children(sizes),
                )
                .children(short.into_iter().map(|x| press_icon(p, x))),
        )
        .children(now.bar.map(|ink| bar(p, ink)))
        .when(!long.is_empty(), |d| d.child(presses(p, long)))
}

/// Opens what a finished download is for.
pub(crate) type Open = Rc<dyn Fn(&mut Window, &mut App)>;

/// A line of the list Finished: when it was, its size, and Open where there is something to open.
pub(crate) fn finished_row(p: &Preparation, maker: Option<&str>, open: Option<Open>) -> Div {
    let zone = jiff::tz::TimeZone::system();
    let now = jiff::Timestamp::now().as_millisecond().max(0) as u64;
    let when = match p.state {
        PrepareState::Done => p.ended_ms.map(|ms| words::ended(ms, now, &zone)),
        _ => Some(words::standing(p).line),
    };
    let size = (p.state == PrepareState::Done).then(|| size_label(p.total_bytes));
    table_row()
        .child(tile(
            p.card.as_deref(),
            maker.unwrap_or(&p.title),
            tk::library::TILE_LIST,
        ))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .child(div().child(p.title.clone()))
                .children(when.map(|w| small(w, tk::ColorRole::Muted))),
        )
        .children(size.map(|s| value(s, tk::ColorRole::Muted)))
        .children(open.map(|open| {
            let id = SharedString::from(format!("open-{}", p.id));
            button(id, "Open", ButtonKind::Secondary, true)
                .aria_label(SharedString::from(format!("Open {}", p.title)))
                .on_click(move |_, window, cx| open(window, cx))
        }))
}

/// The way to the Model library: one name and one icon wherever it is offered. `place`: where in it to begin.
pub(crate) fn library_button(
    id: &'static str,
    place: Option<super::library::Place>,
) -> Stateful<Div> {
    let page = crate::pages::PageKind::Models;
    let button = button(id, page.title(), ButtonKind::Secondary, true);
    with_icon(button, page.icon(), tk::ColorRole::Foreground).on_click(move |_, window, cx| {
        let open: Box<dyn Action> = match &place {
            Some(place) => Box::new(crate::actions::OpenModelLibrary {
                place: place.clone(),
            }),
            None => page.action(),
        };
        window.dispatch_action(open, cx)
    })
}

/// Words that lead somewhere, in the accent ink: "Clear list", "Read the licence".
pub(crate) fn link(
    id: impl Into<ElementId>,
    text: impl Into<SharedString>,
    act: impl Fn(&mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    let text: SharedString = text.into();
    let id: ElementId = id.into();
    let selector = id.clone();
    div()
        .id(id)
        .debug_selector(move || selector.to_string())
        .role(Role::Link)
        .aria_label(text.clone())
        .tab_index(0)
        .flex_none()
        .px(theme::px_space(tk::Space::Xxs))
        .rounded(theme::px_radius(tk::Radius::Small))
        .border_1()
        .border_color(transparent_black())
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
        .cursor_pointer()
        .text_color(theme::color(tk::ColorRole::AccentHover))
        .hover(|s| s.underline())
        .child(text)
        .on_click(move |_, window, cx| act(window, cx))
}

/// "Finished" and "Clear list" over the finished ones.
pub(crate) fn finished_heading() -> Div {
    div()
        .w_full()
        .flex()
        .items_center()
        .justify_between()
        .child(
            div()
                .type_role(tk::TypeRole::Ui)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child("Finished"),
        )
        .child(link("downloads-clear", "Clear list", |_, cx| {
            downloads::clear(cx)
        }))
}

/// "Pause all" while something runs, else "Resume all" while something is paused.
pub(crate) fn pause_all(all: &[Preparation]) -> Option<Stateful<Div>> {
    let any = |state| all.iter().any(|p| p.state == state && !p.stopping);
    let (label, glyph, action) = match (any(PrepareState::Downloading), any(PrepareState::Paused)) {
        (true, _) => ("Pause all", Icon::Pause, graft_core::PrepareAction::Pause),
        (_, true) => ("Resume all", Icon::Play, graft_core::PrepareAction::Resume),
        _ => return None,
    };
    let b = button("downloads-all", label, ButtonKind::Secondary, true);
    Some(
        with_icon(b, glyph, tk::ColorRole::Foreground)
            .on_click(move |_, _, cx| downloads::control_all(action, cx)),
    )
}

/// What a gated model asks of the person, with the page; Graft accepts nothing by itself.
pub(crate) fn token_note(title: &str) -> Div {
    div()
        .flex()
        .items_start()
        .gap(theme::px_space(tk::Space::S))
        .child(icon(
            Icon::Lock,
            tk::Size::IconSmall,
            tk::ColorRole::Warn,
        ))
        .child(small(
            format!(
                "{title} needs your own access: accept its terms on Hugging Face, signed in, then add a token of the same account. Graft never accepts terms for you."
            ),
            tk::ColorRole::Warn,
        ))
}
