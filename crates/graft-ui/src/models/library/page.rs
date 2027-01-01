//! The page of a model: its pictures, what to start from, which version, what is downloaded, and what its licence and its
//! source say.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{CardModel, CardVersionInfo, EngineApi as _, Fit, PrepareState};
use graft_tokens as tk;
use graft_types::fs_util::size_label;
use std::{path::PathBuf, sync::Arc};

use super::card::tile;
use super::catalog::{Entry, section};
use super::{LibraryView, Place, try_it};
use crate::gallery::cover::{self, mark};
use crate::gallery::shots::shots;
use crate::icons::{Icon, icon};
use crate::models::controls::{self, link, small, table, table_row, token_note};
use crate::models::{downloads, words};
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button};

/// A part of the page under its heading.
fn part(title: &'static str, body: impl IntoElement) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::S))
        .child(
            div()
                .id(title)
                .role(Role::Heading)
                .aria_level(2)
                .aria_label(title)
                .type_role(tk::TypeRole::Title)
                .child(title),
        )
        .child(body)
}

/// A name and a quiet line under it, taking the room that is left.
fn named(name: impl Into<SharedString>, about: impl Into<SharedString>) -> Div {
    let (name, about): (SharedString, SharedString) = (name.into(), about.into());
    div()
        .flex_1()
        .min_w_0()
        .child(div().child(name))
        .when(!about.is_empty(), |d| {
            d.child(small(about, tk::ColorRole::Muted))
        })
}

/// A link under a sentence: its words begin where the sentence does.
fn under(link: Stateful<Div>) -> Stateful<Div> {
    link.ml(-theme::px_space(tk::Space::Xxs))
}

fn size_of(m: &CardModel) -> Div {
    let (text, ink) = match m.installed.is_some() {
        true => ("Installed".to_owned(), tk::ColorRole::Ok),
        false => (size_label(m.left_bytes), tk::ColorRole::Muted),
    };
    div()
        .flex_none()
        .type_role(tk::TypeRole::Value)
        .text_color(theme::color(ink))
        .child(text)
}

/// The pictures of a model, the largest first: what moves or sounds, else the first of the page.
pub(super) fn pictures(e: &Entry) -> Vec<PathBuf> {
    let Some(art) = e.art else { return Vec::new() };
    let mut all = art.pages.clone();
    let at = match art.loop_clip.is_some() || art.sound.is_some() {
        true => 0,
        false => all.len(),
    };
    all.insert(at, art.cover.clone());
    all
}

/// What Try it of a version, by card and place in its list, would fetch; no plan until it is known.
pub(super) struct Needs {
    of: (SharedString, usize),
    plan: Option<Fetches>,
}

#[derive(Clone, Copy)]
struct Fetches {
    /// The models and Python together.
    whole: u64,
    python: u64,
}

/// "Try it (5 GB to download)": all that comes, Python too. While Python is missing and nobody has measured it yet there is
/// no size, for the models alone would be less than what comes.
fn try_label(plan: Option<Fetches>, python_missing: bool, models: u64) -> String {
    match (plan, python_missing) {
        (Some(plan), _) => format!("Try it ({})", words::to_download(plan.whole)),
        (None, false) => format!("Try it ({})", words::to_download(models)),
        (None, true) => "Try it".to_owned(),
    }
}

/// What the line under it says of Python, which the first run of any model needs once.
fn python_words(plan: Option<Fetches>, python_missing: bool) -> String {
    match plan.map(|p| p.python) {
        Some(0) => String::new(),
        Some(bytes) => format!(" and, this once, Python for Graft ({})", size_label(bytes)),
        None if python_missing => " and, this once, Python for Graft".to_owned(),
        None => String::new(),
    }
}

impl LibraryView {
    fn chosen<'a>(&self, e: &'a Entry) -> (usize, &'a CardVersionInfo) {
        let at = self.version.filter(|at| *at < e.info.versions.len());
        let at = at.unwrap_or(e.info.recommended);
        (at, &e.info.versions[at])
    }

    fn trail(&self, e: &Entry, cx: &mut Context<Self>) -> Div {
        let place = section(&e.info.section);
        let there = cx.entity();
        self.trail_to("Discover", Place::Discover, cx)
            .child("/")
            .child(
                link("library-section", place.name, move |window, cx| {
                    there.update(cx, |this, cx| this.go(Place::Section(place.id), window, cx))
                })
                .text_color(theme::color(tk::ColorRole::Muted)),
            )
    }

    /// Back, and the page a page belongs to.
    pub(super) fn trail_to(&self, name: &'static str, to: Place, cx: &mut Context<Self>) -> Div {
        let me = cx.entity();
        let up = to.clone();
        div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::Xs))
            .text_color(theme::color(tk::ColorRole::Muted))
            .child(
                crate::models::controls::tab_stop(crate::chrome::icon_button(
                    "library-back",
                    Icon::Back,
                    false,
                    true,
                ))
                .aria_label("Back")
                .on_click(cx.listener(move |this, _, window, cx| {
                    if !this.back(window, cx) {
                        this.go(up.clone(), window, cx);
                    }
                })),
            )
            .child(
                link("library-up", name, move |window, cx| {
                    me.update(cx, |this, cx| this.go(to.clone(), window, cx))
                })
                .text_color(theme::color(tk::ColorRole::Muted)),
            )
    }

    pub(super) fn page(
        &mut self,
        e: &Arc<Entry>,
        width: Pixels,
        stacked: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let gap = theme::px_space(tk::Space::Xl);
        let aside = match width < theme::scaled(tk::library::ASIDE_FROM) {
            true => theme::scaled(tk::library::ASIDE_SMALL),
            false => theme::scaled(tk::library::ASIDE),
        };
        let main = match stacked {
            true => width,
            false => width - aside - gap,
        };
        let about = [e.info.maker.clone(), section(&e.info.section).name.into()];
        let about = about
            .into_iter()
            .chain((!e.info.tags.is_empty()).then(|| crate::display::tags(&e.info.tags)));
        let head = div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::L))
            .child(tile(Some(&e.key), &e.info.maker, tk::library::TILE_PAGE))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .id("library-title")
                            .role(Role::Heading)
                            .aria_level(1)
                            .aria_label(SharedString::from(e.info.title.clone()))
                            .type_role(tk::TypeRole::PageTitle)
                            .child(e.info.title.clone()),
                    )
                    .child(
                        div()
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(about.collect::<Vec<_>>().join(" · ")),
                    ),
            );
        self.ask_needs(e, cx);
        let buy = self.buy(e, cx);
        let left = div()
            .w(main)
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(head)
            .when(!e.info.summary.is_empty(), |d| {
                d.child(div().child(e.info.summary.clone()))
            })
            // In a narrow window the press stands above the pictures, not below everything.
            .when(stacked, |d| d.child(buy))
            .children(self.shots(e, main, window, cx))
            .children(self.starts(e, cx))
            .children(self.goes_with(e, cx));
        let right = div()
            .w(if stacked { width } else { aside })
            .flex_none()
            .flex()
            .flex_col()
            .gap(gap)
            .when(!stacked, |d| d.child(self.buy(e, cx)))
            .child(self.versions(e, cx))
            .children(self.files(e))
            .children(self.licence(e))
            .children(self.source(e));
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .pt(theme::px_space(tk::Space::L))
            .child(self.trail(e, cx))
            .child(
                div()
                    .flex()
                    .when(stacked, |d| d.flex_col())
                    .items_start()
                    .gap(gap)
                    .child(left)
                    .child(right),
            )
    }

    fn shots(
        &self,
        e: &Arc<Entry>,
        width: Pixels,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<Div> {
        let art = e.art?;
        let files = pictures(e);
        let covers = files.iter().position(|f| *f == art.cover);
        let named = |f: &PathBuf| match *f == art.cover {
            true => art.alt.clone(),
            false => format!("Another picture made with {}", e.info.title),
        };
        let all: Vec<(PathBuf, SharedString)> =
            files.iter().map(|f| (f.clone(), named(f).into())).collect();
        let radius = theme::px_radius(tk::Radius::Large);
        let mut sound = self.sound(e, true, cx);
        let film = art.loop_clip.clone();
        let places = self.places.clone();
        let (key, stage, drawn) = (e.key.clone(), self.stage.clone(), e.is_drawn());
        let row = shots(&all, width, window, cx, |ix, shot, _, cx| {
            if Some(ix) != covers {
                return shot;
            }
            let inset = theme::px_space(tk::Space::M);
            let play = sound
                .take()
                .map(|sound| cover::player(&key, sound, &places, window, cx));
            shot.child(places.mark(key.clone(), Corners::all(radius)))
                .when(drawn, |d| {
                    d.child(
                        div()
                            .absolute()
                            .top(inset)
                            .right(inset)
                            .child(mark("Storyboard drawing")),
                    )
                })
                .children(play.map(|p| {
                    div()
                        .absolute()
                        .left(inset)
                        .right(inset)
                        .bottom(inset)
                        .child(p)
                }))
                .when_some(film.clone(), |d, film| {
                    let (stage, key) = (stage.clone(), key.clone());
                    d.on_hover(move |over, window, cx| {
                        let scale = window.scale_factor();
                        stage.update(cx, |stage, cx| match over {
                            true => stage.enter(key.clone(), &film, scale, cx),
                            false => stage.leave(&key, cx),
                        });
                    })
                })
        })?;
        let title = (!art.title.is_empty()).then(|| format!("“{}”, made with Graft", art.title));
        Some(
            div()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::S))
                .child(row)
                .children(title.map(|t| small(t, tk::ColorRole::Muted))),
        )
    }

    fn python_missing(&self, cx: &App) -> bool {
        let engine = self.bridge.read(cx).engine();
        engine.is_some_and(|e| e.needs_env_setup())
    }

    /// Whether Python would come with this version: a file without a workflow is downloaded alone.
    pub(super) fn python_with(&self, version: &CardVersionInfo, cx: &App) -> bool {
        version.template.is_some() && self.python_missing(cx)
    }

    /// Asks once what Try it of the chosen version would fetch.
    fn ask_needs(&mut self, e: &Arc<Entry>, cx: &mut Context<Self>) {
        let (at, version) = self.chosen(e);
        let of = (e.key.clone(), at);
        if self.needs.as_ref().is_some_and(|n| n.of == of) {
            return;
        }
        let request = match try_it::Press::of(e, version) {
            Some(try_it::Press::Try) => {
                (e.opens(version)).and_then(|opens| try_it::request(e, version, &opens))
            }
            _ => None,
        };
        self.needs = Some(Needs {
            of: of.clone(),
            plan: None,
        });
        let Some((engine, request)) = self.bridge.read(cx).engine().cloned().zip(request) else {
            return;
        };
        crate::rt::call(
            cx,
            async move { engine.prepare_plan(request).await.ok() },
            move |this, plan, cx| {
                let waits = this.needs.as_mut().filter(|n| n.of == of);
                if let (Some(needs), Some(plan)) = (waits, plan) {
                    needs.plan = Some(Fetches {
                        whole: plan.download_bytes,
                        python: plan.python.map_or(0, |p| p.bytes),
                    });
                    cx.notify();
                }
            },
        );
    }

    /// The one large button, and what it does.
    fn buy(&self, e: &Arc<Entry>, cx: &mut Context<Self>) -> Div {
        let (at, version) = self.chosen(e);
        let opens = e.opens(version);
        let named = opens.as_ref().and_then(try_it::title);
        let press = try_it::Press::of(e, version);
        let size = size_label(version.download_bytes);
        // With Python where that is missing, as the plan of the very same press has it.
        let needs = self.needs.as_ref().filter(|n| n.of == (e.key.clone(), at));
        let plan = needs.and_then(|n| n.plan);
        let label = match press {
            Some(try_it::Press::Open) => "Open".to_owned(),
            Some(try_it::Press::Try) => {
                try_label(plan, self.python_missing(cx), version.download_bytes)
            }
            _ => format!("Download ({size})"),
        };
        let line = match (press, &named) {
            (Some(try_it::Press::Open), Some(name)) => {
                format!("Everything is here. Opens “{name}”, ready to run.")
            }
            (Some(try_it::Press::Try), Some(name)) => {
                let python = python_words(plan, self.python_missing(cx));
                format!("Downloads what is missing{python}, then opens “{name}”.")
            }
            (None, _) => "Installed. No template uses it: choose it in a loader.".to_owned(),
            _ => "No template uses it yet: choose it in a loader when it is here.".to_owned(),
        };
        let body = match self.going(&e.key, cx) {
            Some(p) => {
                let now = words::standing(&p);
                let then = named.filter(|_| p.state == PrepareState::Downloading);
                div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::S))
                    .child(div().child(words::sizes(&p)))
                    .children(now.bar.map(|ink| controls::bar(&p, ink)))
                    .child(match then {
                        Some(name) => small(format!("Then opens “{name}”"), tk::ColorRole::Muted),
                        None => small(now.line.clone(), now.ink),
                    })
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(theme::px_space(tk::Space::S))
                            .children(
                                (now.presses.iter()).map(|x| controls::press_button(&p, x.clone())),
                            ),
                    )
            }
            None => {
                let of = e.clone();
                div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::S))
                    .children(press.map(|_| {
                        button("library-try", label, ButtonKind::Primary, true)
                            .w_full()
                            .h(theme::px_size(tk::Size::ListRow))
                            .on_click(move |_, window, cx| try_it::start(&of, at, window, cx))
                    }))
                    .child(small(line, tk::ColorRole::Muted))
            }
        };
        let missing = match version.missing.is_empty() {
            true => None,
            false => Some(small(
                format!("Choose a file yourself for: {}", version.missing.join(", ")),
                tk::ColorRole::Warn,
            )),
        };
        let gated = version.models.iter().chain(&version.parts);
        let gated = gated
            .into_iter()
            .find(|m| m.needs_token && m.installed.is_none());
        controls::card()
            .p(theme::px_space(tk::Space::M))
            .gap(theme::px_space(tk::Space::S))
            .child(body)
            .children(missing)
            .children(gated.map(|m| token_note(&m.title)))
    }

    /// The versions as they are listed: the one for this machine first, those only an own choice takes last.
    fn order(&self, e: &Entry) -> Vec<usize> {
        let mut all: Vec<usize> = (0..e.info.versions.len()).collect();
        all.sort_by_key(|ix| (*ix != e.info.recommended, e.info.versions[*ix].by_hand));
        all
    }

    /// The versions, one of them chosen: one stop of the Tab key, the arrows go from one to the next.
    fn versions(&mut self, e: &Arc<Entry>, cx: &mut Context<Self>) -> Div {
        let (chosen, _) = self.chosen(e);
        let count = e.info.versions.len();
        let device = self.catalog.device_size();
        let all = self.order(e);
        // One stop of the Tab key: the chosen one.
        let handles = all.iter().map(|ix| {
            let new = || cx.focus_handle();
            let handle = self.version_focus.entry(*ix).or_insert_with(new);
            handle.clone().tab_index(0).tab_stop(*ix == chosen)
        });
        let handles: Vec<FocusHandle> = handles.collect();
        let rows = all.iter().enumerate().map(|(at, &ix)| {
            let v = &e.info.versions[ix];
            let on = ix == chosen;
            let why = match (ix == e.info.recommended, &device, v.fit) {
                (true, Some(size), Fit::Fits) => format!("Recommended for your {size} card"),
                (true, Some(size), Fit::Slower) => {
                    format!("The best for your {size} card, though slower on it")
                }
                (true, _, _) => "Recommended".to_owned(),
                _ if v.why.is_empty() => match v.fit {
                    Fit::Slower => "Slower on your card".to_owned(),
                    _ => String::new(),
                },
                _ => {
                    let mut letters = v.why.chars();
                    let first = letters.next().map(|c| c.to_uppercase().to_string());
                    first.unwrap_or_default() + letters.as_str()
                }
            };
            let said = format!("{}. {why}. {}", v.label, size_label(v.bytes));
            let ink = match on {
                true => tk::ColorRole::Accent,
                false => tk::ColorRole::BorderHover,
            };
            let dot = div()
                .flex_none()
                .size(theme::scaled(tk::library::RADIO))
                .rounded(theme::px_radius(tk::Radius::Full))
                .border_color(theme::color(ink))
                .when(on, |d| d.border(theme::scaled(tk::library::RADIO_LINE)))
                .when(!on, |d| d.border_1());
            let beside = |by: isize| {
                let to = (at as isize + by).clamp(0, count as isize - 1);
                all[to as usize]
            };
            let (before, after) = (beside(-1), beside(1));
            div()
                .id(("library-version", ix))
                .debug_selector(move || format!("version-{ix}"))
                .role(Role::RadioButton)
                .aria_label(SharedString::from(said))
                .aria_toggled(match on {
                    true => accesskit::Toggled::True,
                    false => accesskit::Toggled::False,
                })
                .aria_position_in_set(at + 1)
                .aria_size_of_set(count)
                .track_focus(&handles[at])
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::M))
                .p(theme::px_space(tk::Space::M))
                .rounded(theme::px_radius(tk::Radius::Large))
                .border_1()
                .border_color(theme::color(match on {
                    true => tk::ColorRole::Accent,
                    false => tk::ColorRole::Border,
                }))
                .bg(match on {
                    true => theme::hsla(tk::selection_wash()),
                    false => theme::color(tk::ColorRole::Surface),
                })
                .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Foreground)))
                .cursor_pointer()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.version = Some(ix);
                    cx.notify();
                }))
                .on_key_down(cx.listener(move |this, e: &KeyDownEvent, window, cx| {
                    let to = match e.keystroke.key.as_str() {
                        "down" | "right" => after,
                        "up" | "left" => before,
                        _ => return,
                    };
                    cx.stop_propagation();
                    this.version = Some(to);
                    if let Some(focus) = this.version_focus.get(&to) {
                        window.focus(&focus.clone(), cx);
                    }
                    cx.notify();
                }))
                .child(dot)
                .child(named(v.label.clone(), why))
                .child(
                    div()
                        .flex_none()
                        .type_role(tk::TypeRole::Value)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child(size_label(v.bytes)),
                )
        });
        let title = if count > 1 { "Version" } else { "Size" };
        part(
            title,
            div()
                .id("library-versions")
                .role(Role::RadioGroup)
                .aria_label(title)
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::S))
                .children(rows.collect::<Vec<_>>()),
        )
    }

    fn files(&self, e: &Arc<Entry>) -> Option<Div> {
        let (_, version) = self.chosen(e);
        let own = version.models.iter().map(|m| (m, true));
        let all = own.chain(version.parts.iter().map(|m| (m, false)));
        let rows = all.map(|(m, own)| {
            table_row()
                .child(named(m.title.clone(), self.catalog.role(m, e, own)))
                .child(size_of(m))
        });
        let rows: Vec<Div> = rows.collect();
        (!rows.is_empty()).then(|| part("What is downloaded", table(rows)))
    }

    fn licence(&self, e: &Arc<Entry>) -> Option<Div> {
        let (_, version) = self.chosen(e);
        // That of the chosen version; its parts may say something else.
        let first = version.models.first().and_then(|m| m.license.as_ref());
        let licence = first.or(e.info.license.as_ref())?;
        let sentence = licence.sentence().trim_end_matches('.').to_owned();
        let parts = version.parts.iter().filter(|m| {
            let l = m.license.as_ref();
            l.is_some_and(|l| words::has_limits(l) && l.sentence() != licence.sentence())
        });
        let parts = parts.map(|m| {
            let l = m.license.as_ref().map(|l| l.sentence()).unwrap_or_default();
            small(
                format!("{}: {}.", m.title, l.trim_end_matches('.')),
                tk::ColorRole::Warn,
            )
        });
        let url = licence.url.clone();
        Some(part(
            "Licence",
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap(theme::px_space(tk::Space::Xs))
                .child(div().w_full().child(format!("{sentence}.")))
                .children(parts)
                .children(url.map(|url| {
                    under(link(
                        "library-licence-text",
                        "Read the licence",
                        move |_, cx| cx.open_url(&url),
                    ))
                })),
        ))
    }

    fn source(&self, e: &Arc<Entry>) -> Option<Div> {
        let (_, version) = self.chosen(e);
        let page = version.models.first()?.page.clone()?;
        let place = page.trim_start_matches("https://");
        let text = match place.split_once('/') {
            Some(("huggingface.co", repo)) => {
                let repo: Vec<&str> = repo.split('/').take(2).collect();
                format!("{} on Hugging Face", repo.join("/"))
            }
            Some((site, _)) => site.to_owned(),
            None => place.to_owned(),
        };
        Some(part(
            "Source",
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap(theme::px_space(tk::Space::Xs))
                .child(
                    div()
                        .w_full()
                        .child(format!("{text}. Every file is checked after the download.")),
                )
                .child(under(link(
                    "library-source",
                    "Open the page",
                    move |_, cx| cx.open_url(&page),
                ))),
        ))
    }

    /// The templates that use it.
    fn starts(&self, e: &Arc<Entry>, cx: &mut Context<Self>) -> Option<Div> {
        let (at, version) = self.chosen(e);
        let all = self.catalog.workflows.get(&e.key)?;
        let here = version.download_bytes == 0;
        let label = if here { "Open" } else { "Try it" };
        // The large button opens the shot, or the first of these.
        let rows = all.iter().map(|(name, title)| {
            let (of, name) = (e.clone(), name.clone());
            table_row()
                .child(div().flex_1().min_w_0().child(title.clone()))
                .child(
                    button(
                        SharedString::from(format!("template-{name}")),
                        label,
                        ButtonKind::Secondary,
                        true,
                    )
                    .aria_label(SharedString::from(format!("{label}: {title}")))
                    .on_click(cx.listener(move |_, _, window, cx| {
                        try_it::template(&of, at, name.clone(), window, cx)
                    })),
                )
        });
        Some(part(
            "Start from a template",
            table(rows.collect::<Vec<_>>()),
        ))
    }

    fn goes_with(&self, e: &Arc<Entry>, cx: &mut Context<Self>) -> Option<Div> {
        if e.info.extras.is_empty() {
            return None;
        }
        let rows = e.info.extras.iter().map(|m| {
            let kind = self.catalog.kind_of(m).unwrap_or_default();
            let row = table_row().child(named(m.title.clone(), kind));
            if let Some(live) = downloads::live(&m.plugin, &m.model, cx) {
                return row.child(
                    div()
                        .w(theme::scaled(tk::library::SEARCH_MIN))
                        .child(controls::live_line(&live)),
                );
            }
            let (of, model) = (e.clone(), m.clone());
            row.child(size_of(m)).when(m.installed.is_none(), |r| {
                r.child(
                    button(
                        SharedString::from(format!("add-{}", m.model)),
                        "Add",
                        ButtonKind::Secondary,
                        true,
                    )
                    .aria_label(SharedString::from(format!("Add {}", m.title)))
                    .on_click(move |_, window, cx| try_it::add(&of, &model, window, cx)),
                )
            })
        });
        Some(part("Works well with it", table(rows.collect::<Vec<_>>())))
    }

    /// Files that match a search and are no model of their own.
    pub(super) fn parts(&self, cx: &mut Context<Self>) -> Div {
        let rows = self.catalog.parts(&self.query).into_iter().map(|d| {
            let (plugin, model) = (d.plugin.clone(), d.model.id.clone());
            let kind = crate::display::words(d.model.kind.as_str());
            let row = table_row().child(named(d.model.title.clone(), kind));
            if let Some(live) = downloads::live(&plugin, &model, cx) {
                return row.child(
                    div()
                        .w(theme::scaled(tk::library::SEARCH_MIN))
                        .child(controls::live_line(&live)),
                );
            }
            match d.installed.is_some() {
                true => row.child(small("Installed", tk::ColorRole::Ok)),
                false => row
                    .child(
                        div()
                            .flex_none()
                            .type_role(tk::TypeRole::Value)
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(size_label(d.model.total_bytes())),
                    )
                    .child(
                        button(
                            SharedString::from(format!("part-{model}")),
                            "Download",
                            ButtonKind::Secondary,
                            true,
                        )
                        .aria_label(SharedString::from(format!("Download {}", d.model.title)))
                        .on_click(move |_, window, cx| {
                            downloads::declared(&plugin, &model, window, cx)
                        }),
                    ),
            }
        });
        div()
            .pb(theme::px_space(tk::Space::L))
            .child(table(rows.collect::<Vec<_>>()))
    }
}

/// The icon of a page without a picture, for the empty library.
pub(super) fn sign(glyph: Icon) -> Svg {
    icon(glyph, tk::Size::IconLarge, tk::ColorRole::Muted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;

    #[test]
    fn the_button_names_all_that_comes() {
        let both = Some(Fetches {
            whole: 3_068_000_000,
            python: 936_000_000,
        });
        let models = 2_132_000_000;
        assert_eq!(try_label(both, true, models), "Try it (3.1 GB to download)");
        assert!(python_words(both, true).ends_with("Python for Graft (936.0 MB)"));
        // Not known yet: no size that is too small.
        assert_eq!(try_label(None, true, models), "Try it");
        // Python is here.
        let model = Some(Fetches {
            whole: models,
            python: 0,
        });
        for plan in [model, None] {
            assert_eq!(
                try_label(plan, false, models),
                "Try it (2.1 GB to download)"
            );
            assert_eq!(python_words(plan, false), "");
        }
    }
}
