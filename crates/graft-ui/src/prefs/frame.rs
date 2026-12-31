//! How the Preferences window is drawn: the search and the list of pages at the left, one page (or what the search found
//! on all of them) at the right, and a bar at the bottom while something waits for a restart.

use gpui_kit::component::input::Input;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::rc::Rc;

use super::rows::{Click, Section, button};
use super::{Page, PrefsEvent, PrefsWindow};
use crate::actions::{self, ctx};
use crate::dialog::{self, Ask};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{self, ButtonKind};

impl PrefsWindow {
    /// What the search finds, by page; the pages without a match are left out.
    pub(super) fn found(&self, cx: &Context<Self>) -> Vec<(Page, Section)> {
        let query = self.query(cx);
        let on_page = |page: Page| {
            let (mut rows, mut action) = (Vec::new(), None);
            for section in self.sections(page, cx) {
                let place = format!("{} {}", page.title(), section.title);
                let named = section.action.as_ref().is_some_and(|(label, ..)| super::rows::has_words(&format!("{place} {label}"), &query));
                let before = rows.len();
                rows.extend(section.rows.into_iter().filter(|r| r.matches(&query, &place)));
                if named || rows.len() > before {
                    action = action.or(section.action);
                }
            }
            (!rows.is_empty() || action.is_some()).then(|| (page, Section { action, ..super::rows::section(page.title(), rows) }))
        };
        Page::LIST.into_iter().filter_map(on_page).collect()
    }

    fn search_field(&self) -> Input {
        Input::new(&self.search).prefix(icon(Icon::Search, tk::Size::Icon, tk::ColorRole::Muted)).cleanable(true).aria_label("Search settings")
    }

    fn page_list(&self, narrow: bool, hits: &[(Page, usize)], searching: bool, window: &Window, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let focused = self.list.is_focused(window) && window.last_input_was_keyboard();
        let item = |page: Page, cx: &mut Context<Self>| {
            let on = page == self.page && !searching;
            let count = hits.iter().find(|(p, _)| *p == page).map(|(_, n)| *n);
            let ink = if on { tk::ColorRole::Foreground } else { tk::ColorRole::Muted };
            div()
                .id(page.title())
                .debug_selector(move || format!("prefs-{page:?}"))
                .role(Role::Tab)
                .aria_label(page.title())
                .aria_selected(on)
                .when(on, |d| d.aria_active_descendant())
                .h(theme::px_size(tk::Size::ListRow))
                .flex_none()
                .px(theme::px_space(tk::Space::S))
                .flex()
                .items_center()
                .when(narrow, |d| d.justify_center())
                .gap(theme::px_space(tk::Space::S))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .border_1()
                .border_color(if on && focused { theme::color(tk::ColorRole::AccentHover) } else { transparent_black() })
                .when(on, |d| d.bg(theme::hsla(tk::selection_wash())))
                .when(!on, |d| d.hover(|s| s.bg(theme::hsla(tk::surface(1, tk::State::Hover)))))
                .cursor_pointer()
                .child(icon(page.icon(), tk::Size::Icon, ink))
                .when(!narrow, |d| {
                    d.child(div().flex_1().min_w_0().overflow_hidden().text_ellipsis().whitespace_nowrap().child(page.title()))
                        .children(count.map(|n| div().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(n.to_string())))
                })
                .when(narrow, |d| d.tooltip(move |window, cx| Tooltip::new(page.title()).build(window, cx)))
                .on_click(cx.listener(move |this, _, window, cx| this.show_page(page, window, cx)))
        };
        let items: Vec<_> = Page::LIST.into_iter().map(|p| item(p, cx)).collect();
        let pages = div()
            .id("prefs-pages")
            .role(Role::TabList)
            .aria_label("Pages")
            .aria_orientation(Orientation::Vertical)
            .track_focus(&self.list)
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, window, cx| {
                let at = Page::LIST.iter().position(|p| *p == this.page).unwrap_or(0);
                let to = match e.keystroke.key.as_str() {
                    "up" => at.saturating_sub(1),
                    "down" => (at + 1).min(Page::LIST.len() - 1),
                    "home" => 0,
                    "end" => Page::LIST.len() - 1,
                    _ => return,
                };
                this.show_page(Page::LIST[to], window, cx);
                cx.stop_propagation();
            }))
            .size_full()
            .overflow_y_scroll()
            .track_scroll(&self.list_scroll)
            .flex()
            .flex_col()
            .children(items);
        // A low window: the bar says that there are more pages.
        div().relative().flex_1().min_h_0().vertical_scrollbar(&self.list_scroll).child(pages)
    }

    fn sidebar(&self, narrow: bool, hits: &[(Page, usize)], searching: bool, window: &Window, cx: &mut Context<Self>) -> Div {
        let file = self.user_file.is_some().then(|| {
            div()
                .id("prefs-open-config")
                .role(Role::Button)
                .aria_label("Open settings file")
                .tab_index(0)
                .h(theme::px_size(tk::Size::ListRow))
                .flex_none()
                .px(theme::px_space(tk::Space::S))
                .flex()
                .items_center()
                .when(narrow, |d| d.justify_center())
                .gap(theme::px_space(tk::Space::S))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .border_1()
                .border_color(transparent_black())
                .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::AccentHover)))
                .text_color(theme::color(tk::ColorRole::Muted))
                .hover(|s| s.bg(theme::hsla(tk::surface(1, tk::State::Hover))))
                .cursor_pointer()
                .child(icon(Icon::OpenExternal, tk::Size::Icon, tk::ColorRole::Muted))
                .when(!narrow, |d| d.child("Open settings file"))
                .tooltip(|window, cx| Tooltip::new("Every setting as text, also the few that have no row here").build(window, cx))
                .on_click(cx.listener(|this, _, _, cx| this.open_config(cx)))
        });
        div()
            .w(theme::scaled(if narrow { tk::prefs::SIDEBAR_ICONS } else { tk::prefs::SIDEBAR }))
            .h_full()
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .px(theme::px_space(if narrow { tk::Space::Xs } else { tk::Space::S }))
            .py(theme::px_space(tk::Space::M))
            .bg(theme::color(tk::ColorRole::Surface))
            .border_r_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .when(!narrow, |d| d.child(self.search_field()))
            .child(self.page_list(narrow, hits, searching, window, cx))
            .children(file)
    }

    fn section(&self, section: Section, stacked: bool, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let view = cx.entity();
        let action = section.action.map(|(label, enabled, click)| button(&view, label, label, enabled, click));
        let rows: Vec<_> = section
            .rows
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let focus = self.follow.part(row.id.clone(), cx);
                row.draw(stacked, i == 0, &focus, window, cx).child(self.follow.watch(&focus))
            })
            .collect();
        div()
            .flex_none()
            .w_full()
            .pt(theme::px_space(tk::Space::L))
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .flex()
                    .items_center()
                    .min_h(theme::px_size(tk::Size::Control))
                    .child(
                        div()
                            .id(SharedString::from(format!("heading-{}", section.title)))
                            .role(Role::Heading)
                            .aria_level(2)
                            .aria_label(section.title.clone())
                            .flex_1()
                            .type_role(tk::TypeRole::Title)
                            .child(section.title.clone()),
                    )
                    .children(action),
            )
            .when(!rows.is_empty(), |d| {
                d.child(
                    div()
                        .w_full()
                        .rounded(theme::px_radius(tk::Radius::Large))
                        .border_1()
                        .border_color(theme::color(tk::ColorRole::Border))
                        .bg(theme::color(tk::ColorRole::Surface))
                        .children(rows),
                )
            })
    }

    /// Reset Page…: every row that differs goes back, after a question that names them.
    fn ask_reset_page(&mut self, resets: Vec<(SharedString, Click)>, window: &mut Window, cx: &mut Context<Self>) {
        let names: Vec<&str> = resets.iter().map(|(title, _)| title.as_ref()).collect();
        let ask = Ask::danger(format!("Reset {}?", self.page.title()), "Reset").text(format!("Back to the defaults: {}.", names.join(", ")));
        let view = cx.entity();
        dialog::confirm(ask, window, cx, move |window, cx| {
            view.update(cx, |this, cx| {
                for (_, set) in &resets {
                    set(this, window, cx);
                }
            })
        });
    }

    fn header(&self, title: String, resets: Vec<(SharedString, Click)>, cx: &mut Context<Self>) -> Div {
        let reset: Option<Click> = (!resets.is_empty()).then(|| Rc::new(move |this: &mut Self, window: &mut Window, cx: &mut Context<Self>| this.ask_reset_page(resets.clone(), window, cx)) as Click);
        div()
            .flex_none()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::L))
            .min_h(theme::px_size(tk::Size::Control))
            .child(
                div()
                    .id("prefs-title")
                    .role(Role::Heading)
                    .aria_level(1)
                    .aria_label(title.clone())
                    .flex_1()
                    .min_w_0()
                    .type_role(tk::TypeRole::PageTitle)
                    .child(title),
            )
            .children(reset.map(|click| button(&cx.entity(), "prefs-reset-page", "Reset Page…", true, click)))
    }

    /// What was changed but Python has not read yet, with the button that makes it hold.
    fn restart_bar(&self, cx: &mut Context<Self>) -> Option<Stateful<Div>> {
        let waiting = self.waits_for_restart(cx)?;
        let text = format!("Python still runs with the earlier setting of {waiting}.");
        let restart = widgets::button("prefs-restart", if self.busy { "Restarting…" } else { "Restart Python" }, ButtonKind::Primary, !self.busy);
        Some(
            div()
                .id("prefs-restart-bar")
                .role(Role::Status)
                .aria_label(text.clone())
                .flex_none()
                .mb(theme::px_space(tk::Space::L))
                .px(theme::px_space(tk::Space::L))
                .py(theme::px_space(tk::Space::PanelHeader))
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::M))
                .rounded(theme::px_radius(tk::Radius::Large))
                .border_1()
                .border_color(theme::color(tk::ColorRole::BorderHover))
                .bg(theme::color(tk::ColorRole::SurfaceRaised))
                .child(icon(Icon::Info, tk::Size::Icon, tk::ColorRole::Warn))
                .child(div().flex_1().min_w_0().child(text).children(self.restart_said.clone().map(|s| super::rows::small(s, tk::ColorRole::Warn))))
                .child(restart.when(!self.busy, |b| b.on_click(cx.listener(|this, _, _, cx| this.restart_workers(cx))))),
        )
    }

    fn content(&mut self, width: f32, narrow: bool, found: Option<Vec<(Page, Section)>>, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let inset = if narrow { tk::Space::L } else { tk::Space::Xxl };
        let stacked = width < tk::prefs::STACKED;
        let nothing = found.as_ref().is_some_and(Vec::is_empty);
        let (title, sections) = match found {
            Some(found) => (format!("Results for “{}”", self.search.read(cx).value().trim()), found.into_iter().map(|(_, s)| s).collect()),
            None => (self.page.title().to_owned(), self.sections(self.page, cx)),
        };
        let searching = !self.query(cx).is_empty();
        let resets = match searching {
            true => Vec::new(),
            false => sections.iter().flat_map(|s| &s.rows).filter_map(|r| Some((r.title.clone(), r.resets()?))).collect(),
        };
        if let Some(to) = self.go_to.take()
            && let Some(at) = sections.iter().position(|s| s.title == to)
        {
            self.follow.scroll.scroll_to_top_of_item(at);
        }
        let empty = nothing.then(|| div().pt(theme::px_space(tk::Space::L)).text_color(theme::color(tk::ColorRole::Muted)).child("No setting has these words. Try another, such as “folder”, “color” or “token”."));
        let sections: Vec<Div> = sections.into_iter().map(|s| self.section(s, stacked, window, cx)).collect();
        let scroll = self.follow.scroll.clone();
        div()
            .track_focus(&self.page_focus)
            .flex_1()
            .min_w_0()
            .h_full()
            .flex()
            .flex_col()
            .pt(theme::px_space(tk::Space::Xl))
            .child(
                div()
                    .flex_none()
                    .px(theme::px_space(inset))
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::M))
                    .max_w(theme::scaled(tk::prefs::PAGE_MAX))
                    .when(narrow, |d| d.child(self.search_field()))
                    .child(self.header(title, resets, cx))
                    .children(empty),
            )
            .child(
                div().relative().flex_1().min_h_0().vertical_scrollbar(&scroll).child(
                    div()
                        .id("prefs-page")
                        .size_full()
                        .max_w(theme::scaled(tk::prefs::PAGE_MAX))
                        .overflow_y_scroll()
                        .track_scroll(&scroll)
                        .px(theme::px_space(inset))
                        .pb(theme::px_space(tk::Space::Xl))
                        .flex()
                        .flex_col()
                        .children(sections),
                ),
            )
            .children(self.restart_bar(cx).map(|bar| div().flex_none().px(theme::px_space(inset)).max_w(theme::scaled(tk::prefs::PAGE_MAX)).child(bar)))
    }

    /// The button that had the keyboard is gone (a removed row): it goes to the page, so Tab goes on from there.
    fn keep_keyboard(&self, window: &mut Window, cx: &mut Context<Self>) {
        let (all, page) = (self.focus.clone(), self.page_focus.clone());
        window.defer(cx, move |window, cx| {
            if !all.contains_focused(window, cx) && !dialog::is_open(window, cx) && window.focused(cx).is_some() {
                window.focus(&page, cx);
            }
        });
    }
}

impl Render for PrefsWindow {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.take_asked_variable(window, cx);
        self.keep_keyboard(window, cx);
        let width = theme::logical_width(window) / theme::ui_scale();
        let narrow = width < tk::prefs::NARROW;
        let page_width = width - if narrow { tk::prefs::SIDEBAR_ICONS } else { tk::prefs::SIDEBAR };
        let found = (!self.query(cx).is_empty()).then(|| self.found(cx));
        let hits: Vec<(Page, usize)> = found.iter().flatten().map(|(p, s)| (*p, s.rows.len().max(1))).collect();
        let content = self.content(page_width, narrow, found, window, cx);
        let searching = !self.query(cx).is_empty();
        div()
            .id("prefs-window")
            .role(Role::Group)
            .aria_label("Preferences")
            .key_context(ctx::SHELL)
            .track_focus(&self.focus)
            .capture_key_down(cx.listener(|this, e: &KeyDownEvent, _, cx| this.record_key(e, cx)))
            .on_action(cx.listener(|this, _: &actions::CloseOverlay, window, cx| this.escape(window, cx)))
            .on_action(cx.listener(|this, _: &actions::CloseWorkflow, window, cx| match this.key_recording {
                Some(_) => cx.propagate(),
                None => window.remove_window(),
            }))
            .on_action(cx.listener(|this, a: &actions::ShowPreferences, window, cx| match this.key_recording {
                Some(_) => cx.propagate(),
                None => this.show_page(a.page, window, cx),
            }))
            .on_action(cx.listener(|this, _: &actions::Quit, window, cx| match this.key_recording {
                Some(_) => cx.propagate(),
                // Something typed in a dialog here: it asks first.
                None if dialog::holds_window(window, cx) => {}
                None => cx.emit(PrefsEvent::Quit),
            }))
            .size_full()
            .relative()
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::Background))
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            // Windows: the title bar is ours (the same bar as the main window's).
            .children(cfg!(target_os = "windows").then(|| crate::titlebar::window_title_bar(div().type_role(tk::TypeRole::Title).child("Preferences"))))
            .child(div().flex_1().min_h_0().w_full().flex().child(self.sidebar(narrow, &hits, searching, window, cx)).child(content))
            .children(dialog::layer(window, cx))
    }
}
