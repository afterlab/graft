//! What every Preferences page is built from: sections of rows. A row has a name, a plain description and its controls at
//! the right. A change is saved at once: the row says "Saved" for a moment, and offers Reset while it differs from the
//! default. What needs typing (a path, an address, a key) opens a dialog instead (`crate::dialog`).

use gpui_kit::component::{
    Sizable as _,
    button::Button,
    menu::{DropdownMenu as _, PopupMenuItem},
};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::rc::Rc;

use super::PrefsWindow;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{self, ButtonKind, progress_bar};

type Draw = Rc<dyn Fn(&mut Window, &mut App) -> AnyElement>;
pub(super) type Click = Rc<dyn Fn(&mut PrefsWindow, &mut Window, &mut Context<PrefsWindow>)>;

/// An entry of a dropdown: its text, whether it is the one in use, whether it can be chosen.
pub(super) struct Choice {
    pub label: SharedString,
    pub on: bool,
    pub offered: bool,
}

pub(super) fn choice(label: impl Into<SharedString>, on: bool) -> Choice {
    Choice { label: label.into(), on, offered: true }
}

/// What a row's last change said, when it was not simply saved.
pub(super) type Said = (SharedString, tk::ColorRole);

#[derive(Clone)]
pub(super) struct Row {
    view: Entity<PrefsWindow>,
    pub id: SharedString,
    pub title: SharedString,
    about: SharedString,
    words: SharedString,
    notes: Vec<Said>,
    /// What the setting holds, and whether it is a path or an address (in the mono face).
    value: Option<(SharedString, bool)>,
    /// How full something is, 0 to 1.
    full: Option<f32>,
    controls: Vec<Draw>,
    below: Vec<Draw>,
    reset: Option<(bool, Click)>,
    saved: bool,
    mono: bool,
}

impl Row {
    pub fn new(view: Entity<PrefsWindow>, id: impl Into<SharedString>, title: impl Into<SharedString>, about: impl Into<SharedString>) -> Self {
        Self {
            view,
            id: id.into(),
            title: title.into(),
            about: about.into(),
            words: SharedString::default(),
            notes: Vec::new(),
            value: None,
            full: None,
            controls: Vec::new(),
            below: Vec::new(),
            reset: None,
            saved: false,
            mono: false,
        }
    }

    /// Other words the search finds the row by.
    pub fn words(mut self, words: impl Into<SharedString>) -> Self {
        self.words = words.into();
        self
    }

    /// A line under the description.
    pub fn note(mut self, text: impl Into<SharedString>, ink: tk::ColorRole) -> Self {
        self.notes.push((text.into(), ink));
        self
    }

    /// The last change was saved a moment ago.
    pub fn saved(mut self, saved: bool) -> Self {
        self.saved = saved;
        self
    }

    /// The name is a path: in the mono face.
    pub fn mono(mut self) -> Self {
        self.mono = true;
        self
    }

    /// What the setting holds now, in words, when no control shows it.
    pub fn value(mut self, text: impl Into<SharedString>) -> Self {
        self.value = Some((text.into(), false));
        self
    }

    /// The path or the address the setting holds now.
    pub fn path(mut self, text: impl Into<SharedString>) -> Self {
        self.value = Some((text.into(), true));
        self
    }

    pub fn full(mut self, fraction: f32) -> Self {
        self.full = Some(fraction);
        self
    }

    pub fn control(mut self, draw: impl Fn(&mut Window, &mut App) -> AnyElement + 'static) -> Self {
        self.controls.push(Rc::new(draw));
        self
    }

    /// Something that takes the whole width, under the text and the controls.
    pub fn below(mut self, draw: impl Fn(&mut Window, &mut App) -> AnyElement + 'static) -> Self {
        self.below.push(Rc::new(draw));
        self
    }

    pub fn switch(self, on: bool, set: impl Fn(&mut PrefsWindow, bool, &mut Context<PrefsWindow>) + 'static) -> Self {
        let (view, title, set) = (self.view.clone(), self.title.clone(), Rc::new(set));
        self.control(move |_, _| {
            let (view, set) = (view.clone(), set.clone());
            widgets::switch("switch", title.clone(), on).on_change(move |on, _, _, cx| view.update(cx, |this, cx| set(this, on, cx))).into_any_element()
        })
    }

    pub fn dropdown(self, choices: Vec<Choice>, set: impl Fn(&mut PrefsWindow, usize, &mut Context<PrefsWindow>) + 'static) -> Self {
        let (view, title, set, choices) = (self.view.clone(), self.title.clone(), Rc::new(set), Rc::new(choices));
        self.control(move |_, _| {
            let now = choices.iter().find(|c| c.on).map(|c| c.label.clone()).unwrap_or_default();
            let (view, set, choices) = (view.clone(), set.clone(), choices.clone());
            Button::new("choice")
                .accessibility_label(format!("{title}: {now}"))
                .child(div().type_role(tk::TypeRole::Ui).child(now))
                .dropdown_caret(true)
                .outline()
                .small()
                .h(theme::px_size(tk::Size::Control))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .bg(theme::color(tk::ColorRole::Field))
                .dropdown_menu_with_anchor(Anchor::TopRight, move |menu, _, _| {
                    choices.iter().enumerate().fold(menu, |menu, (i, c)| {
                        let (view, set) = (view.clone(), set.clone());
                        menu.item(PopupMenuItem::new(c.label.clone()).checked(c.on).disabled(!c.offered).on_click(move |_, _, cx| view.update(cx, |this, cx| set(this, i, cx))))
                    })
                })
                .into_any_element()
        })
    }

    /// A button; a screen reader says the row's name after its label.
    pub fn button(self, label: &'static str, enabled: bool, click: impl Fn(&mut PrefsWindow, &mut Window, &mut Context<PrefsWindow>) + 'static) -> Self {
        let (view, title, click): (_, _, Click) = (self.view.clone(), self.title.clone(), Rc::new(click));
        self.control(move |_, _| button(&view, label, label, enabled, click.clone()).aria_label(format!("{label} {title}")).into_any_element())
    }

    /// How the setting goes back to its default, and whether it differs from it: then the row offers Reset.
    pub fn reset(mut self, differs: bool, set: impl Fn(&mut PrefsWindow, &mut Window, &mut Context<PrefsWindow>) + 'static) -> Self {
        self.reset = Some((differs, Rc::new(set)));
        self
    }

    /// How to reset the row, while it differs from its default.
    pub fn resets(&self) -> Option<Click> {
        self.reset.as_ref().filter(|(differs, _)| *differs).map(|(_, set)| set.clone())
    }

    /// Whether every word of `query` (in lower case) is in the row or in `place`, the names of its page and section.
    pub fn matches(&self, query: &str, place: &str) -> bool {
        has_words(&format!("{} {} {} {} {place}", self.title, self.about, self.words, self.value.as_ref().map_or("", |(text, _)| text.as_ref())), query)
    }

    /// `focus`: the row's own place in the focus order (Tab does not stop there), which takes the keyboard when Reset
    /// goes away under it.
    pub fn draw(&self, stacked: bool, first: bool, focus: &FocusHandle, window: &mut Window, cx: &mut App) -> Stateful<Div> {
        let heading = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .min_w_0()
                    .type_role(if self.mono { tk::TypeRole::Value } else { tk::TypeRole::RowTitle })
                    .text_color(theme::color(tk::ColorRole::Foreground))
                    .child(self.title.clone()),
            )
            .when(self.saved, |d| d.child(saved_mark(&self.title)));
        let text = div()
            .min_w_0()
            .when(!stacked, |d| d.flex_1())
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xxs))
            .child(heading)
            .when(!self.about.is_empty(), |d| d.child(small(self.about.clone(), tk::ColorRole::Muted)))
            .children(self.value.clone().map(|(text, path)| value(text, path)))
            .children(self.full.map(|f| div().pt(theme::px_space(tk::Space::Xs)).child(progress_bar(f, tk::ColorRole::Accent))))
            .children(self.notes.iter().map(|(text, ink)| small(text.clone(), *ink)));
        let reset = self.resets().map(|set| {
            let (view, focus, title) = (self.view.clone(), focus.clone(), self.title.clone());
            link("reset", "Reset").aria_label(format!("Reset {title}")).on_click(move |_, window, cx| {
                window.focus(&focus, cx);
                view.update(cx, |this, cx| set(this, window, cx));
            })
        });
        let controls: Vec<AnyElement> = reset.map(IntoElement::into_any_element).into_iter().chain(self.controls.iter().map(|draw| draw(window, cx))).collect();
        let below: Vec<AnyElement> = self.below.iter().map(|draw| draw(window, cx)).collect();
        div()
            .id(self.id.clone())
            .role(Role::Group)
            .aria_label(self.title.clone())
            .when(!self.about.is_empty(), |d| d.aria_description(self.about.clone()))
            .track_focus(focus)
            .relative()
            .w_full()
            .min_h(theme::scaled(tk::prefs::ROW))
            .px(theme::px_space(tk::Space::L))
            .py(theme::px_space(tk::Space::PanelHeader))
            .when(!first, |d| d.border_t_1().border_color(theme::color(tk::ColorRole::Border)))
            .flex()
            .flex_col()
            .justify_center()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .flex()
                    .map(|d| if stacked { d.flex_col() } else { d.items_center() })
                    .gap(theme::px_space(if stacked { tk::Space::S } else { tk::Space::L }))
                    .child(text)
                    .when(!controls.is_empty(), |d| d.child(div().flex_none().flex().flex_wrap().items_center().gap(theme::px_space(tk::Space::S)).children(controls))),
            )
            .children(below)
    }
}

/// Whether every word of `query` (in lower case) is in `text`.
pub(super) fn has_words(text: &str, query: &str) -> bool {
    let text = text.to_lowercase();
    query.split_whitespace().all(|word| text.contains(word))
}

/// A group of rows under a heading, with at most one button beside it ("Add Variable…").
pub(super) struct Section {
    pub title: SharedString,
    pub action: Option<(&'static str, bool, Click)>,
    pub rows: Vec<Row>,
}

pub(super) fn section(title: impl Into<SharedString>, rows: impl IntoIterator<Item = Row>) -> Section {
    Section { title: title.into(), action: None, rows: rows.into_iter().collect() }
}

impl Section {
    pub fn action(mut self, label: &'static str, enabled: bool, click: impl Fn(&mut PrefsWindow, &mut Window, &mut Context<PrefsWindow>) + 'static) -> Self {
        self.action = Some((label, enabled, Rc::new(click)));
        self
    }
}

/// The quiet word that a change is kept.
fn saved_mark(title: &SharedString) -> Stateful<Div> {
    div()
        .id("saved")
        .role(Role::Status)
        .aria_label(format!("{title}: saved"))
        .flex_none()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::Xxs))
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child(icon(Icon::Check, tk::Size::IconSmall, tk::ColorRole::Muted))
        .child("Saved")
}

/// A button that reads as a link.
fn link(id: &'static str, label: &'static str) -> Stateful<Div> {
    div()
        .id(id)
        .role(Role::Button)
        .tab_index(0)
        .h(theme::px_size(tk::Size::Control))
        .px(theme::px_space(tk::Space::Xs))
        .flex_none()
        .flex()
        .items_center()
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(transparent_black())
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::AccentHover)))
        .cursor_pointer()
        .type_role(tk::TypeRole::Ui)
        .text_color(theme::color(tk::ColorRole::AccentHover))
        .hover(|s| s.underline())
        .child(label)
}

pub(super) fn button(view: &Entity<PrefsWindow>, id: impl Into<ElementId>, label: &'static str, enabled: bool, click: Click) -> Stateful<Div> {
    let view = view.clone();
    widgets::button(id, label, ButtonKind::Secondary, enabled).when(enabled, |b| b.on_click(move |_, window, cx| view.update(cx, |this, cx| click(this, window, cx))))
}

pub(super) fn small(text: impl Into<SharedString>, ink: tk::ColorRole) -> Div {
    div().type_role(tk::TypeRole::Ui).font_weight(FontWeight::NORMAL).text_color(theme::color(ink)).child(text.into())
}

/// What a setting holds, cut with an ellipsis; a path in the mono face.
fn value(text: SharedString, path: bool) -> Div {
    div().w_full().min_w_0().overflow_hidden().text_ellipsis().whitespace_nowrap().type_role(if path { tk::TypeRole::Value } else { tk::TypeRole::Ui }).font_weight(FontWeight::NORMAL).text_color(theme::color(tk::ColorRole::Foreground)).child(text)
}

/// Text to paste somewhere, in the mono face on a field background, wrapping.
pub(super) fn code(text: impl Into<SharedString>) -> Div {
    div()
        .w_full()
        .p(theme::px_space(tk::Space::S))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .bg(theme::color(tk::ColorRole::Field))
        .type_role(tk::TypeRole::Value)
        .text_color(theme::color(tk::ColorRole::Foreground))
        .child(text.into())
}
