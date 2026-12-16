//! The rows every Preferences page is built from: the name and a plain description, what the last change said,
//! the controls at the right, and under them whatever needs the full width (a path, a list).

use gpui_kit::component::{
    Disableable as _, Sizable as _,
    button::Button,
    input::{Input, InputState},
    menu::{DropdownMenu as _, PopupMenuItem},
    setting::{SettingGroup, SettingItem},
};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::rc::Rc;

use super::PrefsWindow;
use crate::theme::{self, StyledExt};

type Draw = Rc<dyn Fn(&mut Window, &mut App) -> AnyElement>;
type Act = Rc<dyn Fn(&mut Window, &mut App)>;
type Click = Rc<dyn Fn(&mut PrefsWindow, &mut Window, &mut Context<PrefsWindow>)>;

/// An entry of a dropdown: its text, whether it is the one in use, whether it can be chosen.
pub(super) struct Choice {
    pub label: SharedString,
    pub on: bool,
    pub offered: bool,
}

pub(super) fn choice(label: impl Into<SharedString>, on: bool) -> Choice {
    Choice { label: label.into(), on, offered: true }
}

#[derive(Clone)]
pub(super) struct Row {
    view: Entity<PrefsWindow>,
    id: SharedString,
    title: SharedString,
    about: SharedString,
    words: SharedString,
    notes: Vec<(SharedString, tk::ColorRole)>,
    controls: Vec<Draw>,
    below: Vec<Draw>,
    reset: Option<(bool, Act)>,
}

impl Row {
    pub fn new(view: Entity<PrefsWindow>, id: impl Into<SharedString>, title: impl Into<SharedString>, about: impl Into<SharedString>) -> Self {
        Self { view, id: id.into(), title: title.into(), about: about.into(), words: SharedString::default(), notes: Vec::new(), controls: Vec::new(), below: Vec::new(), reset: None }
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
            toggle(on).accessibility_label(title.clone()).on_change(move |on, _, _, cx| view.update(cx, |this, cx| set(this, on, cx))).into_any_element()
        })
    }

    pub fn dropdown(self, choices: Vec<Choice>, set: impl Fn(&mut PrefsWindow, usize, &mut Context<PrefsWindow>) + 'static) -> Self {
        let (view, title, set, choices) = (self.view.clone(), self.title.clone(), Rc::new(set), Rc::new(choices));
        self.control(move |_, _| {
            let now = choices.iter().find(|c| c.on).map(|c| c.label.clone()).unwrap_or_default();
            let (view, set, choices) = (view.clone(), set.clone(), choices.clone());
            Button::new("choice")
                .accessibility_label(format!("{title}: {now}"))
                .label(now)
                .dropdown_caret(true)
                .outline()
                .small()
                .dropdown_menu_with_anchor(Anchor::TopRight, move |menu, _, _| {
                    choices.iter().enumerate().fold(menu, |menu, (i, c)| {
                        let (view, set) = (view.clone(), set.clone());
                        menu.item(PopupMenuItem::new(c.label.clone()).checked(c.on).disabled(!c.offered).on_click(move |_, _, cx| view.update(cx, |this, cx| set(this, i, cx))))
                    })
                })
                .into_any_element()
        })
    }

    pub fn button(self, label: &'static str, enabled: bool, click: impl Fn(&mut PrefsWindow, &mut Window, &mut Context<PrefsWindow>) + 'static) -> Self {
        let (view, click) = (self.view.clone(), Rc::new(click));
        self.control(move |_, _| button(&view, label, label, enabled, click.clone()).into_any_element())
    }

    /// A text field across the row; it is saved with Enter or when it is left.
    pub fn field(self, state: &Entity<InputState>) -> Self {
        let (state, title) = (state.clone(), self.title.clone());
        self.below(move |_, _| Input::new(&state).small().aria_label(title.clone()).into_any_element())
    }

    /// A path or another long value, in the mono face.
    pub fn value(self, text: impl Into<SharedString>) -> Self {
        let text = text.into();
        self.below(move |_, _| value(text.clone()).into_any_element())
    }

    /// What the page's Reset does to this row, and whether it differs from the default.
    pub fn reset(mut self, differs: bool, set: impl Fn(&mut PrefsWindow, &mut Context<PrefsWindow>) + 'static) -> Self {
        let view = self.view.clone();
        self.reset = Some((differs, Rc::new(move |_, cx| view.update(cx, |this, cx| set(this, cx)))));
        self
    }

    fn draw(&self, stacked: bool, window: &mut Window, cx: &mut App) -> Div {
        let text = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xxs))
            .child(div().type_role(tk::TypeRole::NodeLabel).text_color(theme::color(tk::ColorRole::Foreground)).child(self.title.clone()))
            .when(!self.about.is_empty(), |d| d.child(small(self.about.clone(), tk::ColorRole::Muted)))
            .children(self.notes.iter().map(|(text, ink)| small(text.clone(), *ink)));
        let controls: Vec<AnyElement> = self.controls.iter().map(|draw| draw(window, cx)).collect();
        let below: Vec<AnyElement> = self.below.iter().map(|draw| draw(window, cx)).collect();
        div()
            .w_full()
            .pt_5()
            .pb_1()
            .border_t_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .type_role(tk::TypeRole::Ui)
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .child(
                div()
                    .flex()
                    .map(|d| if stacked { d.flex_col() } else { d.items_center() })
                    .gap(theme::px_space(if stacked { tk::Space::S } else { tk::Space::Xxl }))
                    .child(text)
                    .when(!controls.is_empty(), |d| d.child(div().flex_none().flex().items_center().gap(theme::px_space(tk::Space::S)).children(controls))),
            )
            .children(below)
    }
}

impl From<Row> for SettingItem {
    fn from(row: Row) -> Self {
        let words = [row.title.clone(), row.about.clone(), row.words.clone()];
        let (id, reset) = (row.id.clone(), row.reset.clone());
        let item = SettingItem::render(move |options, window, cx| row.draw(options.layout() == Axis::Vertical, window, cx)).id(id).keywords(words);
        match reset {
            Some((differs, set)) => item.on_reset(move |_| differs, move |window, cx| set(window, cx)),
            None => item,
        }
    }
}

/// A section: a small mono heading over its rows.
pub(super) fn section(title: &'static str, rows: impl IntoIterator<Item = Row>) -> SettingGroup {
    let mono = tk::font(tk::TypeRole::Value);
    SettingGroup::new()
        .title(title)
        .items(rows.into_iter().map(SettingItem::from))
        .px(theme::px_space(tk::Space::L))
        .mt(theme::px_space(tk::Space::L))
        .font_family(mono.family)
        .text_size(theme::scaled(mono.size))
}

/// The switch: the app's toggle in greys.
fn toggle(on: bool) -> base::Switch {
    let (track, knob) = if on { (tk::ColorRole::BorderActive, tk::ColorRole::Foreground) } else { (tk::ColorRole::Field, tk::ColorRole::Muted) };
    let inset = (theme::px_size(tk::Size::ToggleTrackHeight) - theme::px_size(tk::Size::ToggleKnob)) / 2.0;
    base::Switch::new("switch")
        .checked(on)
        .w(theme::px_size(tk::Size::ToggleTrackWidth))
        .h(theme::px_size(tk::Size::ToggleTrackHeight))
        .px(inset)
        .flex()
        .items_center()
        .when(on, |d| d.justify_end())
        .cursor_pointer()
        .rounded(theme::px_radius(tk::Radius::Full))
        .bg(theme::color(track))
        .focus_visible(|s| s.bg(theme::color(tk::ColorRole::Accent)))
        .child(div().size(theme::px_size(tk::Size::ToggleKnob)).rounded(theme::px_radius(tk::Radius::Full)).bg(theme::color(knob)))
}

pub(super) fn button(view: &Entity<PrefsWindow>, id: impl Into<ElementId>, label: &'static str, enabled: bool, click: Click) -> Button {
    let view = view.clone();
    Button::new(id).label(label).outline().small().disabled(!enabled).on_click(move |_, window, cx| view.update(cx, |this, cx| click(this, window, cx)))
}

pub(super) fn small(text: impl Into<SharedString>, ink: tk::ColorRole) -> Div {
    div().type_role(tk::TypeRole::Ui).text_color(theme::color(ink)).child(text.into())
}

/// A path or other long value in the mono face, cut with an ellipsis.
pub(super) fn value(text: impl Into<SharedString>) -> Div {
    div().w_full().min_w_0().overflow_hidden().text_ellipsis().whitespace_nowrap().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(text.into())
}

/// Text to paste somewhere, in the mono face on a field background, wrapping.
pub(super) fn code(text: impl Into<SharedString>) -> Div {
    div()
        .w_full()
        .p(theme::px_space(tk::Space::S))
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(theme::color(tk::ColorRole::Field))
        .type_role(tk::TypeRole::Value)
        .text_color(theme::color(tk::ColorRole::Foreground))
        .child(text.into())
}
