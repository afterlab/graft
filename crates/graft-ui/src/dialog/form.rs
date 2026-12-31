//! A dialog of fields with Cancel and Save: a path, an address, a key, a variable. Nothing is kept until Save, a problem
//! stands under the field it is about, and what was typed is not lost by a stray Escape.

use gpui_kit::component::input::{Input, InputEvent, InputState, SelectAll};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;

use super::{Dialog, Held, Width, close, open};
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button, switch};

/// What the fields hold, by the name of the field. A text comes without the spaces around it, except a secret's or a
/// verbatim one's.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Values(HashMap<&'static str, String>);

impl Values {
    pub fn text(&self, field: &str) -> &str {
        self.0.get(field).map_or("", String::as_str)
    }

    /// Whether a switch is on.
    pub fn on(&self, field: &str) -> bool {
        !self.text(field).is_empty()
    }
}

/// Why Save did not work: in words, and the field it is about.
#[derive(Clone, Debug, PartialEq)]
pub struct Problem {
    pub field: Option<&'static str>,
    pub text: String,
}

impl Problem {
    pub fn at(field: &'static str, text: impl Into<String>) -> Self {
        Self {
            field: Some(field),
            text: text.into(),
        }
    }

    pub fn of(text: impl Into<String>) -> Self {
        Self {
            field: None,
            text: text.into(),
        }
    }
}

/// What the system's dialog may choose for a field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Browse {
    Folder,
    File,
}

type When = Rc<dyn Fn(&Values) -> bool>;
type Words = Rc<dyn Fn(&Values) -> SharedString>;

/// One field of a form.
pub struct Field {
    name: &'static str,
    label: SharedString,
    about: SharedString,
    value: String,
    hint: SharedString,
    secret: bool,
    verbatim: bool,
    masked_when: Option<When>,
    hint_when: Option<Words>,
    browse: Option<Browse>,
    switch: bool,
    when: Option<When>,
}

impl Field {
    /// A line of text. `name` is how [`Values`] and [`Problem`] call it.
    pub fn new(name: &'static str, label: impl Into<SharedString>) -> Self {
        Self {
            name,
            label: label.into(),
            about: SharedString::default(),
            value: String::new(),
            hint: SharedString::default(),
            secret: false,
            verbatim: false,
            masked_when: None,
            hint_when: None,
            browse: None,
            switch: false,
            when: None,
        }
    }

    pub fn switch(name: &'static str, label: impl Into<SharedString>, on: bool) -> Self {
        Self {
            switch: true,
            value: if on { "on".into() } else { String::new() },
            ..Self::new(name, label)
        }
    }

    /// What the field holds when the dialog opens.
    pub fn value(mut self, value: impl Into<String>) -> Self {
        self.value = value.into();
        self
    }

    /// The faint text of the empty field.
    pub fn hint(mut self, hint: impl Into<SharedString>) -> Self {
        self.hint = hint.into();
        self
    }

    pub fn hint_when(mut self, hint: impl Fn(&Values) -> SharedString + 'static) -> Self {
        self.hint_when = Some(Rc::new(hint));
        self
    }

    /// A line under the label.
    pub fn about(mut self, about: impl Into<SharedString>) -> Self {
        self.about = about.into();
        self
    }

    /// A key or a token: dots, with an eye that shows it.
    pub fn secret(mut self) -> Self {
        self.secret = true;
        self
    }

    /// The text is a secret while `when` holds.
    pub fn secret_when(mut self, when: impl Fn(&Values) -> bool + 'static) -> Self {
        self.masked_when = Some(Rc::new(when));
        self
    }

    /// Keep the spaces around the text.
    pub fn verbatim(mut self) -> Self {
        self.verbatim = true;
        self
    }

    /// Browse… beside the field opens the system's folder dialog, which fills the field.
    pub fn folder(mut self) -> Self {
        self.browse = Some(Browse::Folder);
        self
    }

    pub fn file(mut self) -> Self {
        self.browse = Some(Browse::File);
        self
    }

    /// The field is there only while `when` holds.
    pub fn when(mut self, when: impl Fn(&Values) -> bool + 'static) -> Self {
        self.when = Some(Rc::new(when));
        self
    }
}

type Save = Rc<dyn Fn(Values, &mut Window, &mut App) -> Task<Result<(), Problem>>>;

/// What a form asks for: a title, a line that says what for, the fields.
pub struct Form {
    title: SharedString,
    about: SharedString,
    fields: Vec<Field>,
    save: SharedString,
}

impl Form {
    pub fn new(title: impl Into<SharedString>) -> Self {
        Self {
            title: title.into(),
            about: SharedString::default(),
            fields: Vec::new(),
            save: "Save".into(),
        }
    }

    pub fn about(mut self, about: impl Into<SharedString>) -> Self {
        self.about = about.into();
        self
    }

    pub fn field(mut self, field: Field) -> Self {
        self.fields.push(field);
        self
    }

    /// The main button's label, when "Save" does not say it ("Add Folder").
    pub fn main(mut self, label: impl Into<SharedString>) -> Self {
        self.save = label.into();
        self
    }

    /// Opens the form over the window. `save` gets the values; the form closes when it succeeds, and says why when it
    /// does not.
    pub fn open(
        self,
        window: &mut Window,
        cx: &mut App,
        save: impl Fn(Values, &mut Window, &mut App) -> Task<Result<(), Problem>> + 'static,
    ) -> Entity<FormView> {
        open(window, cx, |held, window, cx| {
            FormView::new(self, held, Rc::new(save), window, cx)
        })
    }
}

struct Line {
    field: Field,
    /// None: a switch.
    input: Option<Entity<InputState>>,
    on: bool,
    focus: FocusHandle,
    /// What the input was last told, so it is told only changes.
    masked: bool,
    hint: SharedString,
}

pub struct FormView {
    title: SharedString,
    about: SharedString,
    save_label: SharedString,
    lines: Vec<Line>,
    before: Values,
    problem: Option<Problem>,
    busy: bool,
    held: Held,
    save: Save,
    _subscriptions: Vec<Subscription>,
}

impl FormView {
    fn new(
        form: Form,
        held: Held,
        save: Save,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let mut subscriptions = Vec::new();
        let lines: Vec<Line> = form
            .fields
            .into_iter()
            .map(|field| {
                let input = (!field.switch).then(|| {
                    cx.new(|cx| {
                        InputState::new(window, cx)
                            .placeholder(field.hint.clone())
                            .default_value(field.value.clone())
                            .masked(field.secret)
                    })
                });
                if let Some(input) = &input {
                    let name = field.name;
                    subscriptions.push(cx.subscribe(
                        input,
                        move |this, _, event: &InputEvent, cx| {
                            if matches!(event, InputEvent::Change) {
                                // What was wrong with the text before says nothing about this one.
                                if this
                                    .problem
                                    .as_ref()
                                    .is_some_and(|p| p.field.is_none_or(|f| f == name))
                                {
                                    this.problem = None;
                                }
                                cx.notify();
                            }
                        },
                    ));
                }
                let focus = input
                    .as_ref()
                    .map_or_else(|| cx.focus_handle().tab_stop(true), |i| i.focus_handle(cx));
                Line {
                    on: field.switch && !field.value.is_empty(),
                    masked: field.secret,
                    hint: field.hint.clone(),
                    input,
                    focus,
                    field,
                }
            })
            .collect();
        let mut this = Self {
            title: form.title,
            about: form.about,
            save_label: form.save,
            lines,
            before: Values::default(),
            problem: None,
            busy: false,
            held,
            save,
            _subscriptions: subscriptions,
        };
        this.before = this.values(cx);
        // What the first field holds is selected: typing replaces it.
        if let Some(first) = this
            .lines
            .first()
            .filter(|l| l.input.is_some() && !l.field.value.is_empty())
        {
            let first = first.focus.clone();
            // The dialog takes the keyboard at its first draw.
            window.on_next_frame(move |window, _| {
                window.on_next_frame(move |window, cx| {
                    if first.is_focused(window) {
                        window.dispatch_action(Box::new(SelectAll), cx);
                    }
                })
            });
        }
        this
    }

    pub fn values(&self, cx: &App) -> Values {
        let text = |l: &Line| match &l.input {
            Some(i) => {
                let text = i.read(cx).value();
                if l.field.secret || l.field.verbatim {
                    text.to_string()
                } else {
                    text.trim().to_owned()
                }
            }
            None if l.on => "on".into(),
            None => String::new(),
        };
        Values(self.lines.iter().map(|l| (l.field.name, text(l))).collect())
    }

    fn shown(line: &Line, values: &Values) -> bool {
        line.field.when.as_ref().is_none_or(|when| when(values))
    }

    fn fill(
        &mut self,
        name: &'static str,
        text: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(input) = self
            .lines
            .iter()
            .find(|l| l.field.name == name)
            .and_then(|l| l.input.clone())
        {
            input.update(cx, |i, cx| i.set_value(text, window, cx));
        }
        if self.problem.as_ref().is_some_and(|p| p.field == Some(name)) {
            self.problem = None;
        }
        cx.notify();
    }

    fn browse(
        &mut self,
        name: &'static str,
        what: Browse,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let picked = match what {
            Browse::Folder => crate::folders::pick(cx),
            Browse::File => crate::folders::pick_file(cx),
        };
        cx.spawn_in(window, async move |this, cx| {
            let Some(picked) = picked.await.transpose() else {
                return;
            };
            this.update_in(cx, |this, window, cx| this.picked(name, picked, window, cx))
                .ok();
        })
        .detach();
    }

    fn picked(
        &mut self,
        name: &'static str,
        picked: Result<PathBuf, String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match picked {
            Ok(path) => self.fill(name, path.display().to_string(), window, cx),
            Err(why) => {
                self.problem = Some(Problem::at(name, why));
                cx.notify();
            }
        }
    }

    fn flip(&mut self, name: &str, cx: &mut Context<Self>) {
        if let Some(l) = self.lines.iter_mut().find(|l| l.field.name == name) {
            l.on = !l.on;
            cx.notify();
        }
    }

    pub(crate) fn save(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        self.busy = true;
        self.problem = None;
        cx.notify();
        let (save, values) = (self.save.clone(), self.values(cx));
        // After this update: what saves may read the view that opened the form.
        cx.spawn_in(window, async move |this, cx| {
            let Ok(done) = cx.update(|window, cx| save(values, window, cx)) else {
                return;
            };
            let done = done.await;
            this.update_in(cx, |this, window, cx| {
                this.busy = false;
                match done {
                    Ok(()) => window.defer(cx, close),
                    Err(problem) => {
                        if let Some(line) = this
                            .lines
                            .iter()
                            .find(|l| Some(l.field.name) == problem.field)
                        {
                            window.focus(&line.focus, cx);
                        }
                        this.problem = Some(problem);
                    }
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn problem_line(&self, field: Option<&'static str>) -> Option<Stateful<Div>> {
        let problem = self.problem.as_ref().filter(|p| p.field == field)?;
        Some(
            div()
                .id("form-problem")
                .role(Role::Alert)
                .aria_label(problem.text.clone())
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Error))
                .child(problem.text.clone()),
        )
    }

    fn line(&self, line: &Line, cx: &mut Context<Self>) -> Div {
        let (name, label) = (line.field.name, line.field.label.clone());
        let title = div().type_role(tk::TypeRole::RowTitle).child(label.clone());
        let about = (!line.field.about.is_empty()).then(|| {
            div()
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(line.field.about.clone())
        });
        let text = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xxs))
            .child(title)
            .children(about);
        let row = div().flex().flex_col().gap(theme::px_space(tk::Space::Xs));
        let Some(input) = &line.input else {
            let flip = cx.listener(move |this, _: &bool, _, cx| this.flip(name, cx));
            return row
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::L))
                        .child(text)
                        .child(
                            switch(name, label, line.on)
                                .track_focus(&line.focus)
                                .on_change(move |on, _, window, cx| flip(&on, window, cx)),
                        ),
                )
                .children(self.problem_line(Some(name)));
        };
        let spoken = match &self.problem {
            Some(p) if p.field == Some(name) => format!("{label}. {}", p.text).into(),
            _ => label,
        };
        let secret = line.field.secret || line.masked;
        let browse = line.field.browse.map(|what| {
            button(
                SharedString::from(format!("{name}-browse")),
                "Browse…",
                ButtonKind::Secondary,
                !self.busy,
            )
            .when(!self.busy, |b| {
                b.on_click(
                    cx.listener(move |this, _, window, cx| this.browse(name, what, window, cx)),
                )
            })
        });
        row.child(text)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(
                        div().flex_1().min_w_0().child(
                            Input::new(input)
                                .aria_label(spoken)
                                .disabled(self.busy)
                                .when(secret, |i| i.mask_toggle()),
                        ),
                    )
                    .children(browse),
            )
            .children(self.problem_line(Some(name)))
    }
}

impl Render for FormView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let values = self.values(cx);
        for line in &mut self.lines {
            let Some(input) = &line.input else { continue };
            let masked = line.field.secret
                || line
                    .field
                    .masked_when
                    .as_ref()
                    .is_some_and(|when| when(&values));
            if std::mem::replace(&mut line.masked, masked) != masked {
                input.update(cx, |i, cx| i.set_masked(masked, window, cx));
            }
            if let Some(hint) = line
                .field
                .hint_when
                .as_ref()
                .map(|hint| hint(&values))
                .filter(|h| *h != line.hint)
            {
                line.hint = hint.clone();
                input.update(cx, |i, cx| i.set_placeholder(hint, window, cx));
            }
        }
        let lines: Vec<Div> = self
            .lines
            .iter()
            .filter(|l| Self::shown(l, &values))
            .map(|l| self.line(l, cx))
            .collect();
        let first = self
            .lines
            .iter()
            .find(|l| l.input.is_some() && Self::shown(l, &values))
            .map(|l| l.focus.clone());
        let label = if self.busy {
            "Saving…".into()
        } else {
            self.save_label.clone()
        };
        Dialog::new("form", self.title.clone(), &self.held)
            .width(Width::Medium)
            .dirty(values != self.before)
            .busy(self.busy)
            .when(!self.about.is_empty(), |d| d.text(self.about.clone()))
            .children(lines)
            .children(self.problem_line(None))
            .when_some(first, Dialog::first)
            .cancel("Cancel", |_, window, cx| close(window, cx))
            .main(
                label,
                true,
                cx.listener(|this, _: &(), window, cx| this.save(window, cx)),
            )
    }
}

#[cfg(test)]
impl FormView {
    /// Types `text` into the field called `name`, in place of what it holds.
    pub(crate) fn type_in(
        &mut self,
        name: &'static str,
        text: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.fill(name, text.to_owned(), window, cx);
    }

    pub(crate) fn turn(&mut self, name: &str, cx: &mut Context<Self>) {
        self.flip(name, cx);
    }

    pub(crate) fn problem(&self) -> Option<&Problem> {
        self.problem.as_ref()
    }
}
