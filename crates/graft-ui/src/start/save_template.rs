//! Save as Template: the name, what it is for and a picture, over the window. The workflow it is made of stays as it is.

use gpui_kit::component::input::{Input, InputEvent, InputState, SelectAll};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::templates::own::{self, NotSaved};
use graft_graph::GraphDoc;
use graft_tokens as tk;
use std::path::{Path, PathBuf};

use super::yours::{self, Small, Yours};
use crate::canvas::TemplateSource;
use crate::dialog::{Dialog, Held, Width, close, open};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button};

/// What a problem is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum About {
    Name,
    Picture,
    Saving,
}

pub(crate) struct SaveTemplate {
    yours: Entity<Yours>,
    graph: GraphDoc,
    name: Entity<InputState>,
    about: Entity<InputState>,
    /// The newest picture the workflow made.
    newest: Option<PathBuf>,
    picture: Option<PathBuf>,
    /// The picture that was read last, and the file it is of.
    read: Option<(PathBuf, Small)>,
    /// What the fields held at first.
    before: (String, String, Option<PathBuf>),
    problem: Option<(About, String)>,
    /// The template of this name is there: replace it?
    taken: Option<String>,
    busy: bool,
    held: Held,
    _subscriptions: Vec<Subscription>,
}

/// Opens the dialog for `source`.
pub(crate) fn ask(yours: &Entity<Yours>, source: TemplateSource, window: &mut Window, cx: &mut App) {
    let yours = yours.clone();
    open(window, cx, |held, window, cx| SaveTemplate::new(yours, source, held, window, cx));
}

impl SaveTemplate {
    fn new(yours: Entity<Yours>, source: TemplateSource, held: Held, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let name = own::usable_name(&source.name);
        let about = source.graph.meta.description.clone();
        let field = |text: &str, hint: &'static str, window: &mut Window, cx: &mut Context<Self>| {
            let text = text.to_owned();
            cx.new(|cx| InputState::new(window, cx).placeholder(hint).default_value(text))
        };
        let (name_field, about_field) = (
            field(&name, "", window, cx),
            field(&about, "What it is for (optional)", window, cx),
        );
        let typed = |this: &mut Self, _: Entity<InputState>, event: &InputEvent, cx: &mut Context<Self>| {
            if matches!(event, InputEvent::Change) {
                this.problem = None;
                cx.notify();
            }
        };
        let subscriptions = vec![
            cx.subscribe(&name_field, typed),
            cx.subscribe(&about_field, typed),
            cx.on_release(|this, cx| this.forget_read(cx)),
        ];
        // The name is selected: typing replaces it. The dialog takes the keyboard at its first draw.
        let first = name_field.focus_handle(cx);
        window.on_next_frame(move |window, _| {
            window.on_next_frame(move |window, cx| {
                if first.is_focused(window) {
                    window.dispatch_action(Box::new(SelectAll), cx);
                }
            })
        });
        let mut this = Self {
            yours,
            graph: source.graph,
            name: name_field,
            about: about_field,
            newest: source.picture.clone(),
            picture: source.picture.clone(),
            read: None,
            before: (name, about, source.picture),
            problem: None,
            taken: None,
            busy: false,
            held,
            _subscriptions: subscriptions,
        };
        this.read_picture(cx);
        this
    }

    fn forget_read(&mut self, cx: &mut App) {
        if let Some((_, small)) = self.read.take() {
            cx.drop_image(small.image, None);
        }
    }

    fn show(&mut self, picture: Option<PathBuf>, cx: &mut Context<Self>) {
        self.picture = picture;
        if matches!(self.problem, Some((About::Picture, _))) {
            self.problem = None;
        }
        self.read_picture(cx);
        cx.notify();
    }

    /// Reads the chosen picture, small (off the UI thread).
    fn read_picture(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.picture.clone() else { return };
        if self.read.as_ref().is_some_and(|(of, _)| *of == path) {
            return;
        }
        let from = path.clone();
        let small = cx.background_executor().spawn(async move { yours::small(&from) });
        cx.spawn(async move |this, cx| {
            let small = small.await;
            this.update(cx, |this, cx| {
                // Another one was chosen meanwhile.
                if this.picture.as_ref() != Some(&path) {
                    return;
                }
                match small {
                    Ok(small) => {
                        this.forget_read(cx);
                        this.read = Some((path, small));
                    }
                    Err(e) => {
                        tracing::info!("no picture for a template: {e}");
                        this.picture = None;
                        // The newest result was Graft's own offer: without it there is none.
                        if this.newest.as_ref() == Some(&path) {
                            this.newest = None;
                            this.before.2 = None;
                        } else {
                            this.problem = Some((About::Picture, format!("Graft cannot read {}.", file_name(&path))));
                        }
                    }
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn choose(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let chosen = yours::picture_file(cx);
        cx.spawn_in(window, async move |this, cx| {
            if let Some(path) = chosen.await {
                this.update(cx, |this, cx| this.show(Some(path), cx)).ok();
            }
        })
        .detach();
    }

    fn typed(&self, cx: &App) -> (String, String) {
        let text = |field: &Entity<InputState>| field.read(cx).value().trim().to_owned();
        (text(&self.name), text(&self.about))
    }

    pub(crate) fn save(&mut self, replace: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        let (name, about) = self.typed(cx);
        self.problem = own::name_problem(&name).map(|why| (About::Name, why));
        if self.problem.is_some() {
            window.focus(&self.name.focus_handle(cx), cx);
            return cx.notify();
        }
        self.busy = true;
        cx.notify();
        let mut graph = self.graph.clone();
        graph.meta.description = about;
        let (picture, read) = (self.picture.clone(), self.read.as_ref());
        let ready = read.filter(|(of, _)| Some(of) == picture.as_ref()).map(|(_, small)| small.png.clone());
        let png = cx.background_executor().spawn(async move {
            // Save was faster than the picture.
            ready.or_else(|| Some(yours::small(&picture?).ok()?.png))
        });
        let (yours, title) = (self.yours.clone(), name.clone());
        cx.spawn_in(window, async move |this, cx| {
            let png = png.await;
            let Ok(save) = cx.update(|_, cx| yours.read(cx).save(name, graph, png, replace, cx)) else {
                return;
            };
            let done = save.await;
            this.update_in(cx, |this, window, cx| {
                this.busy = false;
                match done {
                    Ok(path) => {
                        let yours = this.yours.clone();
                        window.defer(cx, move |window, cx| {
                            close(window, cx);
                            yours::saved(&yours, path, &title, cx);
                        });
                    }
                    Err(NotSaved::Taken(there)) => {
                        this.taken = Some(there);
                        this.held.next_step();
                    }
                    Err(NotSaved::Name(why)) => this.back(Some((About::Name, why)), window, cx),
                    Err(NotSaved::Failed(why)) => {
                        let why = format!("Could not save the template: {why}");
                        this.back(Some((About::Saving, why)), window, cx)
                    }
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    /// To the fields again, with the keyboard in the name.
    fn back(&mut self, problem: Option<(About, String)>, window: &mut Window, cx: &mut Context<Self>) {
        self.taken = None;
        self.problem = problem;
        let name = self.name.focus_handle(cx);
        // The field is part of the window again after the next draw.
        window.on_next_frame(move |window, cx| window.focus(&name, cx));
        cx.notify();
    }

    fn problem_line(&self, about: About) -> Option<Stateful<Div>> {
        let (_, text) = self.problem.as_ref().filter(|(of, _)| *of == about)?;
        let text = SharedString::from(text.clone());
        Some(
            div()
                .id("template-problem")
                .debug_selector(|| "template-problem".into())
                .role(Role::Alert)
                .aria_label(text.clone())
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Error))
                .child(text),
        )
    }

    fn field(&self, label: &'static str, input: &Entity<InputState>) -> Div {
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(div().type_role(tk::TypeRole::RowTitle).child(label))
            .child(Input::new(input).aria_label(label).disabled(self.busy))
    }

    fn picture_field(&self, cx: &mut Context<Self>) -> Div {
        let tall = theme::scaled(tk::dialog::PICTURE);
        let shown = self.read.as_ref().filter(|(of, _)| Some(of) == self.picture.as_ref());
        let says = match &self.picture {
            None => "No picture: its card shows the nodes".to_owned(),
            Some(p) if Some(p) == self.newest.as_ref() => "The newest picture of the workflow".to_owned(),
            Some(p) => file_name(p),
        };
        let frame = div()
            .id("template-picture")
            .role(Role::Image)
            .aria_label(SharedString::from(says.clone()))
            .flex_none()
            .w(tall / tk::library::COVER_RATIO * 0.5)
            .h(tall * 0.5)
            .flex()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .rounded(theme::px_radius(tk::Radius::Medium))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::Canvas));
        let round = theme::px_radius(tk::Radius::Medium) - theme::px_size(tk::Size::Hairline);
        let frame = match shown {
            Some((_, small)) => frame.child(
                img(small.image.clone())
                    .size_full()
                    .object_fit(ObjectFit::Cover)
                    .rounded(round),
            ),
            None => frame.child(icon(Icon::Workflow, tk::Size::IconLarge, tk::ColorRole::Faint)),
        };
        let choice = |id: &'static str, label: &'static str, cx: &mut Context<Self>, act: fn(&mut Self, &mut Window, &mut Context<Self>)| {
            button(id, label, ButtonKind::Secondary, !self.busy)
                .when(!self.busy, |b| b.on_click(cx.listener(move |this, _, window, cx| act(this, window, cx))))
        };
        let newest = self.newest.is_some() && self.picture != self.newest;
        let choices = div()
            .flex()
            .flex_wrap()
            .gap(theme::px_space(tk::Space::S))
            .when(newest, |d| {
                d.child(choice("template-newest", "Newest Result", cx, |this, _, cx| {
                    this.show(this.newest.clone(), cx)
                }))
            })
            .child(choice("template-choose", "Choose File…", cx, Self::choose))
            .when(self.picture.is_some(), |d| {
                d.child(choice("template-none", "No Picture", cx, |this, _, cx| this.show(None, cx)))
            });
        let beside = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(div().text_color(theme::color(tk::ColorRole::Muted)).truncate().child(says))
            .child(choices);
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(div().type_role(tk::TypeRole::RowTitle).child("Picture"))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::M))
                    .child(frame)
                    .child(beside),
            )
            .children(self.problem_line(About::Picture))
    }
}

fn file_name(path: &Path) -> String {
    path.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

impl Render for SaveTemplate {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(there) = &self.taken {
            return Dialog::new("save-template", format!("Replace “{there}”?"), &self.held)
                .question()
                .busy(self.busy)
                .text("You have a template of this name. It goes to the trash, and this one takes its place.")
                .cancel("Back", cx.listener(|this, _: &(), window, cx| this.back(None, window, cx)))
                .main(
                    if self.busy { "Saving…" } else { "Replace" },
                    true,
                    cx.listener(|this, _: &(), window, cx| this.save(true, window, cx)),
                );
        }
        let (name, about) = self.typed(cx);
        let dirty = (name, about, self.picture.clone()) != self.before;
        Dialog::new("save-template", "Save as Template", &self.held)
            .width(Width::Medium)
            .dirty(dirty)
            .busy(self.busy)
            .text("New workflows can start from it: it is listed under Yours in Templates and on the Start page.")
            .child(self.field("Name", &self.name).children(self.problem_line(About::Name)))
            .child(self.field("Description", &self.about))
            .child(self.picture_field(cx))
            .children(self.problem_line(About::Saving))
            .first(self.name.focus_handle(cx))
            .cancel("Cancel", |_, window, cx| close(window, cx))
            .main(
                if self.busy { "Saving…" } else { "Save" },
                true,
                cx.listener(|this, _: &(), window, cx| this.save(false, window, cx)),
            )
    }
}

#[cfg(test)]
impl SaveTemplate {
    /// Types into the fields, in place of what they hold.
    pub(crate) fn fill(&mut self, name: &str, about: &str, window: &mut Window, cx: &mut Context<Self>) {
        for (field, text) in [(&self.name, name), (&self.about, about)] {
            let text = text.to_owned();
            field.update(cx, |f, cx| f.set_value(text, window, cx));
        }
        cx.notify();
    }

    pub(crate) fn pick(&mut self, picture: Option<PathBuf>, cx: &mut Context<Self>) {
        self.show(picture, cx);
    }

    /// The name in its field, the picture, the problem said, and the template it asks to replace.
    pub(crate) fn state(&self, cx: &App) -> (String, Option<PathBuf>, Option<String>, Option<String>) {
        let problem = self.problem.as_ref().map(|(_, text)| text.clone());
        (self.typed(cx).0, self.picture.clone(), problem, self.taken.clone())
    }
}
