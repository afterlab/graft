//! "Make your first picture": the card that takes somebody who has just installed Graft to a picture. It names one model
//! that this PC holds, says what is still to come (Python, the model) with its size, gets all of it with one button, and
//! shows how far it is. It goes for good with "Not now", and once there is something of one's own to go on with.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{
    EngineApi as _, Fit, GraphSource, ModelCardInfo, Preparation, PrepareFileState, PreparePlan,
    PrepareRequest, PrepareState,
};
use graft_graph::Origin;
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use super::cards::{art_picture, inner_round, link_text};
use super::screen::{StartEvent, StartScreen};
use super::sections::Section;
use crate::gallery::cover::still;
use crate::icons::{Icon, icon};
use crate::models::controls::{bar, press_button, small};
use crate::models::{downloads, words};
use crate::pick_list::{Item, dropdown};
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button};

/// The models for a first picture, the best first: quick, and good without knowing how to ask. The last is the one that
/// runs almost anywhere.
const GOOD: [&str; 3] = ["z-image-turbo", "sdxl", "sd-1-5"];

#[derive(Default)]
pub(super) struct First {
    /// The card the user chose, else the recommended one.
    chosen: Option<String>,
    /// What the workflow of a card still needs.
    plan: Option<(String, Result<PreparePlan, String>)>,
    asking: Option<String>,
}

pub(super) fn key_of(card: &ModelCardInfo) -> String {
    format!("{}/{}", card.plugin, card.id)
}

/// The workflow the version for this PC is tried with.
pub(super) fn template_of(card: &ModelCardInfo) -> Option<&str> {
    card.versions.get(card.recommended)?.template.as_deref()
}

fn fit_of(card: &ModelCardInfo) -> Option<Fit> {
    Some(card.versions.get(card.recommended)?.fit)
}

/// The models that make a picture from words.
pub(super) fn choices<'a>(
    cards: &'a [ModelCardInfo],
    section_of: &dyn Fn(&str) -> Option<Section>,
) -> Vec<&'a ModelCardInfo> {
    let fits = |c: &&ModelCardInfo| {
        c.section == "pictures" && template_of(c).and_then(section_of) == Some(Section::Pictures)
    };
    cards.iter().filter(fits).collect()
}

/// One that is here already; else the best that fits the card; without a graphics card, or with a small one, the lightest.
pub(super) fn recommended<'a>(choices: &[&'a ModelCardInfo]) -> Option<&'a ModelCardInfo> {
    let good = || GOOD.iter().filter_map(|id| choices.iter().find(|c| c.id == *id));
    let here = good().find(|c| c.ready).or(choices.iter().find(|c| c.ready));
    let free = || good().filter(|c| !c.needs_token);
    let fits = free().find(|c| matches!(fit_of(c), Some(Fit::Fits | Fit::Processor)));
    here.or(fits).or(free().next_back()).or(choices.first()).copied()
}

/// Where the two things a run needs stand.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Steps {
    pub python: Step,
    pub model: Step,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Step {
    /// Still to come, with its size.
    Open(u64),
    /// "42%", "Waiting".
    Going(String),
    Stopped,
    Done,
}

impl Steps {
    pub fn of_plan(plan: &PreparePlan) -> Self {
        let left: u64 = plan.downloads.iter().filter(|d| d.chosen).map(|d| d.left_bytes).sum();
        Self {
            python: plan.python.as_ref().map_or(Step::Done, |p| Step::Open(p.bytes)),
            model: if left > 0 { Step::Open(left) } else { Step::Done },
        }
    }

    /// While it is fetched.
    pub fn of(p: &Preparation) -> Self {
        use PrepareFileState as F;
        let step = |files: &[&graft_core::PrepareFile]| {
            if files.iter().all(|f| f.state == F::Done) {
                return Step::Done;
            }
            if files.iter().any(|f| f.state == F::Failed) {
                return Step::Stopped;
            }
            let done: u64 = files.iter().map(|f| f.done_bytes).sum();
            let all: u64 = files.iter().map(|f| f.bytes).sum();
            match files.iter().all(|f| f.state == F::Waiting) && done == 0 {
                true => Step::Going("Waiting".into()),
                // Files arrive whole before the last ones are checked.
                false => Step::Going(format!("{}%", words::percent(done, all).min(99))),
            }
        };
        Self {
            python: step(&p.python.iter().collect::<Vec<_>>()),
            model: step(&p.files.iter().collect::<Vec<_>>()),
        }
    }
}

impl StartScreen {
    /// Whether the card is on the page: until "Not now", or until there is a workflow to go on with (what it is getting
    /// stays in sight).
    pub(super) fn first_shown(&self, cx: &App) -> bool {
        if self.library.cards.is_empty() || self.store.no_first_picture() {
            return false;
        }
        self.recent.is_empty() || self.first_card().is_some_and(|c| self.getting(c, cx).is_some())
    }

    /// The card is on the page with Python still to come: its button gets it, or it is on its way.
    pub fn sets_up_python(&self, cx: &App) -> bool {
        let Some(card) = self.first_card().filter(|_| self.first_shown(cx)) else { return false };
        let steps = match (self.getting(card, cx), &self.first.plan) {
            (Some(p), _) => Some(Steps::of(&p)),
            (None, Some((key, Ok(plan)))) if *key == key_of(card) => Some(Steps::of_plan(plan)),
            _ => None,
        };
        steps.is_some_and(|s| !matches!(s.python, Step::Done | Step::Stopped))
    }

    pub(super) fn first_card(&self) -> Option<&ModelCardInfo> {
        let choices = self.first_choices();
        let chosen = self.first.chosen.as_deref();
        let chosen = choices.iter().find(|c| Some(key_of(c).as_str()) == chosen);
        chosen.copied().or_else(|| recommended(&choices))
    }

    fn first_choices(&self) -> Vec<&ModelCardInfo> {
        choices(&self.library.cards, &|name| {
            self.templates.iter().find(|t| t.name == name).map(|t| Section::of(&t.tags))
        })
    }

    /// What fetches this card now, or stopped on the way.
    fn getting(&self, card: &ModelCardInfo, cx: &App) -> Option<Preparation> {
        let key = key_of(card);
        let all = self.bridge.read(cx).downloads().iter().rev();
        let mut open = all.filter(|p| !matches!(p.state, PrepareState::Done | PrepareState::Cancelled));
        open.find(|p| p.card.as_deref() == Some(key.as_str())).cloned()
    }

    fn first_request(&self, card: &ModelCardInfo) -> Option<PrepareRequest> {
        let name = template_of(card)?;
        let template = self.templates.iter().find(|t| t.name == name)?;
        Some(PrepareRequest {
            source: GraphSource::Graph { graph: template.new_document() },
            origin: Origin::Ui,
            skip: Vec::new(),
            instead: Vec::new(),
            then_run: false,
            turn: None,
            approvals: Vec::new(),
            asked: true,
            card: Some(key_of(card)),
        })
    }

    /// Asks what the chosen model still needs, unless that is known.
    pub(super) fn plan_first(&mut self, cx: &mut Context<Self>) {
        if !self.first_shown(cx) {
            return;
        }
        let Some(card) = self.first_card() else { return };
        let key = key_of(card);
        let known = self.first.plan.as_ref().is_some_and(|(k, _)| *k == key);
        if known || self.first.asking.as_ref() == Some(&key) {
            return;
        }
        let (Some(engine), Some(request)) = (self.bridge.read(cx).engine().cloned(), self.first_request(card)) else {
            return;
        };
        self.first.asking = Some(key.clone());
        crate::rt::call(
            cx,
            async move { engine.prepare_plan(request).await.map_err(|e| e.to_string()) },
            move |this, plan, cx| {
                if this.first.asking.as_ref() == Some(&key) {
                    this.first.asking = None;
                    this.first.plan = Some((key, plan));
                    cx.notify();
                }
            },
        );
    }

    #[cfg(test)]
    pub fn know_plan(&mut self, key: String, plan: Result<PreparePlan, String>, cx: &mut Context<Self>) {
        self.first.plan = Some((key, plan));
        cx.notify();
    }

    /// What is installed changed.
    pub(super) fn forget_plan(&mut self) {
        self.first.plan = None;
        self.first.asking = None;
    }

    fn get_ready(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(card) = self.first_card() else { return };
        if let Some(request) = self.first_request(card) {
            downloads::prepare(request, card.title.clone(), window, cx);
        }
    }

    /// `write`: everything is here, and the prompt is next.
    fn open_first(&mut self, write: bool, cx: &mut Context<Self>) {
        let name = self.first_card().and_then(template_of);
        if let Some(graph) = name.and_then(|name| self.from_template(name, cx)) {
            cx.emit(StartEvent::First { graph, write });
        }
    }

    pub(super) fn first_picture(&self, width: Pixels, window: &Window, cx: &mut Context<Self>) -> Option<Div> {
        let card = self.first_card()?;
        let version = card.versions.get(card.recommended)?;
        let getting = self.getting(card, cx);
        let key = key_of(card);
        let plan = self.first.plan.as_ref().filter(|(k, _)| *k == key).map(|(_, p)| p);
        let steps = match (&getting, plan) {
            (Some(p), _) => Some(Steps::of(p)),
            (None, Some(Ok(plan))) => Some(Steps::of_plan(plan)),
            _ => None,
        };
        let ready = steps.as_ref().is_some_and(|s| s.python == Step::Done && s.model == Step::Done);
        let why = match version.fit {
            Fit::Processor => "Graft found no NVIDIA graphics card. It works without one, but a picture takes minutes.".to_owned(),
            Fit::NoCard => "Graft found no NVIDIA graphics card, and this model needs one.".to_owned(),
            _ if version.why.is_empty() => String::new(),
            _ => {
                let mut letters = version.why.chars();
                let first = letters.next().map(|c| c.to_uppercase().to_string());
                format!("{}{}.", first.unwrap_or_default(), letters.as_str())
            }
        };
        let about = format!("With {}: {}. {why}", card.title, lower_first(&card.summary));
        let line = |n: usize, text: String, step: Option<&Step>| {
            let done = step == Some(&Step::Done);
            let state = match step {
                Some(Step::Open(bytes)) => (size_label(*bytes), tk::ColorRole::Muted),
                Some(Step::Going(how)) => (how.clone(), tk::ColorRole::Muted),
                Some(Step::Stopped) => ("Stopped".into(), tk::ColorRole::Error),
                Some(Step::Done) => ("Ready".into(), tk::ColorRole::Ok),
                None => (String::new(), tk::ColorRole::Muted),
            };
            let mark = div()
                .size(theme::px_size(tk::Size::Icon))
                .flex_none()
                .flex()
                .items_center()
                .justify_center()
                .rounded(theme::px_radius(tk::Radius::Full))
                .border_1()
                .border_color(theme::color(if done { tk::ColorRole::Ok } else { tk::ColorRole::BorderHover }))
                .type_role(tk::TypeRole::UiSmallStrong)
                .text_color(theme::color(tk::ColorRole::Muted))
                .map(|d| match done {
                    true => d.child(icon(Icon::Check, tk::Size::IconSmall, tk::ColorRole::Ok)),
                    false => d.child(n.to_string()),
                });
            let said = SharedString::from(match state.0.is_empty() {
                true => format!("{n}. {text}"),
                false => format!("{n}. {text}: {}", state.0),
            });
            div()
                .id(("first-step", n))
                .role(Role::ListItem)
                .aria_label(said)
                .min_h(theme::px_size(tk::Size::ListRow))
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(mark)
                .child(div().flex_1().min_w_0().child(text))
                .child(div().flex_none().type_role(tk::TypeRole::Value).text_color(theme::color(state.1)).child(state.0))
        };
        // The size is that of the version for this PC.
        let parts = match card.versions.len() > 1 {
            true => format!("{} ({}) and its parts", card.title, version.label),
            false => format!("{} and its parts", card.title),
        };
        let list = div()
            .id("first-steps")
            .role(Role::List)
            .aria_label("What is needed")
            .flex()
            .flex_col()
            .child(line(1, "Python for Graft".into(), steps.as_ref().map(|s| &s.python)))
            .child(line(2, parts, steps.as_ref().map(|s| &s.model)))
            .child(line(3, "Write what you want to see and press Run".into(), None));
        let open = |label: &'static str, kind, cx: &mut Context<Self>| {
            button("first-open", label, kind, true).on_click(cx.listener(move |this, _, _, cx| this.open_first(ready, cx)))
        };
        let actions = div().flex().flex_wrap().items_center().gap(theme::px_space(tk::Space::S));
        let actions = match (&getting, plan) {
            (Some(p), _) => {
                let standing = words::standing(p);
                actions
                    .child(open("Open the workflow", ButtonKind::Secondary, cx))
                    .children(standing.presses.into_iter().map(|press| press_button(p, press)))
            }
            _ if ready => actions.child(open("Write what you want to see", ButtonKind::Primary, cx)),
            (None, Some(Ok(plan))) => {
                // The rows over it say the same two sizes one by one.
                let python = if plan.python.is_some() { " with Python" } else { "" };
                let label = format!("Get it ready ({}{python})", size_label(plan.download_bytes));
                actions.child(
                    button("first-get", label, ButtonKind::Primary, true)
                        .on_click(cx.listener(|this, _, window, cx| this.get_ready(window, cx))),
                )
            }
            // It could not be found out: the workflow itself says what is missing.
            (None, Some(Err(_))) => actions.child(open("Open the workflow", ButtonKind::Primary, cx)),
            (None, None) => actions.child(button("first-wait", "Looking at this PC…", ButtonKind::Primary, false)),
        };
        let actions = actions.when(getting.is_none(), |d| {
            d.child(self.other_models(&key, cx)).child(div().flex_1()).child(
                link_text("first-not-now", "Not now", tk::ColorRole::Muted).on_click(cx.listener(|this, _, window, cx| {
                    this.store.hide_first_picture();
                    window.focus(&this.focus, cx);
                    cx.notify();
                })),
            )
        });
        let progress = getting.as_ref().map(|p| {
            let standing = words::standing(p);
            div()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xs))
                .children(standing.bar.map(|ink| bar(p, ink)))
                .child(
                    div()
                        .flex()
                        .flex_wrap()
                        .justify_between()
                        .gap_x(theme::px_space(tk::Space::M))
                        .child(small(standing.line, standing.ink))
                        .child(small(words::sizes(p), tk::ColorRole::Muted)),
                )
        });
        let text = div()
            .flex_1()
            .min_w_0()
            .p(theme::px_space(tk::Space::Xl))
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(div().id("first-title").role(Role::Heading).type_role(tk::TypeRole::PageTitle).child("Make your first picture"))
                    .child(div().text_color(theme::color(tk::ColorRole::Muted)).child(about)),
            )
            .child(list)
            .children(progress)
            .child(actions);
        let art = self.library.art.get(&card.id).filter(|_| width >= theme::scaled(tk::start::HERO));
        let picture = art.map(|art| {
            // As tall as the words beside it.
            let wide = width * 5.0 / 11.0;
            let round = Corners { top_left: inner_round(), bottom_left: inner_round(), ..Corners::default() };
            still(art_picture(art, size(wide, wide * tk::library::COVER_RATIO), round), window, cx).h_auto()
        });
        Some(crate::models::controls::card().flex_row().bg(theme::color(tk::ColorRole::Surface)).children(picture).child(text))
    }

    /// The model in use, and the others that make pictures from words.
    fn other_models(&self, key: &str, cx: &mut Context<Self>) -> Div {
        let choices = self.first_choices();
        let keys: Vec<String> = choices.iter().map(|c| key_of(c)).collect();
        let python = self.python_left(cx);
        let items = choices.iter().map(|c| {
            let version = c.versions.get(c.recommended);
            let size = if c.ready { "Installed".to_owned() } else { words::card_size(c, python) };
            let fit = version.map(|v| v.fit).filter(|fit| *fit != Fit::Fits);
            let detail = match fit {
                Some(fit) => format!("{size}, {}", lower_first(words::fit(fit))),
                None => size,
            };
            Item::new(c.title.clone()).detail(detail).words(c.summary.clone()).on(key_of(c) == key)
        });
        let view = cx.entity().downgrade();
        div().flex_none().child(dropdown("first-model", "Model", items.collect(), move |i, _, cx| {
            let key = keys.get(i).cloned();
            view.update(cx, |this, cx| {
                this.first.chosen = key;
                this.forget_plan();
                this.plan_first(cx);
                cx.notify();
            })
            .ok();
        }))
    }
}

/// "Photos and pictures" inside a sentence is "photos and pictures"; "SDXL" stays.
fn lower_first(text: &str) -> String {
    let mut letters = text.chars();
    match (letters.next(), letters.clone().next()) {
        (Some(a), Some(b)) if b.is_lowercase() => a.to_lowercase().chain(letters).collect(),
        _ => text.to_owned(),
    }
}
