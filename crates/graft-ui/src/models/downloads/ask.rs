//! The one way to download, from every place: [`download`] and [`prepare`] ask at most one question, and only when there
//! is something to say: the licence keeps something back, a token is missing, or the disk is short. Size and licence
//! stand beside the button that was pressed. The rest is the engine's list (`EngineBridge::downloads`).

use gpui_kit::*;
use graft_core::{
    DownloadRequest, EngineApi as _, Preparation, PrepareAction, PrepareHelp, PreparePlan,
    PrepareProblem, PrepareRequest,
};
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use super::get;
use crate::bridge::Severity;
use crate::dialog::{self, Ask, Dialog, Held, Width};
use crate::models::controls::{link, small, table, table_row, token_note};
use crate::models::words::{self, Press};
use crate::prefs::Page;

/// What a yes starts.
enum Start {
    Models(DownloadRequest),
    Workflow(Box<PrepareRequest>),
}

/// Download, of a model or a link.
pub(crate) fn download(req: DownloadRequest, window: &mut Window, cx: &mut App) {
    let Some(engine) = get::engine(cx) else {
        return say(get::NO_ENGINE.into(), cx);
    };
    let title = req.title.clone();
    let asked = async move {
        let plan = engine.offer_download(&req).await;
        (plan, Start::Models(req))
    };
    offer(asked, title, window, cx);
}

/// A model a pack declares, by its plugin and id.
pub(crate) fn declared(plugin: &str, model: &str, window: &mut Window, cx: &mut App) {
    let known = get::engine(cx).and_then(|e| {
        let mut all = e.declared_models().into_iter();
        all.find(|d| d.plugin == plugin && d.model.id == model)
    });
    let what = graft_core::DownloadWhat::Declared {
        plugin: plugin.to_owned(),
        model: model.to_owned(),
    };
    let title = known.as_ref().map(|d| d.model.title.clone());
    let title = title.unwrap_or_else(|| model.to_owned());
    let card = known.and_then(|d| Some(format!("{}/{}", d.plugin, d.card?)));
    let req = DownloadRequest {
        card,
        ..DownloadRequest::new(title, what)
    };
    download(req, window, cx);
}

/// Download all: everything a workflow needs.
pub(crate) fn prepare(req: PrepareRequest, title: String, window: &mut Window, cx: &mut App) {
    let Some(engine) = get::engine(cx) else {
        return say(get::NO_ENGINE.into(), cx);
    };
    let req = Box::new(PrepareRequest { asked: true, ..req });
    let asked = async move {
        let plan = engine.prepare_plan((*req).clone()).await;
        (plan, Start::Workflow(req))
    };
    offer(asked, title, window, cx);
}

fn offer(
    asked: impl Future<Output = (graft_core::Result<PreparePlan>, Start)> + Send + 'static,
    title: String,
    window: &mut Window,
    cx: &mut App,
) {
    let answer = crate::rt::spawn(asked);
    window
        .spawn(cx, async move |cx| {
            let Ok((plan, start)) = answer.recv().await else {
                return;
            };
            cx.update(|window, cx| match plan {
                Ok(plan) => match Concern::of(&plan) {
                    None => begin(start, cx),
                    Some(concern) => {
                        dialog::open(window, cx, |held, _, _| Question {
                            title,
                            plan,
                            concern,
                            start: Some(start),
                            held,
                        });
                    }
                },
                Err(e) => say(format!("{title} was not downloaded: {e}"), cx),
            })
            .ok();
        })
        .detach();
}

/// Starts it; the list shows it from now on.
fn begin(start: Start, cx: &mut App) {
    let Some(engine) = get::engine(cx) else {
        return;
    };
    let begun = async move {
        match start {
            Start::Models(req) => engine.start_download(req).map(|_| None),
            // The library opens the workflow when its files are here.
            Start::Workflow(req) => {
                let tried = req.card.is_some();
                let begun = engine.prepare(*req).await;
                begun.map(|p| tried.then_some(p.id))
            }
        }
    };
    let answer = crate::rt::spawn(begun);
    cx.spawn(async move |cx| {
        let Ok(done) = answer.recv().await else {
            return;
        };
        cx.update(|cx| {
            if let Ok(Some(id)) = &done {
                crate::models::library::try_it::asked(id, cx);
            }
            refresh(cx);
            if let Err(e) = done {
                say(e.to_string(), cx);
            }
        });
    })
    .detach();
}

/// The list as the engine has it now.
fn refresh(cx: &mut App) {
    if let Some(bridge) = get::bridge() {
        bridge.update(cx, |b, cx| b.refresh_downloads(cx));
    }
}

/// A sentence for the Log and over the canvas.
pub(crate) fn say(text: String, cx: &mut App) {
    if let Some(bridge) = get::bridge() {
        bridge.update(cx, |b, cx| {
            b.note(Severity::Warn, "models", text.clone(), cx)
        });
    }
    if let Some(view) = get::view() {
        view.update(cx, |_, cx| cx.emit(get::Said(text)));
    }
}

/// A button of a download was pressed.
pub(crate) fn press(p: &Preparation, press: &Press, window: &mut Window, cx: &mut App) {
    let page = |page: Page, window: &mut Window, cx: &mut App| {
        window.dispatch_action(Box::new(crate::actions::ShowPreferences { page }), cx)
    };
    match press {
        // Half a file is worth a question; nothing is lost when nothing has come.
        Press::Cancel if unfinished(p) > 0 => {
            let ask = Ask::danger(format!("Cancel {}?", p.title), "Cancel download")
                .no("Keep it")
                .text(format!(
                    "{} of unfinished files are deleted. Pause keeps them.",
                    size_label(unfinished(p))
                ));
            let id = p.id.clone();
            dialog::confirm(ask, window, cx, move |_, cx| {
                control(&id, PrepareAction::Cancel, cx)
            });
        }
        Press::Terms(url) => cx.open_url(url),
        Press::Token => page(Page::Models, window, cx),
        Press::Folder => {
            if let Some(view) = get::view() {
                view.update(cx, |get, cx| get.change_target(cx));
            }
        }
        Press::Network => page(Page::Network, window, cx),
        Press::Setup => window.dispatch_action(Box::new(crate::actions::ShowSetup), cx),
        other => {
            if let Some(action) = other.action() {
                control(&p.id, action, cx);
            }
        }
    }
}

/// What has come of files that are not whole: Cancel throws it away.
fn unfinished(p: &Preparation) -> u64 {
    let open = |f: &&graft_core::PrepareFile| f.state != graft_core::PrepareFileState::Done;
    p.files.iter().filter(open).map(|f| f.done_bytes).sum()
}

pub(crate) fn control(id: &str, action: PrepareAction, cx: &mut App) {
    let Some(engine) = get::engine(cx) else {
        return;
    };
    let _in = engine.handle().enter();
    if let Err(e) = engine.control_preparation(id, action) {
        say(e.to_string(), cx);
    }
    refresh(cx);
}

/// Pause all, Resume all.
pub(crate) fn control_all(action: PrepareAction, cx: &mut App) {
    if let Some(engine) = get::engine(cx) {
        engine.control_downloads(action);
        refresh(cx);
    }
}

/// Clear list: the finished and cancelled ones go off it. The files stay.
pub(crate) fn clear(cx: &mut App) {
    if let Some(engine) = get::engine(cx) {
        engine.clear_downloads();
        refresh(cx);
    }
}

/// A Hugging Face token was stored: what waited for one goes on.
pub(crate) fn token_stored(cx: &mut App) {
    let Some(engine) = get::engine(cx) else {
        return;
    };
    let waits = |p: &Preparation| {
        let mut files = p.files.iter();
        p.state == graft_core::PrepareState::Failed
            && files.any(|f| {
                let help = f.problem.as_ref().map(|p| &p.help);
                matches!(help, Some(PrepareHelp::Token { .. }))
            })
    };
    let all: Vec<Preparation> = engine.preparations().into_iter().filter(waits).collect();
    for p in all {
        control(&p.id, PrepareAction::Resume, cx);
    }
}

/// Why there is a question at all.
#[derive(Clone, Debug, PartialEq)]
enum Concern {
    /// It cannot start: no room, no network allowed.
    Blocked(PrepareProblem),
    /// Nothing of it comes without a token.
    Token { page: String },
    /// The licence keeps something back, or some of the files need a token.
    Licence,
}

impl Concern {
    fn of(plan: &PreparePlan) -> Option<Self> {
        let chosen: Vec<_> = plan.downloads.iter().filter(|d| d.chosen).collect();
        let needy: Vec<_> = chosen.iter().filter(|d| d.needs_token).collect();
        let blocked = plan.blocked.as_ref();
        let blocked = blocked.filter(|b| !matches!(b.help, PrepareHelp::Token { .. }));
        if let Some(blocked) = blocked {
            return Some(Self::Blocked(blocked.clone()));
        }
        if !needy.is_empty() && needy.len() == chosen.len() && plan.python.is_none() {
            let page = needy[0].page.clone();
            let page = page.unwrap_or_else(|| "https://huggingface.co".into());
            return Some(Self::Token { page });
        }
        let limits =
            |d: &&&graft_core::PrepareDownload| d.license.as_ref().is_some_and(words::has_limits);
        let notices = plan.python.iter().any(|p| !p.notices.is_empty());
        (!needy.is_empty() || notices || chosen.iter().any(|d| limits(&d))).then_some(Self::Licence)
    }
}

/// The question about a plan, for a picture or a test.
#[cfg(feature = "dev")]
pub(crate) fn show_question(title: String, plan: PreparePlan, window: &mut Window, cx: &mut App) {
    let Some(concern) = Concern::of(&plan) else {
        return;
    };
    dialog::open(window, cx, |held, _, _| Question {
        title,
        plan,
        concern,
        start: None,
        held,
    });
}

struct Question {
    title: String,
    plan: PreparePlan,
    concern: Concern,
    start: Option<Start>,
    held: Held,
}

impl Question {
    fn answer(&mut self, window: &mut Window, cx: &mut App) {
        dialog::close(window, cx);
        if let Some(start) = self.start.take() {
            begin(start, cx);
        }
    }
}

/// Every licence that keeps something back, once, with its page.
fn licences(plan: &PreparePlan) -> Vec<(String, Option<String>)> {
    let mut out: Vec<(String, Option<String>)> = Vec::new();
    let several = plan.downloads.iter().filter(|d| d.chosen).count() > 1;
    let mut seen = Vec::new();
    for d in plan.downloads.iter().filter(|d| d.chosen) {
        let Some(l) = d.license.as_ref().filter(|l| words::has_limits(l)) else {
            continue;
        };
        let said = match l.terms {
            // What nobody put in plain words goes by its name.
            None => format!("{}. {}", l.name, l.sentence()),
            Some(_) => l.sentence().to_owned(),
        };
        if !seen.contains(&said) {
            let page = l.url.clone().or_else(|| d.page.clone());
            // Among several files it says whose it is.
            let line = match several {
                true => format!("{}: {said}", d.title),
                false => format!("Licence: {said}"),
            };
            out.push((line, page));
            seen.push(said);
        }
    }
    out
}

/// "8.1 GB into /models. 120 GB are free there."
fn where_to(plan: &PreparePlan) -> String {
    let folder = plan.folder.display();
    let files = plan.downloads.iter().filter(|d| d.chosen);
    let size = size_label(files.map(|d| d.left_bytes).sum());
    match plan.free_bytes {
        Some(free) => format!("{size} into {folder}. {} are free there.", size_label(free)),
        None => format!("{size} into {folder}."),
    }
}

impl Render for Question {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let heading = match &self.concern {
            Concern::Blocked(p) if p.help == PrepareHelp::DownloadFolder => {
                format!("Not enough space for {}", self.title)
            }
            Concern::Blocked(_) => format!("{} cannot be downloaded now", self.title),
            Concern::Token { .. } => format!("{} needs your own access", self.title),
            Concern::Licence => format!("Download {}?", self.title),
        };
        let dialog = Dialog::new("download", heading, &self.held)
            .question()
            .width(Width::Medium)
            .cancel("Cancel", |_, window, cx| dialog::close(window, cx));
        let chosen: Vec<_> = self.plan.downloads.iter().filter(|d| d.chosen).collect();
        let row = |title: String, from: String, bytes: u64| {
            table_row()
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(div().child(title))
                        .child(small(from, tk::ColorRole::Muted)),
                )
                .child(small(size_label(bytes), tk::ColorRole::Muted))
        };
        let files = chosen
            .iter()
            .map(|d| row(d.title.clone(), d.source.clone(), d.left_bytes));
        let python = self.plan.python.as_ref().map(|p| {
            let what = "Graft's Python parts".to_owned();
            row(what, "Its nodes run with them".to_owned(), p.bytes)
        });
        let rows = table(files.chain(python));
        // What an environment brings along, with its licence.
        let python = self.plan.python.iter().flat_map(|p| p.notices.clone());
        let licences = licences(&self.plan).into_iter().enumerate();
        let licences = licences.map(|(ix, (said, page))| {
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap_x(crate::theme::px_space(tk::Space::S))
                .child(format!("{said}."))
                .children(page.map(|url| {
                    link(
                        ("download-licence", ix),
                        "Read the licence",
                        move |_, cx| cx.open_url(&url),
                    )
                }))
        });
        let settings = |page: Page| {
            move |_: &(), window: &mut Window, cx: &mut App| {
                dialog::close(window, cx);
                window.dispatch_action(Box::new(crate::actions::ShowPreferences { page }), cx);
            }
        };
        match self.concern.clone() {
            Concern::Blocked(p) => {
                let dialog = dialog.text(p.message);
                match p.help {
                    PrepareHelp::DownloadFolder => {
                        dialog.main("Change folder…", true, |_, window, cx| {
                            dialog::close(window, cx);
                            if let Some(view) = get::view() {
                                view.update(cx, |get, cx| get.change_target(cx));
                            }
                        })
                    }
                    PrepareHelp::Network => {
                        dialog.main("Network settings", true, settings(Page::Network))
                    }
                    _ => dialog,
                }
            }
            Concern::Token { page } => dialog
                .child(rows)
                .child(token_note(&self.title))
                .children(licences)
                .other("terms", "Open the terms", move |_, _, cx| {
                    cx.open_url(&page)
                })
                .main(
                    "Add token…",
                    true,
                    // It stands in the list from now on, and goes on once the token is there.
                    cx.listener(|this, _: &(), window, cx| {
                        this.answer(window, cx);
                        let page = Page::Models;
                        window.dispatch_action(
                            Box::new(crate::actions::ShowPreferences { page }),
                            cx,
                        );
                    }),
                ),
            Concern::Licence => {
                let needy = chosen.iter().filter(|d| d.needs_token);
                dialog
                    .child(rows)
                    .children(licences)
                    .children(needy.map(|d| token_note(&d.title)))
                    .children(python.map(|text| small(text, tk::ColorRole::Muted)))
                    .text(where_to(&self.plan))
                    .main(
                        format!("Download ({})", size_label(self.plan.download_bytes)),
                        true,
                        cx.listener(|this, _: &(), window, cx| this.answer(window, cx)),
                    )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;
    use graft_types::LicenseTerms;

    #[test]
    fn there_is_a_question_only_when_there_is_something_to_say() {
        let mut plan = graft_assistant::fake::prepare::plan();
        plan.python = None;
        plan.blocked = None;
        for d in &mut plan.downloads {
            d.needs_token = false;
            if let Some(l) = &mut d.license {
                l.terms = Some(LicenseTerms::Free);
            }
        }
        assert_eq!(Concern::of(&plan), None);
        let mut limits = plan.clone();
        for d in &mut limits.downloads {
            if let Some(l) = &mut d.license {
                l.terms = Some(LicenseTerms::Limits);
                l.plain = "Ask before commercial use".into();
            }
        }
        assert_eq!(Concern::of(&limits), Some(Concern::Licence));
        assert_eq!(licences(&limits).len(), 1, "one sentence is said once");
        let mut some = plan.clone();
        some.downloads[0].needs_token = true;
        assert_eq!(
            Concern::of(&some),
            Some(Concern::Licence),
            "the others go on"
        );
        for d in &mut some.downloads {
            d.needs_token = true;
        }
        assert!(matches!(Concern::of(&some), Some(Concern::Token { .. })));
        some.blocked = Some(PrepareProblem {
            help: PrepareHelp::DownloadFolder,
            message: "Not enough space".into(),
        });
        assert!(matches!(Concern::of(&some), Some(Concern::Blocked(_))));
    }
}
