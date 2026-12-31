//! The prompt shown when an opened workflow records plugins (`requires.plugins`) that are missing or
//! installed at another commit: one list (repository, version, commit, what is installed now) and
//! Install, which installs exactly those commits. "Not now" leaves the workflow open as it is.

use gpui_kit::*;
use graft_core::{
    EngineApi, GraphSource, LocalEngine, NeedState, PluginCheck, PluginSync,
    graph::{GraphDoc, Origin},
};
use graft_tokens as tk;
use std::sync::Arc;

use crate::dialog::{Dialog, Held, Width};
use crate::rt;
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, key_value};

pub enum PromptEvent {
    /// Closed; `installed` names what was installed.
    Closed { installed: Vec<String> },
}

impl EventEmitter<PromptEvent> for PluginPrompt {}

pub struct PluginPrompt {
    engine: Arc<LocalEngine>,
    graph: GraphDoc,
    title: String,
    check: PluginCheck,
    status: Option<(String, tk::ColorRole)>,
    busy: bool,
    /// Made by the shell, which gives the keyboard back when the prompt is gone.
    pub held: Option<Held>,
}

impl PluginPrompt {
    pub fn new(
        engine: Arc<LocalEngine>,
        graph: GraphDoc,
        title: String,
        check: PluginCheck,
    ) -> Self {
        Self {
            engine,
            graph,
            title,
            check,
            status: None,
            busy: false,
            held: None,
        }
    }

    fn installable(&self) -> bool {
        self.check.needs.iter().any(|n| n.install.is_some())
    }

    pub fn install(&mut self, cx: &mut Context<Self>) {
        if self.busy || !self.installable() {
            return;
        }
        self.busy = true;
        self.status = Some(("Installing…".into(), tk::ColorRole::Muted));
        cx.notify();
        let (engine, graph) = (self.engine.clone(), self.graph.clone());
        let req = PluginSync {
            graph: GraphSource::Graph { graph },
            approved: true,
            origin: Origin::Ui,
        };
        rt::call(
            cx,
            async move { engine.sync_plugins(req).await },
            |this, result, cx| {
                this.busy = false;
                match result {
                    Ok(report) if report.remaining.needs.is_empty() => {
                        let installed = report
                            .installed
                            .iter()
                            .map(|p| format!("{} {}", p.name, p.version))
                            .collect();
                        cx.emit(PromptEvent::Closed { installed });
                    }
                    Ok(report) => {
                        let failed = report
                            .failed
                            .iter()
                            .map(|(n, why)| format!("{n}: {why}"))
                            .collect::<Vec<_>>()
                            .join("; ");
                        this.check = report.remaining;
                        this.status = Some((
                            if failed.is_empty() {
                                "Some plugins could not be installed.".into()
                            } else {
                                failed
                            },
                            tk::ColorRole::Error,
                        ));
                        cx.notify();
                    }
                    Err(e) => {
                        this.status = Some((format!("Not installed: {e}"), tk::ColorRole::Error));
                        cx.notify();
                    }
                }
            },
        );
    }
}

fn short(c: Option<&str>) -> String {
    c.map_or_else(|| "-".to_owned(), |c| c.to_owned())
}

impl Render for PluginPrompt {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let held = self.held.clone();
        let n = self.check.needs.len();
        let title = format!(
            "{} needs {n} plugin{} that {} not installed as it records",
            self.title,
            if n == 1 { "" } else { "s" },
            if n == 1 { "is" } else { "are" }
        );
        let mut cards = Vec::new();
        for need in &self.check.needs {
            let state = match need.state {
                NeedState::Missing => chip("missing", tk::ColorRole::Error),
                NeedState::Different => chip("different version installed", tk::ColorRole::Warn),
            };
            let mut card = div()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::Xxs))
                .p(theme::px_space(tk::Space::S))
                .rounded(theme::px_radius(tk::Radius::Medium))
                .border_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::S))
                        .child(
                            div()
                                .type_role(tk::TypeRole::UiSmallStrong)
                                .child(need.name.clone()),
                        )
                        .child(state),
                )
                .child(key_value("Repository", need.source.clone()))
                .child(key_value("Version", need.version.clone()))
                .child(key_value("Commit", short(need.commit.as_deref())));
            if need.state == NeedState::Different {
                card = card.child(key_value(
                    "Installed now",
                    format!(
                        "{} ({})",
                        need.installed_version.clone().unwrap_or_default(),
                        short(need.installed_commit.as_deref())
                    ),
                ));
            }
            let note = match (&need.install, need.in_store) {
                (None, _) => Some((need.why_manual(), tk::ColorRole::Warn)),
                (Some(_), true) => Some((
                    "Already in the plugin store: no download.".to_owned(),
                    tk::ColorRole::Muted,
                )),
                (Some(_), false) => None,
            };
            if let Some((text, ink)) = note {
                card = card.child(
                    div()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(ink))
                        .child(text),
                );
            }
            cards.push(card);
        }
        let line =
            |text: String, ink: tk::ColorRole| div().text_color(theme::color(ink)).child(text);
        let warning =
            "A plugin runs its own code with your permissions. Install only what you trust.";
        held.map(|held| {
            Dialog::new("plugin-prompt", title, &held)
                .width(Width::Large)
                .text("Install fetches exactly these commits (the plugin store keeps every version side by side).")
                .children(cards)
                .child(line(warning.to_owned(), tk::ColorRole::Warn))
                .children(self.status.clone().map(|(text, ink)| line(text, ink)))
                .cautious(true)
                .busy(self.busy)
                .cancel("Not now", cx.listener(|_, _: &(), _, cx| cx.emit(PromptEvent::Closed { installed: Vec::new() })))
                .main("Install", self.installable(), cx.listener(|this, _: &(), _, cx| this.install(cx)))
        })
        .map_or_else(|| div().into_any_element(), IntoElement::into_any_element)
    }
}
