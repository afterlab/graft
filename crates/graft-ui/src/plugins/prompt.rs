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

use crate::rt;
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, key_value, modal, text_button};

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
    focus: FocusHandle,
}

impl PluginPrompt {
    pub fn new(
        engine: Arc<LocalEngine>,
        graph: GraphDoc,
        title: String,
        check: PluginCheck,
        cx: &mut Context<Self>,
    ) -> Self {
        Self {
            engine,
            graph,
            title,
            check,
            status: None,
            busy: false,
            focus: cx.focus_handle(),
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
        let n = self.check.needs.len();
        let mut body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(div().type_role(tk::TypeRole::Title).child(format!("{} needs {n} plugin{} that {} not installed as it records", self.title, if n == 1 { "" } else { "s" }, if n == 1 { "is" } else { "are" })))
            .child(div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Muted)).child("Install fetches exactly these commits (the plugin store keeps every version side by side)."));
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
            body = body.child(card);
        }
        body = body.child(div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Warn)).child("A plugin runs its own code with your permissions. Install only what you trust."));
        if let Some((text, ink)) = self.status.clone() {
            body = body.child(
                div()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(ink))
                    .child(text),
            );
        }
        let can = self.installable() && !self.busy;
        body = body.child(
            div()
                .flex()
                .justify_end()
                .gap(theme::px_space(tk::Space::S))
                .child(
                    text_button("plugin-prompt-later", "Not now", false, true)
                        .border_1()
                        .border_color(theme::color(tk::ColorRole::Border))
                        .on_click(cx.listener(|_, _, _, cx| {
                            cx.emit(PromptEvent::Closed {
                                installed: Vec::new(),
                            })
                        })),
                )
                .child(
                    text_button("plugin-prompt-install", "Install", true, can)
                        .border_1()
                        .border_color(theme::color(tk::ColorRole::Accent))
                        .on_click(cx.listener(|this, _, _, cx| this.install(cx))),
                ),
        );
        modal("plugin-prompt", 2.4, body).track_focus(&self.focus)
    }
}
