//! The prompt shown when an opened workflow records plugins (`requires.plugins`) that are missing or
//! installed at another commit: one list (from where, which version, what is installed now) and Install, which installs
//! exactly those commits. Graft's own plugins are never among them. "Not now" leaves the workflow open as it is.

use gpui_kit::*;
use graft_core::{
    EngineApi, GraphSource, LocalEngine, NeedState, PluginCheck, PluginNeed, PluginSync,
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
            graph: GraphSource::graph(graph),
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

/// Where Graft gets it; none when the workflow does not say.
fn from(need: &PluginNeed) -> Option<String> {
    let place = !matches!(need.source.as_str(), "" | "local");
    place.then(|| need.address())
}

/// The version, with the start of its commit: a tag can be moved, a commit cannot.
fn version(version: &str, commit: Option<&str>) -> String {
    match commit {
        Some(commit) => format!(
            "{version} ({})",
            commit.chars().take(12).collect::<String>()
        ),
        None => version.to_owned(),
    }
}

/// What to do about a plugin Graft cannot get from what the workflow says.
fn by_hand(need: &PluginNeed) -> &'static str {
    match need.source.as_str() {
        "local" => {
            "It was a folder on the computer that made this workflow. Get that folder from its author and add it in Plugins."
        }
        "" => {
            "The workflow does not say where it comes from. Ask its author, then add it in Plugins."
        }
        _ => "The workflow does not say which version exactly. Add it in Plugins.",
    }
}

impl Render for PluginPrompt {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let held = self.held.clone();
        let n = self.check.needs.len();
        let plugins = match n {
            1 => "a plugin".to_owned(),
            n => format!("{n} plugins"),
        };
        let missing = |need: &PluginNeed| need.state == NeedState::Missing;
        let title = match self.check.needs.iter().any(missing) {
            true => format!("{} needs {plugins} you do not have", self.title),
            false => format!("{} was made with another version of {plugins}", self.title),
        };
        let mut cards = Vec::new();
        for need in &self.check.needs {
            let state = match need.state {
                NeedState::Missing => chip("not installed", tk::ColorRole::Error),
                NeedState::Different => chip("another version", tk::ColorRole::Warn),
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
                .children(from(need).map(|from| key_value("From", from)))
                .child(key_value(
                    "Version",
                    version(&need.version, need.commit.as_deref()),
                ));
            if need.state == NeedState::Different {
                let now = need.installed_version.as_deref().unwrap_or_default();
                card = card.child(key_value(
                    "You have",
                    version(now, need.installed_commit.as_deref()),
                ));
            }
            let note = match (&need.install, need.in_store) {
                (None, _) => Some((by_hand(need).to_owned(), tk::ColorRole::Warn)),
                (Some(_), true) => Some((
                    "This version is on this PC already: nothing is downloaded.".to_owned(),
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
        let installs = self.installable();
        let text = match installs {
            true => {
                "The workflow is open and nothing in it is lost. Install gets exactly the versions it was made with; other versions you have stay."
            }
            false => {
                "The workflow is open and nothing in it is lost. Its nodes of these plugins run when the plugins are there."
            }
        };
        held.map(|held| {
            let dialog = Dialog::new("plugin-prompt", title, &held)
                .width(Width::Large)
                .text(text)
                .children(cards)
                .children(installs.then(|| line(warning.to_owned(), tk::ColorRole::Warn)))
                .children(self.status.clone().map(|(text, ink)| line(text, ink)))
                .cautious(true)
                .busy(self.busy)
                .cancel(
                    "Not now",
                    cx.listener(|_, _: &(), _, cx| {
                        cx.emit(PromptEvent::Closed {
                            installed: Vec::new(),
                        })
                    }),
                );
            match installs {
                true => dialog.main(
                    "Install",
                    true,
                    cx.listener(|this, _: &(), _, cx| this.install(cx)),
                ),
                false => dialog.main(
                    "Open Plugins",
                    true,
                    cx.listener(|_, _: &(), window, cx| {
                        cx.emit(PromptEvent::Closed {
                            installed: Vec::new(),
                        });
                        window.dispatch_action(Box::new(crate::actions::ShowPlugins), cx);
                    }),
                ),
            }
        })
        .map_or_else(|| div().into_any_element(), IntoElement::into_any_element)
    }
}

#[cfg(test)]
mod tests {
    use super::{PluginNeed, from};

    fn need(source: &str, url: Option<&str>) -> PluginNeed {
        let need = serde_json::json!({
            "name": "known.plugin", "state": "missing", "source": source, "version": "v1.0.0", "url": url, "in_store": false
        });
        serde_json::from_value(need).expect("a need")
    }

    #[test]
    fn the_prompt_names_the_address_a_plugin_is_fetched_from() {
        let named = |source, url| from(&need(source, url)).unwrap_or_default();
        let known = "github.com/known/plugin";
        assert_eq!(named(known, None), known);
        assert_eq!(named(known, Some("https://github.com/known/plugin")), known);
        let other = "https://other.example/x";
        assert_eq!(named(known, Some(other)), other);
        assert_eq!(
            named("github.com/known/plugin//sub", Some(other)),
            format!("{other}//sub")
        );
        assert_eq!(from(&need("local", None)), None);
    }
}
