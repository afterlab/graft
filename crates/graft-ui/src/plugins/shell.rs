//! The shell's side: opening and closing the Plugins window, and the missing-plugins prompt after a
//! workflow opens.

use gpui_kit::*;
use std::sync::Arc;

use super::{PluginPrompt, PluginsEvent, PluginsWindow, PromptEvent};
use crate::bridge::Severity;
use crate::shell::Shell;

impl Shell {
    /// Window > Plugins.
    pub(crate) fn show_plugins(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.plugins_window.is_some() {
            return;
        }
        let engine = self.bridge.read(cx).engine().cloned();
        let dialog = cx.new(|cx| PluginsWindow::new(engine, window, cx));
        cx.subscribe_in(
            &dialog,
            window,
            |this, _, event: &PluginsEvent, window, cx| match event {
                PluginsEvent::Closed => this.close_plugins(window, cx),
                PluginsEvent::Reload => this.reload_plugins(cx),
                PluginsEvent::Raw(line) => this.bridge.update(cx, |b, cx| {
                    b.note(Severity::Error, "plugins", line.clone(), cx)
                }),
                PluginsEvent::Help(help) => {
                    this.close_plugins(window, cx);
                    window.dispatch_action(help.action(), cx);
                }
            },
        )
        .detach();
        // The Python setup that ends while the window is open changes what it says of the environments.
        let mut setting_up = self.setup.read(cx).is_running();
        dialog.update(cx, |_, cx| {
            cx.observe(&self.setup, move |this, setup, cx| {
                let now = setup.read(cx).is_running();
                if setting_up && !now {
                    this.refresh();
                    cx.notify();
                }
                setting_up = now;
            })
            .detach();
        });
        self.plugins_window = Some(dialog);
        cx.notify();
    }

    pub(crate) fn close_plugins(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.plugins_window = None;
        self.focus_canvas(window, cx);
        cx.notify();
    }

    /// A dev preset for the screenshots: the Plugins window with a source typed in and its versions listed.
    #[cfg(feature = "dev")]
    pub fn preset_plugins(
        &mut self,
        source: Option<String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.show_plugins(window, cx);
        if let (Some(source), Some(dialog)) = (source, self.plugins_window.clone()) {
            dialog.update(cx, |d, cx| {
                d.preset_source(&source, window, cx);
                d.list_versions(cx);
            });
        }
    }

    /// After a workflow opens: when it records plugins that are missing or different, one prompt.
    pub(crate) fn check_workflow_plugins(
        &mut self,
        graph: Arc<graft_graph::GraphDoc>,
        title: String,
        cx: &mut Context<Self>,
    ) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            return;
        };
        let check = engine.check_requires(&graph.requires);
        if check.needs.is_empty() {
            return;
        }
        tracing::info!(
            "{title}: {} plugin(s) missing or different: {}",
            check.needs.len(),
            check
                .needs
                .iter()
                .map(|n| n.name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
        let prompt = cx.new(|_| PluginPrompt::new(engine, (*graph).clone(), title, check));
        cx.subscribe(&prompt, |this, _, event: &PromptEvent, cx| {
            let PromptEvent::Closed { installed } = event;
            this.plugin_prompt = None;
            if !installed.is_empty() {
                let text = format!("Installed {}", installed.join(", "));
                this.graph_do(cx, |c, cx| c.tell(text, cx));
            }
            cx.notify();
        })
        .detach();
        self.plugin_prompt = Some(prompt);
        cx.notify();
    }
}
