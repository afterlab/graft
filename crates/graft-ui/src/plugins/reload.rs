//! Window > Reload Plugins: re-read the plugin folders, rebuild changed manifests, and say what changed
//! (a status line, the problems in the Log, and the Plugins window when it is open).

use gpui_kit::*;
use graft_core::{EngineApi, ReloadOptions, ReloadReport};
use graft_registry::Severity as Level;
use graft_tokens as tk;

use crate::bridge::Severity;
use crate::rt;
use crate::shell::Shell;

impl Shell {
    /// Window > Reload Plugins: re-read the plugin folders and rebuild changed manifests. Open workflows see
    /// the new node types when the engine announces the change.
    pub(crate) fn reload_plugins(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.tell("No engine is attached.", cx);
            return;
        };
        self.tell("Reloading plugins…", cx);
        rt::call(
            cx,
            async move { engine.reload_plugins(ReloadOptions::default()).await },
            |this, result, cx| match result {
                Ok(report) => this.reloaded(report, cx),
                Err(e) => {
                    let text = format!("Reload Plugins failed: {e}");
                    this.bridge.update(cx, |b, cx| {
                        b.note(Severity::Error, "plugins", text.clone(), cx)
                    });
                    this.tell(text, cx);
                }
            },
        );
    }

    /// The reload's result: one status line, and every problem in the Log with the plugin it belongs to.
    fn reloaded(&mut self, report: ReloadReport, cx: &mut Context<Self>) {
        use graft_core::ChangeKind;
        let count = |kind| report.changes.iter().filter(|c| c.change == kind).count();
        let (added, updated, removed) = (
            count(ChangeKind::Added),
            count(ChangeKind::Updated),
            count(ChangeKind::Removed),
        );
        let mut parts = Vec::new();
        for (n, what) in [(added, "added"), (updated, "updated"), (removed, "removed")] {
            if n > 0 {
                parts.push(format!("{n} {what}"));
            }
        }
        let changes = if parts.is_empty() {
            "no changes".to_owned()
        } else {
            parts.join(", ")
        };
        let problems = report
            .issues
            .iter()
            .filter(|i| i.severity >= Level::Warning)
            .count();
        let mut text = format!("Plugins reloaded: {changes}; {} node types", report.nodes);
        if !report.regenerated.is_empty() {
            text.push_str(&format!(
                "; manifests rebuilt for {}",
                report.regenerated.join(", ")
            ));
        }
        if problems > 0 {
            text.push_str(&format!(
                "; {problems} problem{} (Window > Plugins)",
                if problems == 1 { "" } else { "s" }
            ));
        }
        self.bridge.update(cx, |b, cx| {
            b.note(Severity::Info, "plugins", text.clone(), cx);
            for issue in &report.issues {
                let severity = match issue.severity {
                    Level::Error => Severity::Error,
                    Level::Warning => Severity::Warn,
                    _ => Severity::Info,
                };
                let who = issue
                    .plugin
                    .as_deref()
                    .map(|p| format!("{p}: "))
                    .unwrap_or_default();
                b.note(severity, "plugins", format!("{who}{}", issue.message), cx);
            }
        });
        if let Some(window) = &self.plugins_window {
            let ink = if problems > 0 {
                tk::ColorRole::Warn
            } else {
                tk::ColorRole::Ok
            };
            window.update(cx, |w, cx| w.reloaded(text.clone(), ink, cx));
        }
        self.tell(text, cx);
    }
}
