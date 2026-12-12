//! The Plugins window (Window > Plugins) and Reload Plugins. The window lists every plugin the engine found
//! (name, version, where it comes from, its Python environment, node count, problems), installs one from a
//! git URL or a folder, updates and removes the ones the user installed. Reload Plugins re-reads the plugin
//! folders and rebuilds changed manifests; open workflows pick up the new node types at once and manifest
//! errors show in the window, the Log and the status line.

mod view;

use graft_core::{AddPlugin, EngineApi, LocalEngine, PluginInfo, PluginOrigin, ReloadOptions, ReloadReport, SourceKind};
use graft_registry::Severity as Level;
use graft_tokens as tk;
use gpui_kit::component::input::InputState;
use gpui_kit::*;
use std::{path::PathBuf, sync::Arc};

use crate::bridge::{BridgeEvent, EngineBridge, Severity};
use crate::rt;
use crate::shell::Shell;

pub enum PluginsEvent {
    Closed,
}

impl EventEmitter<PluginsEvent> for PluginsDialog {}

pub struct PluginsDialog {
    engine: Option<Arc<LocalEngine>>,
    focus: FocusHandle,
    /// The git URL or folder path to install from.
    source: Entity<InputState>,
    /// A folder is linked (development: edits show at the next reload) rather than copied.
    link: bool,
    list: Vec<PluginInfo>,
    loaded: bool,
    /// What the last action said.
    status: Option<(String, tk::ColorRole)>,
    /// The action in flight ("add", "update <name>", "remove <name>", "reload").
    busy: Option<String>,
    /// The plugin whose Remove was clicked once (a second click removes it).
    confirm: Option<String>,
    /// A folder picked in the file dialog, put into the field at the next render.
    picked: Option<String>,
    _subscription: Subscription,
}

impl PluginsDialog {
    pub fn new(bridge: &Entity<EngineBridge>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let engine = bridge.read(cx).engine().cloned();
        let source = cx.new(|cx| InputState::new(window, cx).placeholder("https://github.com/owner/repo, or the path of a folder"));
        let subscription = cx.subscribe(bridge, |this, _, event: &BridgeEvent, cx| {
            if matches!(*event.0, graft_core::EngineEvent::PluginsChanged) {
                this.refresh(cx);
            }
        });
        let mut dialog = Self {
            engine,
            focus: cx.focus_handle(),
            source,
            link: false,
            list: Vec::new(),
            loaded: false,
            status: None,
            busy: None,
            confirm: None,
            picked: None,
            _subscription: subscription,
        };
        dialog.refresh(cx);
        dialog
    }

    pub fn focus_handle(&self) -> FocusHandle {
        self.focus.clone()
    }

    /// A line of the window's status area from outside (what Reload Plugins did).
    pub fn say(&mut self, text: String, ink: tk::ColorRole, cx: &mut Context<Self>) {
        self.status = Some((text, ink));
        cx.notify();
    }

    /// Asks the engine for the plugin list.
    pub fn refresh(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else { return };
        rt::call(cx, async move { engine.list_plugins().await }, |this, result, cx| {
            match result {
                Ok(list) => {
                    this.list = list;
                    this.loaded = true;
                }
                Err(e) => this.status = Some((format!("Cannot list the plugins: {e}"), tk::ColorRole::Error)),
            }
            cx.notify();
        });
    }

    /// Says what an install, update or removal did, with what it left in need of attention.
    fn done(&mut self, past: &str, verb: &str, name: &str, result: Result<graft_core::PluginAction, graft_core::CoreError>, cx: &mut Context<Self>) {
        self.busy = None;
        self.status = Some(match result {
            Ok(action) => {
                let problems = action.report.issues.iter().filter(|i| i.severity >= Level::Warning).count();
                let head = match &action.plugin {
                    Some(p) => format!("{past} {} {}: {} node type{}", p.name, p.version, p.nodes, if p.nodes == 1 { "" } else { "s" }),
                    None => format!("{past} {name}"),
                };
                if problems > 0 {
                    (format!("{head}; {problems} problem{} below", if problems == 1 { "" } else { "s" }), tk::ColorRole::Warn)
                } else {
                    (head, tk::ColorRole::Ok)
                }
            }
            Err(e) => (format!("{verb} failed: {e}"), tk::ColorRole::Error),
        });
        self.refresh(cx);
        cx.notify();
    }

    fn add(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else { return };
        let source = self.source.read(cx).value().trim().to_owned();
        if source.is_empty() {
            self.status = Some(("Enter a git URL or the path of a plugin folder first.".into(), tk::ColorRole::Warn));
            cx.notify();
            return;
        }
        self.busy = Some("add".into());
        self.status = Some((format!("Installing {source}…"), tk::ColorRole::Muted));
        let req = AddPlugin { source, link: self.link };
        rt::call(cx, async move { engine.add_plugin(req).await }, |this, result, cx| this.done("Installed", "Install", "the plugin", result, cx));
        cx.notify();
    }

    fn update(&mut self, name: String, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else { return };
        self.busy = Some(format!("update {name}"));
        self.status = Some((format!("Updating {name}…"), tk::ColorRole::Muted));
        let shown = name.clone();
        rt::call(cx, async move { engine.update_plugin(name).await }, move |this, result, cx| this.done("Updated", "Update", &shown, result, cx));
        cx.notify();
    }

    /// The first Remove click asks, the second removes.
    fn remove(&mut self, name: String, cx: &mut Context<Self>) {
        if self.confirm.as_deref() != Some(name.as_str()) {
            self.confirm = Some(name);
            cx.notify();
            return;
        }
        self.confirm = None;
        let Some(engine) = self.engine.clone() else { return };
        self.busy = Some(format!("remove {name}"));
        self.status = Some((format!("Removing {name}…"), tk::ColorRole::Muted));
        let shown = name.clone();
        rt::call(cx, async move { engine.remove_plugin(name).await }, move |this, result, cx| this.done("Removed", "Remove", &shown, result, cx));
        cx.notify();
    }

    fn choose_folder(&mut self, cx: &mut Context<Self>) {
        let picked = cx.prompt_for_paths(PathPromptOptions { files: false, directories: true, multiple: false, prompt: Some("Choose".into()) });
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = picked.await else { return };
            let Some(path): Option<PathBuf> = paths.into_iter().next() else { return };
            this.update(cx, |this, cx| {
                this.picked = Some(path.to_string_lossy().into_owned());
                cx.notify();
            })
            .ok();
        })
        .detach();
    }
}

/// A source as one line: "git https://… @ 3f9c2ab", "copied from /path", "linked to /path".
pub(crate) fn source_text(p: &PluginInfo) -> String {
    match (&p.source, p.origin) {
        (Some(s), _) => {
            let short = s.commit.as_deref().map(|c| format!(" @ {}", c.chars().take(8).collect::<String>())).unwrap_or_default();
            match s.kind {
                SourceKind::Git => format!("git {}{short}", s.location),
                SourceKind::Path => format!("copied from {}", s.location),
                SourceKind::Link => format!("linked to {}", s.location),
            }
        }
        (None, PluginOrigin::Builtin) => "built into Graft".to_owned(),
        (None, _) => p.root.as_ref().map(|r| format!("folder {}", r.display())).unwrap_or_default(),
    }
}

impl Shell {
    pub(crate) fn show_plugins(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(open) = &self.plugins {
            open.update(cx, |d, cx| d.refresh(cx));
            return;
        }
        let bridge = self.bridge.clone();
        let dialog = cx.new(|cx| PluginsDialog::new(&bridge, window, cx));
        cx.subscribe_in(&dialog, window, |this, _, _: &PluginsEvent, window, cx| this.close_plugins(window, cx)).detach();
        let focus = dialog.read(cx).focus_handle();
        window.focus(&focus, cx);
        self.plugins = Some(dialog);
        cx.notify();
    }

    pub(crate) fn close_plugins(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.plugins = None;
        self.focus_canvas(window, cx);
        cx.notify();
    }

    /// Window > Reload Plugins: re-read the plugin folders and rebuild changed manifests. Open workflows see
    /// the new node types when the engine announces the change.
    pub(crate) fn reload_plugins(&mut self, cx: &mut Context<Self>) {
        let Some(engine) = self.bridge.read(cx).engine().cloned() else {
            self.tell("No engine is attached.", cx);
            return;
        };
        self.tell("Reloading plugins…", cx);
        rt::call(cx, async move { engine.reload_plugins(ReloadOptions::default()).await }, |this, result, cx| match result {
            Ok(report) => this.reloaded(report, cx),
            Err(e) => {
                let text = format!("Reload Plugins failed: {e}");
                this.bridge.update(cx, |b, cx| b.note(Severity::Error, "plugins", text.clone(), cx));
                this.tell(text, cx);
            }
        });
    }

    /// The reload's result: one status line, and every problem in the Log with the plugin it belongs to.
    fn reloaded(&mut self, report: ReloadReport, cx: &mut Context<Self>) {
        use graft_core::ChangeKind;
        let count = |kind| report.changes.iter().filter(|c| c.change == kind).count();
        let (added, updated, removed) = (count(ChangeKind::Added), count(ChangeKind::Updated), count(ChangeKind::Removed));
        let mut parts = Vec::new();
        for (n, what) in [(added, "added"), (updated, "updated"), (removed, "removed")] {
            if n > 0 {
                parts.push(format!("{n} {what}"));
            }
        }
        let changes = if parts.is_empty() { "no changes".to_owned() } else { parts.join(", ") };
        let problems = report.issues.iter().filter(|i| i.severity >= Level::Warning).count();
        let mut text = format!("Plugins reloaded: {changes}; {} node types", report.nodes);
        if !report.regenerated.is_empty() {
            text.push_str(&format!("; manifests rebuilt for {}", report.regenerated.join(", ")));
        }
        if problems > 0 {
            text.push_str(&format!("; {problems} problem{} (Window > Plugins)", if problems == 1 { "" } else { "s" }));
        }
        self.bridge.update(cx, |b, cx| {
            b.note(Severity::Info, "plugins", text.clone(), cx);
            for issue in &report.issues {
                let severity = match issue.severity {
                    Level::Error => Severity::Error,
                    Level::Warning => Severity::Warn,
                    _ => Severity::Info,
                };
                let who = issue.plugin.as_deref().map(|p| format!("{p}: ")).unwrap_or_default();
                b.note(severity, "plugins", format!("{who}{}", issue.message), cx);
            }
        });
        if let Some(dialog) = &self.plugins {
            let ink = if problems > 0 { tk::ColorRole::Warn } else { tk::ColorRole::Ok };
            dialog.update(cx, |d, cx| d.say(text.clone(), ink, cx));
        }
        self.tell(text, cx);
    }
}
