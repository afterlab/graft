//! The Plugins window's state and its engine calls (each off the UI thread through `rt::call`).

use gpui_kit::component::input::InputState;
use gpui_kit::*;
use graft_core::{
    AddPlugin, EngineApi, LocalEngine, PluginCapabilities, PluginGcReport, PluginInfo,
    PluginVersions, ResolvePlugin, ResolvedPlugin, graph::Origin,
};
use graft_tokens as tk;
use std::sync::Arc;

use crate::dialog::{self, Ask, While};
use crate::rt;

pub enum PluginsEvent {
    Closed,
    /// The Reload Plugins button: the shell reloads and reports into the window.
    Reload,
    /// What a library said when something did not work: a line for the Log.
    Raw(String),
    /// The button beside a problem.
    Help(crate::plain::Help),
}

impl EventEmitter<PluginsEvent> for PluginsWindow {}

/// What the dialog would install, and how.
#[derive(Clone)]
pub(super) struct Pending {
    pub resolved: ResolvedPlugin,
    /// The text given (kept, so a URL that is not the identity's default still installs from there).
    pub source: String,
    /// The installed plugin this replaces (update, pin, or another version of an installed one).
    pub replaces: Option<String>,
    pub pin: bool,
    /// Picked under Add from git, though a version of the plugin is installed: Install switches it.
    pub switch: bool,
}

/// What the review step knows about the plugin in the dialog.
#[derive(Clone)]
pub(super) enum Review {
    Loading,
    Ready(PluginCapabilities),
    Failed(String),
}

pub struct PluginsWindow {
    pub(super) engine: Option<Arc<LocalEngine>>,
    pub(super) held: While,
    pub(super) install_held: While,
    pub(super) gc_held: While,
    pub(super) url: Entity<InputState>,
    pub(super) plugins: Vec<PluginInfo>,
    /// Tags and branches of the repository typed (or of the plugin being pinned).
    pub(super) versions: Option<PluginVersions>,
    /// The installed plugin a version list is for (Pin…).
    pub(super) pin_for: Option<String>,
    pub(super) pending: Option<Pending>,
    /// The capability review of `pending`: the Install button waits for it.
    pub(super) review: Option<Review>,
    /// "Remove unused versions": what would go, shown for confirmation.
    pub(super) gc: Option<PluginGcReport>,
    pub(super) status: Option<(String, tk::ColorRole)>,
    /// The button beside the status: what helps when something did not work.
    pub(super) help: Option<crate::plain::Help>,
    pub(super) busy: bool,
}

impl PluginsWindow {
    pub fn new(
        engine: Option<Arc<LocalEngine>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let url = cx.new(|cx| {
            InputState::new(window, cx).placeholder("github.com/owner/repo or a git address")
        });
        let mut this = Self {
            engine,
            held: While::default(),
            install_held: While::default(),
            gc_held: While::default(),
            url,
            plugins: Vec::new(),
            versions: None,
            pin_for: None,
            pending: None,
            review: None,
            gc: None,
            status: None,
            help: None,
            busy: false,
        };
        this.refresh();
        this
    }

    pub(super) fn refresh(&mut self) {
        if let Some(e) = &self.engine {
            self.plugins = e.plugin_infos();
        }
    }

    /// Reload Plugins ran: the list follows and the window says what changed.
    pub(super) fn reloaded(&mut self, text: String, ink: tk::ColorRole, cx: &mut Context<Self>) {
        self.refresh();
        self.say(text, ink, cx);
    }

    pub(super) fn say(
        &mut self,
        text: impl Into<String>,
        ink: tk::ColorRole,
        cx: &mut Context<Self>,
    ) {
        self.status = Some((text.into(), ink));
        self.help = None;
        self.busy = false;
        cx.notify();
    }

    /// Something did not work: why in plain words, with the button that helps; the raw words go to the Log.
    pub(super) fn failed(
        &mut self,
        what: &str,
        error: &dyn std::fmt::Display,
        cx: &mut Context<Self>,
    ) {
        let raw = error.to_string();
        let trouble = crate::plain::trouble(&raw);
        cx.emit(PluginsEvent::Raw(format!("{what}: {raw}")));
        self.say(
            format!("{what}. {}", trouble.text),
            tk::ColorRole::Error,
            cx,
        );
        self.help = trouble.help;
    }

    fn typed(&self, cx: &App) -> String {
        self.url.read(cx).value().trim().to_owned()
    }

    /// A dev preset: the source typed into the field (the headless evidence compositor has no clipboard).
    #[cfg(feature = "dev")]
    pub fn preset_source(&mut self, source: &str, window: &mut Window, cx: &mut Context<Self>) {
        self.url
            .update(cx, |s, cx| s.set_value(source.to_owned(), window, cx));
    }

    /// "Other version…": the tags and branches of the repository in the field.
    pub fn list_versions(&mut self, cx: &mut Context<Self>) {
        let source = self.typed(cx);
        if source.is_empty() {
            self.say("Paste a git URL or path first.", tk::ColorRole::Warn, cx);
            return;
        }
        self.pin_for = None;
        self.fetch_versions(source, cx);
    }

    /// "Install": the newest release of the repository in the field, resolved and shown for confirmation.
    pub(super) fn install_newest(&mut self, cx: &mut Context<Self>) {
        if self.typed(cx).is_empty() {
            self.say("Paste a git URL or path first.", tk::ColorRole::Warn, cx);
            return;
        }
        self.pin_for = None;
        self.versions = None;
        self.choose("latest".into(), cx);
    }

    fn fetch_versions(&mut self, source: String, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else {
            return;
        };
        self.busy = true;
        self.pending = None;
        self.status = Some((
            format!("Listing the versions of {source}…"),
            tk::ColorRole::Muted,
        ));
        cx.notify();
        rt::call(
            cx,
            async move { engine.plugin_versions(source).await },
            |this, result, cx| match result {
                Ok(v) => {
                    let n = v.versions.tags.len();
                    this.versions = Some(v);
                    this.say(
                        format!(
                            "{n} tag(s). Pick a version to see exactly what would be installed."
                        ),
                        tk::ColorRole::Muted,
                        cx,
                    );
                }
                Err(e) => this.failed("Could not list the versions", &e, cx),
            },
        );
    }

    /// A version was picked (a tag, a branch, `latest`): resolve it to a commit and show it.
    pub(super) fn choose(&mut self, version: String, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else {
            return;
        };
        let (source, replaces, pin) = match &self.pin_for {
            Some(name) => match self.git_source_of(name) {
                Some(src) => (src, Some(name.clone()), true),
                None => return,
            },
            None => (self.typed(cx), None, false),
        };
        self.busy = true;
        cx.notify();
        let req = ResolvePlugin {
            source: source.clone(),
            version: Some(version),
        };
        rt::call(
            cx,
            async move { engine.resolve_plugin(req).await },
            move |this, result, cx| match result {
                Ok(resolved) => {
                    // Another version of a plugin that is installed from this repository: Install switches it.
                    let installed = || {
                        this.plugins
                            .iter()
                            .find(|p| {
                                p.source
                                    .as_ref()
                                    .is_some_and(|s| s.store && s.location == resolved.source)
                            })
                            .map(|p| p.name.clone())
                    };
                    let switch = replaces.is_none() && installed().is_some();
                    let replaces = replaces.or_else(installed);
                    this.pending = Some(Pending {
                        resolved,
                        source,
                        replaces,
                        pin,
                        switch,
                    });
                    this.start_review(cx);
                    this.say(
                        "Check the repository, version, commit and capabilities, then Install.",
                        tk::ColorRole::Muted,
                        cx,
                    );
                }
                Err(e) => this.failed("Could not read the plugin", &e, cx),
            },
        );
    }

    /// The install argument of an installed git plugin (its URL plus folder, or its git path).
    pub(super) fn git_source_of(&self, name: &str) -> Option<String> {
        let s = self
            .plugins
            .iter()
            .find(|p| p.name == name)?
            .source
            .as_ref()
            .filter(|s| s.store)?;
        graft_core::gitsrc::GitSource::parse_with_url(&s.location, s.url.as_deref())
            .ok()
            .map(|g| g.install_arg())
    }

    /// Update: the newest version the plugin's request allows, shown for confirmation.
    pub(super) fn update(&mut self, name: String, cx: &mut Context<Self>) {
        let Some(s) = self
            .plugins
            .iter()
            .find(|p| p.name == name)
            .and_then(|p| p.source.clone())
        else {
            return;
        };
        let target = match graft_core::update_target(
            s.pinned,
            s.branch.as_deref(),
            s.version.as_deref().unwrap_or("latest"),
        ) {
            Ok(t) => t,
            Err(e) => return self.say(format!("{name}: {e}"), tk::ColorRole::Warn, cx),
        };
        let Some(source) = self.git_source_of(&name) else {
            return;
        };
        let Some(engine) = self.engine.clone() else {
            return;
        };
        self.busy = true;
        cx.notify();
        let current = s.commit.clone().unwrap_or_default();
        let req = ResolvePlugin {
            source: source.clone(),
            version: Some(target),
        };
        rt::call(
            cx,
            async move { engine.resolve_plugin(req).await },
            move |this, result, cx| match result {
                // Code out of a bundle gives way to the repository's, at the same commit too.
                Ok(resolved) if resolved.resolution.commit == current && s.bundle.is_none() => this
                    .say(
                        format!(
                            "{name} is already at the newest version ({}).",
                            resolved.resolution.label()
                        ),
                        tk::ColorRole::Ok,
                        cx,
                    ),
                Ok(resolved) => {
                    this.pending = Some(Pending {
                        resolved,
                        source,
                        replaces: Some(name),
                        pin: false,
                        switch: false,
                    });
                    this.start_review(cx);
                    this.say(
                        "A newer version: check it and what it can do, then Install.",
                        tk::ColorRole::Muted,
                        cx,
                    );
                }
                Err(e) => this.failed("Could not check for updates", &e, cx),
            },
        );
    }

    /// Pin…: list the plugin's versions; the one picked is installed pinned.
    pub(super) fn pin(&mut self, name: String, cx: &mut Context<Self>) {
        let Some(source) = self.git_source_of(&name) else {
            return;
        };
        self.fetch_versions(source, cx);
        self.pin_for = Some(name);
    }

    pub(super) fn ask_remove(&mut self, name: String, window: &mut Window, cx: &mut Context<Self>) {
        let ask = Ask::new(format!("Remove {name}?"), "Remove").text("Its nodes no longer run in your workflows. Its files stay in the plugin store until you remove unused versions.");
        let view = cx.entity();
        dialog::confirm(ask, window, cx, move |_, cx| {
            view.update(cx, |this, cx| this.remove(name, cx))
        });
    }

    fn remove(&mut self, name: String, cx: &mut Context<Self>) {
        let Some(engine) = self.engine.clone() else {
            return;
        };
        self.busy = true;
        cx.notify();
        rt::call(
            cx,
            async move { engine.remove_plugin(name.clone()).await.map(|_| name) },
            |this, result, cx| {
                this.refresh();
                match result {
                Ok(name) => this.say(format!("Removed {name} (its files stay in the plugin store for workflows that use that version; Remove unused versions frees them)."), tk::ColorRole::Ok, cx),
                Err(e) => this.failed("Could not remove it", &e, cx),
            }
            },
        );
    }

    /// The user agreed in the confirmation box: install exactly the commit shown.
    pub(super) fn install(&mut self, cx: &mut Context<Self>) {
        let Some(Review::Ready(_)) = self.review else {
            return;
        };
        let (Some(engine), Some(p)) = (self.engine.clone(), self.pending.take()) else {
            return;
        };
        self.review = None;
        self.busy = true;
        self.status = Some((
            format!(
                "Installing {} {}…",
                p.resolved.source,
                p.resolved.resolution.label()
            ),
            tk::ColorRole::Muted,
        ));
        cx.notify();
        let req = AddPlugin {
            version: Some(p.resolved.resolution.requested.clone()),
            commit: Some(p.resolved.resolution.commit.clone()),
            replace: p.replaces.is_some(),
            pin: p.pin,
            origin: Origin::Ui,
            ..AddPlugin::new(p.source.clone())
        };
        rt::call(
            cx,
            async move { engine.add_plugin(req).await },
            |this, result, cx| {
                this.refresh();
                this.versions = None;
                this.pin_for = None;
                match result {
                    Ok(action) => {
                        let what = action
                            .plugin
                            .map(|p| format!("{} {}", p.name, p.version))
                            .unwrap_or_else(|| "the plugin".into());
                        this.say(
                            format!("Installed {what}.{}", super::unloaded_note(&action.report)),
                            tk::ColorRole::Ok,
                            cx,
                        )
                    }
                    Err(e) => this.failed("Not installed", &e, cx),
                }
            },
        );
    }

    pub(super) fn cancel_pending(&mut self, cx: &mut Context<Self>) {
        self.pending = None;
        self.review = None;
        self.status = None;
        cx.notify();
    }
}
