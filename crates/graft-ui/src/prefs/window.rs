//! The shell's side of Preferences: one window of its own (opening it again brings it to the front and shows the
//! page asked for), what it asks the shell for, where it was last, and the status bar's Agent item (the agents
//! attached over MCP now; a click opens Preferences > Agents and Approvals).

use gpui_kit::*;
use graft_tokens as tk;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use super::{Page, PrefsEvent, PrefsWindow};
use crate::chrome;
use crate::shell::Shell;
use crate::theme;

/// The Preferences window, from the moment it is asked for.
pub(crate) enum Open {
    Asked,
    Window(AnyWindowHandle, WeakEntity<PrefsWindow>),
}

/// Where the window was, kept in `<data dir>/ui/preferences-window.json`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(super) struct Place {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl Place {
    fn file(data_dir: &Path) -> PathBuf {
        data_dir.join("ui").join("preferences-window.json")
    }

    pub(super) fn load(data_dir: &Path) -> Option<Self> {
        serde_json::from_str(&std::fs::read_to_string(Self::file(data_dir)).ok()?).ok()
    }

    pub(super) fn save(self, data_dir: &Path) {
        let written = serde_json::to_vec_pretty(&self).map_err(std::io::Error::other).and_then(|text| graft_types::fs_util::write_atomic(&Self::file(data_dir), &text));
        if let Err(e) = written {
            tracing::warn!("could not save the place of the Preferences window: {e}");
        }
    }

    fn of(bounds: Bounds<Pixels>) -> Self {
        let (at, size) = (bounds.origin, bounds.size);
        Self { x: at.x.into(), y: at.y.into(), width: size.width.into(), height: size.height.into() }
    }

    /// The saved size, at the saved place when a screen is still there, else centred.
    fn bounds(self, cx: &App) -> Bounds<Pixels> {
        let size = size(px(self.width.max(tk::prefs::MIN_WIDTH)), px(self.height.max(tk::prefs::MIN_HEIGHT)));
        let saved = Bounds::new(point(px(self.x), px(self.y)), size);
        match cx.displays().iter().any(|d| d.bounds().contains(&saved.center())) {
            true => saved,
            false => Bounds::centered(None, size, cx),
        }
    }
}

impl Shell {
    pub(crate) fn show_prefs(&mut self, page: Page, window: &mut Window, cx: &mut Context<Self>) {
        self.show_setting(page, "", window, cx);
    }

    /// Preferences at one setting, by its title; an empty one shows the page.
    pub(crate) fn show_setting(&mut self, page: Page, title: &'static str, window: &mut Window, cx: &mut Context<Self>) {
        match &self.prefs {
            Some(Open::Asked) => return,
            Some(Open::Window(handle, view)) => {
                let view = view.clone();
                let there = handle.update(cx, |_, window, cx| {
                    window.activate_window();
                    view.update(cx, |p, cx| p.show_setting(page, title, window, cx)).is_ok()
                });
                if there.unwrap_or(false) {
                    return;
                }
            }
            None => {}
        }
        let data_dir = crate::layout_store::resolve_data_dir(self.bridge.read(cx).engine().map(|e| e.config.data_dir.as_path()));
        let bounds = match Place::load(&data_dir) {
            Some(place) => place.bounds(cx),
            None => Bounds::centered(None, size(theme::scaled(tk::prefs::WIDTH), theme::scaled(tk::prefs::HEIGHT)), cx),
        };
        #[allow(unused_mut)]
        let mut options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            window_min_size: Some(size(px(tk::prefs::MIN_WIDTH), px(tk::prefs::MIN_HEIGHT))),
            app_id: Some("graft".into()),
            titlebar: Some(TitlebarOptions { title: Some("Preferences".into()), ..Default::default() }),
            ..Default::default()
        };
        // Windows: the same title bar as the main window (see `titlebar::window_title_bar`).
        #[cfg(target_os = "windows")]
        crate::titlebar::own_title_bar(&mut options, "Preferences");
        let (bridge, canvas) = (self.bridge.clone(), self.panels.graph().clone());
        let opened = gpui_kit::open_window(options, cx, move |window, cx| {
            let layers = graft_core::config::Layers::discover(&std::env::current_dir().unwrap_or_default());
            cx.new(|cx| {
                let mut prefs = PrefsWindow::new(bridge, canvas, layers, window, cx);
                prefs.remember_place(data_dir, window, cx);
                prefs.show_setting(page, title, window, cx);
                let search = prefs.search.focus_handle(cx);
                window.focus(&search, cx);
                prefs
            })
        });
        self.prefs = Some(Open::Asked);
        cx.spawn_in(window, async move |this, cx| {
            let opened = opened.await;
            this.update_in(cx, |this, window, cx| match opened {
                Ok((handle, view)) => {
                    cx.subscribe_in(&view, window, Self::prefs_event).detach();
                    this.prefs = Some(Open::Window(handle, view.downgrade()));
                }
                Err(e) => {
                    this.prefs = None;
                    this.bridge.update(cx, |b, cx| b.note(crate::bridge::Severity::Error, "ui", format!("Preferences did not open: {e}"), cx));
                }
            })
            .ok();
        })
        .detach();
    }

    fn prefs_event(&mut self, _: &Entity<PrefsWindow>, event: &PrefsEvent, window: &mut Window, cx: &mut Context<Self>) {
        if !matches!(event, PrefsEvent::ReloadPlugins) {
            window.activate_window();
        }
        match event {
            PrefsEvent::OpenSetup => self.setup.update(cx, |s, cx| s.show(cx)),
            PrefsEvent::OpenPlugins => self.show_plugins(window, cx),
            PrefsEvent::ReloadPlugins => self.reload_plugins(cx),
            PrefsEvent::Quit => self.request_quit(window, cx),
        }
    }

    /// Redraws the status bar (and Preferences) when an agent attaches, names itself or leaves, or the switch
    /// changes.
    pub(crate) fn watch_agents(&self, cx: &mut Context<Self>) {
        let Some(presence) = self.bridge.read(cx).engine().map(|e| e.agents()) else { return };
        cx.spawn(async move |this, cx| {
            let mut seen = presence.revision();
            loop {
                cx.background_executor().timer(tk::timing::AGENTS_POLL).await;
                let now = presence.revision();
                if now == seen {
                    continue;
                }
                seen = now;
                let alive = this.update(cx, |this, cx| {
                    if let Some(Open::Window(_, prefs)) = &this.prefs {
                        prefs.update(cx, |_, cx| cx.notify()).ok();
                    }
                    cx.notify();
                });
                if alive.is_err() {
                    break;
                }
            }
        })
        .detach();
    }

    /// "Agent: claude-code 2.1.0" while agents are attached over MCP (several: their names, joined);
    /// nothing while none is.
    pub(crate) fn agent_badge(&self, cx: &mut Context<Self>) -> Option<impl IntoElement> {
        let agents = self.bridge.read(cx).engine()?.agents().list();
        if agents.is_empty() {
            return None;
        }
        let names: Vec<String> = agents.iter().map(|a| a.label()).collect();
        let label = format!("{}: {}", if names.len() == 1 { "Agent" } else { "Agents" }, names.join(", "));
        Some(
            chrome::status_item("agent-badge")
                .on_click(cx.listener(|this, _, window, cx| this.show_prefs(Page::Agents, window, cx)))
                .child(chrome::status_note(crate::icons::Icon::Plug, label, false)),
        )
    }
}

impl PrefsWindow {
    /// Keeps the window's size and place for the next time. What is typed in a dialog is not lost by closing the window.
    fn remember_place(&mut self, data_dir: PathBuf, window: &mut Window, cx: &mut Context<Self>) {
        window.on_window_should_close(cx, |window, cx| !crate::dialog::holds_window(window, cx));
        let dir = data_dir.clone();
        self._subscriptions.extend([
            cx.observe_window_bounds(window, |this, window, _| {
                if let WindowBounds::Windowed(bounds) = window.window_bounds() {
                    this.place = Some(Place::of(bounds));
                }
            }),
            cx.on_release(move |this, _| this.save_place(&data_dir)),
            cx.on_app_quit(move |this, _| {
                this.save_place(&dir);
                std::future::ready(())
            }),
        ]);
    }

    fn save_place(&self, data_dir: &Path) {
        if let Some(place) = self.place {
            place.save(data_dir);
        }
    }
}
