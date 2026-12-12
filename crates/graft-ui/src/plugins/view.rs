//! The Plugins window's drawing: the install row, the plugin list (one card per plugin) and the status line.

use graft_core::{PluginInfo, PluginIssue, PluginOrigin, SourceKind};
use graft_registry::Severity as Level;
use graft_tokens as tk;
use gpui_kit::component::input::Input;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;

use super::{PluginsDialog, PluginsEvent, source_text};
use crate::actions::ctx;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, text_button};

const SCRIM_OPACITY: f32 = 0.55;

fn environment_ink(state: &str) -> tk::ColorRole {
    match state {
        "ready" => tk::ColorRole::Ok,
        "syncing" | "outdated" | "missing" => tk::ColorRole::Warn,
        "failed" => tk::ColorRole::Error,
        _ => tk::ColorRole::Faint,
    }
}

fn origin_chip(origin: PluginOrigin) -> Div {
    match origin {
        PluginOrigin::Builtin => chip("Built-in", tk::ColorRole::Faint),
        PluginOrigin::Pack => chip("Plugin folder", tk::ColorRole::Muted),
        PluginOrigin::User => chip("Installed", tk::ColorRole::Accent),
    }
}

fn issue_line(issue: &PluginIssue) -> Div {
    let (glyph, ink) = match issue.severity {
        Level::Error => (Icon::ErrorCircle, tk::ColorRole::Error),
        Level::Warning => (Icon::Warning, tk::ColorRole::Warn),
        Level::Info => (Icon::Info, tk::ColorRole::Muted),
    };
    div()
        .flex()
        .items_start()
        .gap(theme::px_space(tk::Space::Xs))
        .type_role(tk::TypeRole::UiSmall)
        .child(icon(glyph, tk::Size::IconSmall, ink).mt(theme::px_space(tk::Space::Xxs)))
        .child(div().flex_1().min_w_0().text_color(theme::color(if issue.severity == Level::Info { tk::ColorRole::Muted } else { ink })).child(issue.message.clone()))
}

impl PluginsDialog {
    fn row(&self, ix: usize, p: &PluginInfo, cx: &mut Context<Self>) -> Div {
        let user = p.origin == PluginOrigin::User;
        let linked = p.source.as_ref().is_some_and(|s| s.kind == SourceKind::Link);
        let name = p.name.clone();
        let idle = self.busy.is_none();
        let asking = self.confirm.as_deref() == Some(p.name.as_str());
        let env = p.environment.as_ref().map(|e| {
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .child(div().text_color(theme::color(tk::ColorRole::Faint)).child("Environment"))
                .child(chip(e.state.clone(), environment_ink(&e.state)))
                .child(div().text_color(theme::color(tk::ColorRole::Muted)).child(format!("Python {}", e.python)))
        });
        let actions = div()
            .flex_none()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::Xs))
            .when(user && !linked && p.source.is_some(), |d| {
                let name = name.clone();
                d.child(text_button(("plugin-update", ix), "Update", false, idle).on_click(cx.listener(move |this, _, _, cx| this.update(name.clone(), cx))))
            })
            .when(user, |d| {
                let (confirm, cancel, label) = (name.clone(), name.clone(), if asking { "Remove it" } else { "Remove" });
                d.child(text_button(("plugin-remove", ix), label, asking, idle).on_click(cx.listener(move |this, _, _, cx| this.remove(confirm.clone(), cx))))
                    .when(asking, |d| {
                        d.child(text_button(("plugin-keep", ix), "Keep", false, true).on_click(cx.listener(move |this, _, _, cx| {
                            if this.confirm.as_deref() == Some(cancel.as_str()) {
                                this.confirm = None;
                                cx.notify();
                            }
                        })))
                    })
            });
        let fact = |label: &'static str, value: String| {
            div()
                .flex()
                .items_baseline()
                .gap(theme::px_space(tk::Space::Xs))
                .child(div().text_color(theme::color(tk::ColorRole::Faint)).child(label))
                .child(div().min_w_0().text_color(theme::color(tk::ColorRole::Muted)).child(value))
        };
        let nodes = format!("{} node type{}", p.nodes, if p.nodes == 1 { "" } else { "s" });
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .p(theme::px_space(tk::Space::S))
            .rounded(theme::px_radius(tk::Radius::Medium))
            .border_1()
            .border_color(theme::color(if p.issues.iter().any(|i| i.severity == Level::Error) { tk::ColorRole::Error } else { tk::ColorRole::Border }))
            .bg(theme::color(tk::ColorRole::Surface))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(div().type_role(tk::TypeRole::Title).text_color(theme::color(tk::ColorRole::Foreground)).child(if p.title.is_empty() { p.name.clone() } else { p.title.clone() }))
                    .child(div().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Faint)).child(p.name.clone()))
                    .children((!p.version.is_empty()).then(|| chip(format!("v{}", p.version), tk::ColorRole::Muted)))
                    .child(origin_chip(p.origin))
                    .children((!p.active).then(|| chip("Not in use", tk::ColorRole::Error)))
                    .child(div().flex_1())
                    .child(actions),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap_x(theme::px_space(tk::Space::L))
                    .gap_y(theme::px_space(tk::Space::Xxs))
                    .type_role(tk::TypeRole::UiSmall)
                    .child(fact("Source", source_text(p)))
                    .children(env)
                    .child(fact("Nodes", nodes)),
            )
            .children(p.issues.iter().map(issue_line))
    }
}

impl Render for PluginsDialog {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(path) = self.picked.take() {
            self.source.update(cx, |s, cx| s.set_value(path, window, cx));
        }
        let engine = self.engine.is_some();
        let idle = self.busy.is_none() && engine;
        let ink = |on: bool| if on { tk::ColorRole::Foreground } else { tk::ColorRole::Muted };
        let link = div()
            .id("plugin-link")
            .flex_none()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::Xs))
            .cursor_pointer()
            .type_role(tk::TypeRole::Ui)
            .text_color(theme::color(ink(self.link)))
            .child(icon(if self.link { Icon::Check } else { Icon::Minus }, tk::Size::IconSmall, ink(self.link)))
            .child("Link folder")
            .tooltip(|window, cx| gpui_kit::component::tooltip::Tooltip::new("Use the folder where it is instead of copying it (for developing a plugin)").build(window, cx))
            .on_click(cx.listener(|this, _, _, cx| {
                this.link = !this.link;
                cx.notify();
            }));
        let install = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(div().type_role(tk::TypeRole::UiSmallStrong).text_color(theme::color(tk::ColorRole::Muted)).child("Add a plugin from a git URL or a folder"))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(div().flex_1().min_w_0().child(Input::new(&self.source)))
                    .child(link)
                    .child(text_button("plugin-choose", "Choose folder…", false, idle).on_click(cx.listener(|this, _, _, cx| this.choose_folder(cx))))
                    .child(text_button("plugin-add", "Add", true, idle).on_click(cx.listener(|this, _, _, cx| this.add(cx)))),
            );
        let status = self.status.clone().map(|(text, ink)| div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(ink)).child(text));
        let body = if !self.loaded {
            div().type_role(tk::TypeRole::Ui).text_color(theme::color(tk::ColorRole::Muted)).child(if engine { "Reading the plugins…" } else { "No engine is attached." })
        } else {
            div().flex().flex_col().gap(theme::px_space(tk::Space::S)).children(self.list.iter().enumerate().map(|(i, p)| self.row(i, p, cx)))
        };
        let attention = self.list.iter().map(|p| p.issues.iter().filter(|i| i.severity >= Level::Warning).count()).sum::<usize>();
        let summary = format!(
            "{} plugin{}, {} node types{}",
            self.list.len(),
            if self.list.len() == 1 { "" } else { "s" },
            self.list.iter().map(|p| p.nodes).sum::<usize>(),
            if attention > 0 { format!(", {attention} problem{}", if attention == 1 { "" } else { "s" }) } else { String::new() }
        );
        let panel = div()
            .id("plugins-dialog")
            .key_context(ctx::SHELL)
            .track_focus(&self.focus)
            .capture_key_down(cx.listener(|_, e: &KeyDownEvent, _, cx| {
                // Escape closes the window even while the field has focus.
                if e.keystroke.key == "escape" {
                    cx.emit(PluginsEvent::Closed);
                    cx.stop_propagation();
                }
            }))
            .w(theme::px_size(tk::Size::PluginsDialogWidth))
            .max_w_full()
            .max_h_full()
            .occlude()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .p(theme::px_space(tk::Space::L))
            .rounded(theme::px_radius(tk::Radius::Large))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .elevation(tk::Elevation::Dialog)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(div().type_role(tk::TypeRole::Title).child("Plugins"))
                    .child(div().flex_1().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Faint)).child(summary))
                    .child(text_button("plugins-reload", "Reload Plugins", false, idle).on_click(|_, window, cx| window.dispatch_action(Box::new(crate::actions::ReloadPlugins), cx)))
                    .child(icon_button("plugins-close", Icon::Close, false, true).on_click(cx.listener(|_, _, _, cx| cx.emit(PluginsEvent::Closed)))),
            )
            .child(install)
            .children(status)
            .child(div().id("plugins-list").flex_1().min_h_0().max_h(theme::px_size(tk::Size::PluginsListMax)).overflow_y_scroll().child(body))
            .child(
                div()
                    .type_role(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Faint))
                    .child("A plugin's Python environment is built through the usual approval at its first run; pickle and unsafe-model capabilities ask again there."),
            );
        // Anchored near the top, so the window does not jump when a status line appears or the list changes.
        div().absolute().inset_0().flex().items_start().justify_center().p(theme::px_space(tk::Space::L)).pt(theme::px_space(tk::Space::Xxl)).bg(theme::hsla(tk::color(tk::ColorRole::CanvasBlack).with_alpha(SCRIM_OPACITY))).occlude().child(panel)
    }
}
