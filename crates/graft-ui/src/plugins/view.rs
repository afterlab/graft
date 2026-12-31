//! Drawing the Plugins window: the "Add from git" section, the version list and the installed plugins, and over it the
//! questions before a plugin is installed or old versions go.

use gpui_kit::component::input::Input;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;

use super::sections::{short, small};
use super::window::{PluginsEvent, PluginsWindow};
use crate::dialog::{Dialog, Width};
use crate::theme;
use crate::widgets::{ButtonKind, button, section_title};

impl PluginsWindow {
    fn add_section(&mut self, cx: &mut Context<Self>) -> Div {
        // While a check is open, its own Install button is the only one that acts.
        let idle = !self.busy && self.pending.is_none();
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(section_title("Add from git"))
            .child(small(
                "Paste a repository, then Install: its newest version, shown for a check first.",
                tk::ColorRole::Faint,
            ))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(div().flex_1().min_w_0().child(Input::new(&self.url)))
                    .child(
                        button(
                            "plugins-install-newest",
                            "Install…",
                            ButtonKind::Primary,
                            idle,
                        )
                        .when(idle, |b| {
                            b.on_click(cx.listener(|this, _, _, cx| this.install_newest(cx)))
                        }),
                    )
                    .child(
                        button(
                            "plugins-list-versions",
                            "Other version…",
                            ButtonKind::Secondary,
                            idle,
                        )
                        .when(idle, |b| {
                            b.on_click(cx.listener(|this, _, _, cx| this.list_versions(cx)))
                        }),
                    ),
            )
    }

    fn versions_section(&mut self, cx: &mut Context<Self>) -> Option<Div> {
        let v = self.versions.clone()?;
        let title = match &self.pin_for {
            Some(name) => format!("Pin {name} at a version of {}", v.source),
            None => format!("Versions of {}", v.source),
        };
        let mut rows = div().flex().flex_wrap().gap(theme::px_space(tk::Space::Xs));
        let mut entries: Vec<(String, String, String)> =
            vec![("latest".into(), "newest release tag".into(), String::new())];
        entries.extend(
            v.versions
                .tags
                .iter()
                .map(|t| (t.name.clone(), "tag".into(), short(&t.commit))),
        );
        entries.extend(v.versions.branches.iter().map(|b| {
            (
                b.name.clone(),
                if v.versions.default_branch.as_deref() == Some(&b.name) {
                    "default branch".into()
                } else {
                    "branch".into()
                },
                short(&b.commit),
            )
        }));
        for (i, (name, kind, commit)) in entries.into_iter().enumerate() {
            let pick = name.clone();
            let label = if commit.is_empty() {
                format!("{name}  ({kind})")
            } else {
                format!("{name}  {kind} {commit}")
            };
            rows = rows.child(
                button(
                    ("plugins-version", i),
                    label,
                    ButtonKind::Secondary,
                    !self.busy,
                )
                .when(!self.busy, |b| {
                    b.on_click(cx.listener(move |this, _, _, cx| this.choose(pick.clone(), cx)))
                }),
            );
        }
        Some(
            div()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::S))
                .child(section_title(title))
                .child(rows),
        )
    }
}

impl Render for PluginsWindow {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let help = self.help.map(|help| {
            button("plugins-help", help.label(), ButtonKind::Secondary, true)
                .on_click(cx.listener(move |_, _, _, cx| cx.emit(PluginsEvent::Help(help))))
        });
        let status = self.status.clone().map(|(text, ink)| {
            div()
                .id("plugins-status")
                .role(Role::Status)
                .aria_label(text.clone())
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(small(text, ink).flex_1().min_w_0())
                .children(help)
        });
        let add = self.add_section(cx);
        let versions = self.versions_section(cx);
        let installed = self.installed_section(cx);
        let reload = button(
            "plugins-reload",
            "Reload Plugins",
            ButtonKind::Secondary,
            !self.busy,
        )
        .when(!self.busy, |b| {
            b.on_click(cx.listener(|_, _, _, cx| cx.emit(PluginsEvent::Reload)))
        });
        let held = self.held.open(true, window, cx);
        let window_dialog = held.map(|held| {
            Dialog::new("plugins-window", "Plugins", &held)
                .width(Width::Large)
                .first(self.url.read(cx).focus_handle(cx))
                .child(add)
                .children(versions)
                .children(status)
                .child(installed)
                .aside(div().flex().child(reload))
                .cancel(
                    "Close",
                    cx.listener(|_, _: &(), _, cx| cx.emit(PluginsEvent::Closed)),
                )
        });
        // What asks for a yes lies over it.
        let install = self
            .install_held
            .open(self.pending.is_some(), window, cx)
            .and_then(|held| self.install_dialog(&held, cx));
        let unused = self
            .gc_held
            .open(self.gc.is_some(), window, cx)
            .and_then(|held| self.unused_dialog(&held, cx));
        div()
            .absolute()
            .inset_0()
            .children(window_dialog)
            .children(install)
            .children(unused)
    }
}
