//! Drawing the Plugins window: the "Add from git" section, the version list, the confirmation box
//! and the installed plugins.

use gpui_kit::component::input::Input;
use gpui_kit::*;
use graft_tokens as tk;

use super::sections::{short, small};
use super::window::{PluginsEvent, PluginsWindow};
use crate::actions::ctx;
use crate::chrome::icon_button;
use crate::icons::Icon;
use crate::theme::{self, StyledExt};
use crate::widgets::{section_title, text_button};

/// The window is wider than the settings dialog: sources and commits are long.
const WIDTH_SCALE: f32 = 1.6;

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
                        text_button("plugins-install-newest", "Install", true, idle)
                            .on_click(cx.listener(|this, _, _, cx| this.install_newest(cx))),
                    )
                    .child(
                        text_button("plugins-list-versions", "Other version…", false, idle)
                            .on_click(cx.listener(|this, _, _, cx| this.list_versions(cx))),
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
                text_button(("plugins-version", i), label, false, !self.busy)
                    .border_1()
                    .border_color(theme::color(tk::ColorRole::Border))
                    .on_click(cx.listener(move |this, _, _, cx| this.choose(pick.clone(), cx))),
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
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let status = self.status.clone().map(|(text, ink)| small(text, ink));
        let header = div()
            .flex()
            .items_center()
            .child(
                div()
                    .flex_1()
                    .type_role(tk::TypeRole::Title)
                    .child("Plugins"),
            )
            .child(
                text_button("plugins-reload", "Reload Plugins", false, !self.busy)
                    .on_click(cx.listener(|_, _, _, cx| cx.emit(PluginsEvent::Reload))),
            )
            .child(
                icon_button("plugins-close", Icon::Close, false, true)
                    .on_click(cx.listener(|_, _, _, cx| cx.emit(PluginsEvent::Closed))),
            );
        let add = self.add_section(cx);
        let versions = self.versions_section(cx);
        let confirm = self.confirm_section(cx);
        let gc = self.gc_section(cx);
        let installed = self.installed_section(cx);
        let body = div()
            .id("plugins-body")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(add)
            .children(versions)
            .children(confirm)
            .children(gc)
            .children(status)
            .child(installed);
        let panel = div()
            .id("plugins-window")
            .role(Role::Dialog)
            .aria_label("Plugins")
            .key_context(ctx::SHELL)
            .track_focus(&self.focus)
            .w(theme::scaled(tk::dock::DIALOG_WIDTH * WIDTH_SCALE))
            .max_w_full()
            .h(relative(0.86))
            .occlude()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .p(theme::px_space(tk::Space::L))
            .rounded(theme::px_radius(tk::Radius::Large))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .elevation(tk::Elevation::Dialog)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .child(header)
            .child(body);
        div()
            .absolute()
            .inset_0()
            .flex()
            .items_center()
            .justify_center()
            .bg(theme::hsla(
                tk::color(tk::ColorRole::CanvasBlack).with_alpha(tk::SCRIM_OPACITY),
            ))
            .occlude()
            .child(panel)
    }
}
