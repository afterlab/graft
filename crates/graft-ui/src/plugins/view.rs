//! Drawing the Plugins window: the "Add from git" section, the version list, the confirmation box
//! and the installed plugins.

use gpui_kit::component::input::Input;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{PluginInfo, PluginIssue, PluginOrigin};
use graft_registry::Severity as Level;
use graft_tokens as tk;

use super::window::{PluginsEvent, PluginsWindow};
use crate::actions::ctx;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, key_value, section_title, text_button};

/// The window is wider than the settings dialog: sources and commits are long.
const WIDTH_SCALE: f32 = 1.6;

fn short(c: &str) -> String {
    c.chars().take(12).collect()
}

fn small(text: impl Into<SharedString>, ink: tk::ColorRole) -> Div {
    div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(ink)).child(text.into())
}

fn environment_ink(state: &str) -> tk::ColorRole {
    match state {
        "ready" => tk::ColorRole::Ok,
        "syncing" | "outdated" | "missing" => tk::ColorRole::Warn,
        "failed" => tk::ColorRole::Error,
        _ => tk::ColorRole::Faint,
    }
}

/// One problem a plugin reported (a manifest that cannot be read, a node that failed to load), in full.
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
        .child(div().flex_1().min_w_0().text_color(theme::color(ink)).child(issue.message.clone()))
}

/// Environment state and the node count of one plugin.
fn facts_line(p: &PluginInfo) -> Div {
    let nodes = format!("{} node type{}", p.nodes, if p.nodes == 1 { "" } else { "s" });
    div()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::M))
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Muted))
        .children(p.environment.as_ref().map(|e| {
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .child(div().text_color(theme::color(tk::ColorRole::Faint)).child("Environment"))
                .child(chip(e.state.clone(), environment_ink(&e.state)))
        }))
        .child(nodes)
}

fn origin_chip(p: &PluginInfo) -> Div {
    match (p.origin, p.source.as_ref()) {
        (PluginOrigin::Builtin, _) => chip("built-in", tk::ColorRole::Muted),
        (PluginOrigin::Pack, _) => chip("built-in pack", tk::ColorRole::Muted),
        (PluginOrigin::User, Some(s)) if s.store => chip("git", tk::ColorRole::Accent),
        (PluginOrigin::User, _) => chip("folder", tk::ColorRole::Warn),
    }
}

impl PluginsWindow {
    fn add_section(&mut self, cx: &mut Context<Self>) -> Div {
        let busy = self.busy;
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(section_title("Add from git"))
            .child(small("Paste a repository: github.com/owner/repo, owner/repo, any host/path, a https, ssh, git or file URL; //folder for a plugin inside a repository.", tk::ColorRole::Faint))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(div().flex_1().min_w_0().child(Input::new(&self.url)))
                    .child(text_button("plugins-list-versions", "List versions", true, !busy).on_click(cx.listener(|this, _, _, cx| this.list_versions(cx)))),
            )
    }

    fn versions_section(&mut self, cx: &mut Context<Self>) -> Option<Div> {
        let v = self.versions.clone()?;
        let title = match &self.pin_for {
            Some(name) => format!("Pin {name} at a version of {}", v.source),
            None => format!("Versions of {}", v.source),
        };
        let mut rows = div().flex().flex_wrap().gap(theme::px_space(tk::Space::Xs));
        let mut entries: Vec<(String, String, String)> = vec![("latest".into(), "newest release tag".into(), String::new())];
        entries.extend(v.versions.tags.iter().map(|t| (t.name.clone(), "tag".into(), short(&t.commit))));
        entries.extend(v.versions.branches.iter().map(|b| (b.name.clone(), if v.versions.default_branch.as_deref() == Some(&b.name) { "default branch".into() } else { "branch".into() }, short(&b.commit))));
        for (i, (name, kind, commit)) in entries.into_iter().enumerate() {
            let pick = name.clone();
            let label = if commit.is_empty() { format!("{name}  ({kind})") } else { format!("{name}  {kind} {commit}") };
            rows = rows.child(text_button(("plugins-version", i), label, false, !self.busy).border_1().border_color(theme::color(tk::ColorRole::Border)).on_click(cx.listener(move |this, _, _, cx| this.choose(pick.clone(), cx))));
        }
        Some(div().flex().flex_col().gap(theme::px_space(tk::Space::S)).child(section_title(title)).child(rows))
    }

    fn confirm_section(&mut self, cx: &mut Context<Self>) -> Option<Div> {
        let p = self.pending.clone()?;
        let r = &p.resolved;
        let title = match (&p.replaces, p.pin) {
            (Some(name), _) if p.switch => format!("{name} is installed: switch it to this version?"),
            (Some(name), true) => format!("Pin {name} at this version?"),
            (Some(name), false) => format!("Update {name} to this version?"),
            (None, _) => "Install this plugin?".to_owned(),
        };
        let mut body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .p(theme::px_space(tk::Space::M))
            .rounded(theme::px_radius(tk::Radius::Medium))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Accent))
            .child(div().type_role(tk::TypeRole::Title).child(title))
            .child(key_value("Repository", r.repo.clone()));
        if let Some(sub) = &r.subdir {
            body = body.child(key_value("Folder", sub.clone()));
        }
        body = body
            .child(key_value("Version", format!("{} (asked for {})", r.resolution.label(), r.resolution.requested)))
            .child(key_value("Commit", r.resolution.commit.clone()))
            .child(key_value("Fetch from", r.url.clone()))
            .child(small(if r.in_store { "Already in the plugin store: nothing to download." } else { "It is downloaded into the plugin store (nothing from it runs until a workflow uses it)." }, tk::ColorRole::Muted))
            .child(small("A plugin runs its own code with your permissions. Install only what you trust.", tk::ColorRole::Warn))
            .child(
                div()
                    .flex()
                    .justify_end()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(text_button("plugins-cancel", "Cancel", false, true).on_click(cx.listener(|this, _, _, cx| this.cancel_pending(cx))))
                    .child(text_button("plugins-install", if p.replaces.is_some() { "Install this version" } else { "Install" }, true, !self.busy).border_1().border_color(theme::color(tk::ColorRole::Accent)).on_click(cx.listener(|this, _, _, cx| this.install(cx)))),
            );
        Some(body)
    }

    fn installed_section(&mut self, cx: &mut Context<Self>) -> Div {
        let mut list = div().flex().flex_col().gap(theme::px_space(tk::Space::Xxs));
        for (i, p) in self.plugins.clone().into_iter().enumerate() {
            let src = p.source.clone();
            let git = src.as_ref().is_some_and(|s| s.store);
            let removable = p.origin == PluginOrigin::User;
            let detail = match &src {
                Some(s) => {
                    let version = s.tag.clone().or(s.branch.clone()).unwrap_or_else(|| p.version.clone());
                    // Version and commit first: a long source is what gets cut at the edge.
                    let commit = s.commit.as_deref().map(|c| format!("commit {}  ", short(c))).unwrap_or_default();
                    format!("{version}  {commit}{}", s.location)
                }
                None if p.origin == PluginOrigin::User => p.root.as_ref().map(|r| r.display().to_string()).unwrap_or_default(),
                None => String::new(),
            };
            let (name_u, name_p, name_r) = (p.name.clone(), p.name.clone(), p.name.clone());
            let row = div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .py(theme::px_space(tk::Space::Xxs))
                .child(div().w(theme::px_size(tk::Size::PropertiesLabelWidth) * 1.4).flex_none().type_role(tk::TypeRole::UiSmallStrong).child(p.name.clone()))
                .child(div().w(theme::px_size(tk::Size::PropertiesLabelWidth) * 0.5).flex_none().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(p.version.clone()))
                .child(origin_chip(&p))
                .when(!p.active, |d| d.child(chip("not in use", tk::ColorRole::Error)))
                .when(src.as_ref().is_some_and(|s| s.pinned), |d| d.child(chip("pinned", tk::ColorRole::Warn)))
                .child(div().flex_1().min_w_0().overflow_hidden().whitespace_nowrap().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(detail))
                .when(git, |d| {
                    d.child(text_button(("plugins-update", i), "Update", false, !self.busy).on_click(cx.listener(move |this, _, _, cx| this.update(name_u.clone(), cx))))
                        .child(text_button(("plugins-pin", i), "Pin…", false, !self.busy).on_click(cx.listener(move |this, _, _, cx| this.pin(name_p.clone(), cx))))
                })
                .when(removable, |d| d.child(text_button(("plugins-remove", i), "Remove", false, !self.busy).on_click(cx.listener(move |this, _, _, cx| this.remove(name_r.clone(), cx)))));
            let broken = p.issues.iter().any(|i| i.severity == Level::Error);
            list = list.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xxs))
                    .pb(theme::px_space(tk::Space::Xs))
                    .border_b_1()
                    .border_color(theme::color(tk::ColorRole::Border))
                    .when(broken, |d| d.border_1().border_color(theme::color(tk::ColorRole::Error)).rounded(theme::px_radius(tk::Radius::Medium)).p(theme::px_space(tk::Space::Xs)))
                    .child(row)
                    .child(facts_line(&p))
                    .children(p.issues.iter().map(issue_line)),
            );
        }
        div().flex().flex_col().gap(theme::px_space(tk::Space::S)).child(section_title(format!("Installed ({})", self.plugins.len()))).child(list)
    }
}

impl Render for PluginsWindow {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let status = self.status.clone().map(|(text, ink)| small(text, ink));
        let header = div()
            .flex()
            .items_center()
            .child(div().flex_1().type_role(tk::TypeRole::Title).child("Plugins"))
            .child(text_button("plugins-reload", "Reload Plugins", false, !self.busy).on_click(cx.listener(|_, _, _, cx| cx.emit(PluginsEvent::Reload))))
            .child(icon_button("plugins-close", Icon::Close, false, true).on_click(cx.listener(|_, _, _, cx| cx.emit(PluginsEvent::Closed))));
        let add = self.add_section(cx);
        let versions = self.versions_section(cx);
        let confirm = self.confirm_section(cx);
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
            .children(status)
            .child(installed);
        let panel = div()
            .id("plugins-window")
            .key_context(ctx::SHELL)
            .track_focus(&self.focus)
            .w(px(tk::dock::DIALOG_WIDTH * WIDTH_SCALE))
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
        div().absolute().inset_0().flex().items_center().justify_center().bg(theme::hsla(tk::color(tk::ColorRole::CanvasBlack).with_alpha(tk::SCRIM_OPACITY))).occlude().child(panel)
    }
}
