//! The Plugins window's confirmation box (repository, version, commit and what the plugin can do), the
//! "Remove unused versions" box and the installed list.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{PluginCapability, PluginInfo, PluginIssue, PluginOrigin};
use graft_registry::Severity as Level;
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use super::window::{PluginsWindow, Review};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{chip, key_value, section_title, text_button};

pub(super) fn short(c: &str) -> String {
    c.chars().take(12).collect()
}

pub(super) fn small(text: impl Into<SharedString>, ink: tk::ColorRole) -> Div {
    div()
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(ink))
        .child(text.into())
}

/// Whether a fetch URL is just the repository's own address (`https://github.com/o/r(.git)` for `github.com/o/r`).
fn same_place(repo: &str, url: &str) -> bool {
    let bare = url
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .trim_end_matches('/')
        .trim_end_matches(".git");
    bare.eq_ignore_ascii_case(repo.trim_end_matches('/'))
}

fn environment_ink(state: &str) -> tk::ColorRole {
    match state {
        "ready" => tk::ColorRole::Ok,
        "syncing" | "outdated" | "missing" => tk::ColorRole::Warn,
        "failed" => tk::ColorRole::Error,
        _ => tk::ColorRole::Faint,
    }
}

/// What an environment state means for the user, in one clause.
fn environment_note(state: &str) -> Option<&'static str> {
    match state {
        "outdated" => Some("rebuilt before its nodes next run (asks first)"),
        "missing" => Some("built before its nodes first run (asks first)"),
        "syncing" => Some("being built now"),
        "disabled" => Some("stopped after repeated crashes; restarts on the next run"),
        _ => None,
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
        .child(
            div()
                .flex_1()
                .min_w_0()
                .text_color(theme::color(ink))
                .child(issue.message.clone()),
        )
}

/// Environment state and the node count of one plugin; a failed environment says why.
fn facts_line(p: &PluginInfo) -> Div {
    let nodes = format!(
        "{} node type{}",
        p.nodes,
        if p.nodes == 1 { "" } else { "s" }
    );
    let env = p.environment.as_ref();
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xxs))
        .child(
            div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap_x(theme::px_space(tk::Space::M))
                .type_role(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .children(env.map(|e| {
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::Xs))
                        .child(
                            div()
                                .text_color(theme::color(tk::ColorRole::Faint))
                                .child("Environment"),
                        )
                        .child(chip(e.state.clone(), environment_ink(&e.state)))
                        .children(environment_note(&e.state).map(|n| {
                            div()
                                .text_color(theme::color(tk::ColorRole::Faint))
                                .child(n)
                        }))
                }))
                .child(nodes),
        )
        .children(env.and_then(|e| {
            e.message.clone().map(|m| {
                small(
                    format!("Environment build failed: {m}"),
                    tk::ColorRole::Error,
                )
            })
        }))
}

/// One wording for everything Graft ships: the engine's own nodes and the packs that live next to it.
fn origin_chip(p: &PluginInfo) -> Div {
    match (p.origin, p.source.as_ref()) {
        (PluginOrigin::Builtin | PluginOrigin::Pack, _) => chip("built-in", tk::ColorRole::Muted),
        (PluginOrigin::User, Some(s)) if s.store => chip("git", tk::ColorRole::Accent),
        (PluginOrigin::User, _) => chip("folder", tk::ColorRole::Warn),
    }
}

fn capability_row(c: &PluginCapability) -> Div {
    let (glyph, ink) = if c.risky {
        (Icon::Warning, tk::ColorRole::Warn)
    } else {
        (Icon::Info, tk::ColorRole::Muted)
    };
    div()
        .flex()
        .items_start()
        .gap(theme::px_space(tk::Space::Xs))
        .child(icon(glyph, tk::Size::IconSmall, ink).mt(theme::px_space(tk::Space::Xxs)))
        .child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::Xs))
                        .type_role(tk::TypeRole::UiSmallStrong)
                        .child(c.title.clone())
                        .child(chip(
                            if c.risky {
                                "unsafe"
                            } else {
                                "asks before downloading"
                            },
                            ink,
                        )),
                )
                .child(small(c.detail.clone(), tk::ColorRole::Muted)),
        )
}

impl PluginsWindow {
    /// What the plugin can do, as read from its files, and what approving means.
    fn capability_block(&self) -> Div {
        let mut block = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(
                div()
                    .type_role(tk::TypeRole::UiSmallStrong)
                    .child("Capabilities"),
            );
        match &self.review {
            None | Some(Review::Loading) => block.child(small(
                "Reading what the plugin can do (nothing is run)…",
                tk::ColorRole::Muted,
            )),
            Some(Review::Failed(e)) => block.child(small(
                format!("Could not read the plugin's capabilities, so it cannot be installed: {e}"),
                tk::ColorRole::Error,
            )),
            Some(Review::Ready(caps)) => {
                block = block.children(caps.capabilities.iter().map(capability_row));
                let n = caps.capabilities.iter().filter(|c| c.risky).count();
                if caps.capabilities.is_empty() {
                    block = block.child(small(
                        "Nothing unusual found in its files.",
                        tk::ColorRole::Muted,
                    ));
                }
                block.child(if n > 0 {
                    small(format!("{n} unsafe capabilit{}: installing approves {} by name. Graft still asks again where a single use needs it (a side-effect node, an environment build).", if n == 1 { "y" } else { "ies" }, if n == 1 { "it" } else { "them" }), tk::ColorRole::Warn)
                } else {
                    small("No unsafe capabilities found.", tk::ColorRole::Ok)
                })
            }
        }
    }

    pub(super) fn confirm_section(&mut self, cx: &mut Context<Self>) -> Option<Div> {
        let p = self.pending.clone()?;
        let r = &p.resolved;
        let title = match (&p.replaces, p.pin) {
            (Some(name), _) if p.switch => {
                format!("{name} is installed: switch it to this version?")
            }
            (Some(name), true) => format!("Pin {name} at this version?"),
            (Some(name), false) => format!("Update {name} to this version?"),
            (None, _) => "Install this plugin?".to_owned(),
        };
        let risky = matches!(&self.review, Some(Review::Ready(c)) if c.needs_approval());
        let ready = matches!(&self.review, Some(Review::Ready(_)));
        let verb = if risky {
            "Approve and install"
        } else {
            "Install"
        };
        let label = if p.replaces.is_some() {
            format!("{verb} this version")
        } else {
            verb.to_owned()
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
            // The URL only when it says more than the repository does (a mirror, ssh, a local path).
            .children((!same_place(&r.repo, &r.url)).then(|| key_value("Fetch from", r.url.clone())))
            .child(small(if r.in_store { "Already in the plugin store: nothing to download." } else { "It is downloaded into the plugin store (nothing from it runs until a workflow uses it)." }, tk::ColorRole::Muted))
            .child(self.capability_block())
            .child(small("A plugin runs its own code with your permissions. Install only what you trust.", tk::ColorRole::Warn))
            .child(
                div()
                    .flex()
                    .justify_end()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(text_button("plugins-cancel", "Cancel", false, true).on_click(cx.listener(|this, _, _, cx| this.cancel_pending(cx))))
                    .child(text_button("plugins-install", label, true, !self.busy && ready).border_1().border_color(theme::color(tk::ColorRole::Accent)).on_click(cx.listener(|this, _, _, cx| this.install(cx)))),
            );
        Some(body)
    }

    /// The versions nothing uses and how much room they take, before anything is deleted.
    pub(super) fn gc_section(&mut self, cx: &mut Context<Self>) -> Option<Div> {
        let plan = self.gc.clone()?;
        let n = plan.entries.len();
        let mut body = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .p(theme::px_space(tk::Space::M))
            .rounded(theme::px_radius(tk::Radius::Medium))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Accent))
            .child(div().type_role(tk::TypeRole::Title).child(format!("Remove {n} unused version{}? It frees {}.", if n == 1 { "" } else { "s" }, size_label(plan.bytes))))
            .child(small(format!("{} version{} in use by the active plugins or your open workflows stay. Removed versions can be downloaded again.", plan.kept, if plan.kept == 1 { "" } else { "s" }), tk::ColorRole::Muted));
        for e in plan.entries.iter().take(8) {
            body = body.child(key_value(
                short(&e.commit),
                format!("{}  {}", e.source, size_label(e.bytes)),
            ));
        }
        if n > 8 {
            body = body.child(small(format!("and {} more", n - 8), tk::ColorRole::Faint));
        }
        Some(
            body.child(
                div()
                    .flex()
                    .justify_end()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(
                        text_button("plugins-gc-cancel", "Cancel", false, true)
                            .on_click(cx.listener(|this, _, _, cx| this.cancel_unused(cx))),
                    )
                    .child(
                        text_button(
                            "plugins-gc-confirm",
                            format!("Remove {}", size_label(plan.bytes)),
                            true,
                            !self.busy,
                        )
                        .border_1()
                        .border_color(theme::color(tk::ColorRole::Accent))
                        .on_click(cx.listener(|this, _, _, cx| this.remove_unused(cx))),
                    ),
            ),
        )
    }

    pub(super) fn installed_section(&mut self, cx: &mut Context<Self>) -> Div {
        let mut list = div().flex().flex_col().gap(theme::px_space(tk::Space::Xs));
        for (i, p) in self.plugins.clone().into_iter().enumerate() {
            let src = p.source.clone();
            let git = src.as_ref().is_some_and(|s| s.store);
            let removable = p.origin == PluginOrigin::User;
            let detail = match &src {
                Some(s) => {
                    let version = s
                        .tag
                        .clone()
                        .or(s.branch.clone())
                        .unwrap_or_else(|| p.version.clone());
                    // Version and commit first: a long source is what gets cut at the edge.
                    let commit = s
                        .commit
                        .as_deref()
                        .map(|c| format!("commit {}  ", short(c)))
                        .unwrap_or_default();
                    format!("{version}  {commit}{}", s.location)
                }
                None if p.origin == PluginOrigin::User => p
                    .root
                    .as_ref()
                    .map(|r| r.display().to_string())
                    .unwrap_or_default(),
                None => String::new(),
            };
            let (name_u, name_p, name_r) = (p.name.clone(), p.name.clone(), p.name.clone());
            // The name, version and chips wrap; the buttons keep their own column on the right, so a narrow
            // window never cuts or crowds them. The source takes its own line and ends in an ellipsis.
            let head = div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap_x(theme::px_space(tk::Space::S))
                        .gap_y(theme::px_space(tk::Space::Xxs))
                        .child(
                            div()
                                .type_role(tk::TypeRole::UiSmallStrong)
                                .child(p.name.clone()),
                        )
                        .child(
                            div()
                                .type_role(tk::TypeRole::Value)
                                .text_color(theme::color(tk::ColorRole::Muted))
                                .child(p.version.clone()),
                        )
                        .child(origin_chip(&p))
                        .when(!p.active, |d| {
                            d.child(chip("not in use", tk::ColorRole::Error))
                        })
                        .when(src.as_ref().is_some_and(|s| s.pinned), |d| {
                            d.child(chip("pinned", tk::ColorRole::Warn))
                        }),
                )
                .child(
                    div()
                        .flex_none()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::Xxs))
                        .when(git, |d| {
                            d.child(
                                text_button(("plugins-update", i), "Update", false, !self.busy)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.update(name_u.clone(), cx)
                                    })),
                            )
                            .child(
                                text_button(("plugins-pin", i), "Pin…", false, !self.busy)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.pin(name_p.clone(), cx)
                                    })),
                            )
                        })
                        .when(removable, |d| {
                            d.child(
                                text_button(("plugins-remove", i), "Remove", false, !self.busy)
                                    .on_click(cx.listener(move |this, _, _, cx| {
                                        this.remove(name_r.clone(), cx)
                                    })),
                            )
                        }),
                );
            let broken = p.issues.iter().any(|i| i.severity == Level::Error);
            list = list.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xxs))
                    .pb(theme::px_space(tk::Space::Xs))
                    .border_b_1()
                    .border_color(theme::color(tk::ColorRole::Border))
                    .when(broken, |d| {
                        d.border_1()
                            .border_color(theme::color(tk::ColorRole::Error))
                            .rounded(theme::px_radius(tk::Radius::Medium))
                            .p(theme::px_space(tk::Space::Xs))
                    })
                    .child(head)
                    .when(!detail.is_empty(), |d| {
                        d.child(
                            div()
                                .w_full()
                                .overflow_hidden()
                                .text_ellipsis()
                                .whitespace_nowrap()
                                .type_role(tk::TypeRole::Value)
                                .text_color(theme::color(tk::ColorRole::Muted))
                                .child(detail.clone()),
                        )
                    })
                    .child(facts_line(&p))
                    .children(p.issues.iter().map(issue_line)),
            );
        }
        let header = div()
            .flex()
            .items_end()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .flex_1()
                    .child(section_title(format!("Installed ({})", self.plugins.len()))),
            )
            .child(
                text_button("plugins-gc", "Remove unused versions…", false, !self.busy)
                    .on_click(cx.listener(|this, _, _, cx| this.unused_versions(cx))),
            );
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(header)
            .child(list)
    }
}
