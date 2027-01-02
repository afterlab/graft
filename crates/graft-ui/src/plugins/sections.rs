//! The Plugins window's questions (what would be installed: repository, version, commit and what the plugin can do; which
//! unused versions would go) and the installed list.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{PluginCapability, PluginInfo, PluginIssue, PluginOrigin};
use graft_registry::Severity as Level;
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use super::window::{PluginsWindow, Review};
use crate::dialog::{Dialog, Held, Width};
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button, chip, key_value, section_title};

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

/// The state of a plugin's Python: the chip, its colour (a plugin nobody has used yet is no problem), and what
/// happens next in one clause.
fn environment_words(state: &str) -> (&str, tk::ColorRole, Option<&'static str>) {
    match state {
        "ready" => ("ready", tk::ColorRole::Ok, None),
        "missing" => (
            "not set up yet",
            tk::ColorRole::Muted,
            Some("set up before its nodes first run, after a question"),
        ),
        "outdated" => (
            "needs an update",
            tk::ColorRole::Warn,
            Some("updated before its nodes next run, after a question"),
        ),
        "syncing" => ("setting up", tk::ColorRole::Muted, None),
        "disabled" => (
            "stopped",
            tk::ColorRole::Warn,
            Some("it crashed several times; it starts again with the next run"),
        ),
        "failed" => ("failed", tk::ColorRole::Error, None),
        other => (other, tk::ColorRole::Faint, None),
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
                    let (state, ink, next) = environment_words(&e.state);
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::Xs))
                        .child(
                            div()
                                .text_color(theme::color(tk::ColorRole::Faint))
                                .child("Python"),
                        )
                        .child(chip(state.to_owned(), ink))
                        .children(next.map(|n| {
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
                    format!("Its Python could not be set up: {m}"),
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

    /// What would be installed, before it is.
    pub(super) fn install_dialog(&mut self, held: &Held, cx: &mut Context<Self>) -> Option<Dialog> {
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
        let mut facts = div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(key_value("Repository", r.repo.clone()));
        if let Some(sub) = &r.subdir {
            facts = facts.child(key_value("Folder", sub.clone()));
        }
        facts = facts
            .child(key_value(
                "Version",
                format!(
                    "{} (asked for {})",
                    r.resolution.label(),
                    r.resolution.requested
                ),
            ))
            .child(key_value("Commit", r.resolution.commit.clone()))
            // The URL only when it says more than the repository does (a mirror, ssh, a local path).
            .children(
                (!same_place(&r.repo, &r.url)).then(|| key_value("Fetch from", r.url.clone())),
            );
        let dialog = Dialog::new("plugins-install", title, held)
            .question()
            .width(Width::Medium)
            .child(facts)
            .child(small(if r.in_store { "Already in the plugin store: nothing to download." } else { "It is downloaded into the plugin store (nothing from it runs until a workflow uses it)." }, tk::ColorRole::Muted))
            .child(self.capability_block())
            .child(small("A plugin runs its own code with your permissions. Install only what you trust.", tk::ColorRole::Warn))
            .cautious(true)
            .cancel("Cancel", cx.listener(|this, _: &(), _, cx| this.cancel_pending(cx)))
            .main(label, !self.busy && ready, cx.listener(|this, _: &(), _, cx| this.install(cx)));
        Some(dialog)
    }

    /// The versions nothing uses and how much room they take, before anything is deleted.
    pub(super) fn unused_dialog(&mut self, held: &Held, cx: &mut Context<Self>) -> Option<Dialog> {
        const NAMED: usize = 8;
        let plan = self.gc.clone()?;
        let n = plan.entries.len();
        let named = plan.entries.iter().take(NAMED).map(|e| {
            key_value(
                short(&e.commit),
                format!("{}  {}", e.source, size_label(e.bytes)),
            )
        });
        let more =
            (n > NAMED).then(|| small(format!("and {} more", n - NAMED), tk::ColorRole::Muted));
        Some(
            Dialog::new("plugins-gc", format!("Remove {n} unused version{}?", if n == 1 { "" } else { "s" }), held)
                .question()
                .width(Width::Medium)
                .text(format!("This frees {}. {} version{} in use by the active plugins or your open workflows stay. Removed versions can be downloaded again.", size_label(plan.bytes), plan.kept, if plan.kept == 1 { "" } else { "s" }))
                .children(named)
                .children(more)
                .cautious(true)
                .cancel("Cancel", cx.listener(|this, _: &(), _, cx| this.cancel_unused(cx)))
                .main("Remove", !self.busy, cx.listener(|this, _: &(), _, cx| this.remove_unused(cx))),
        )
    }

    pub(super) fn installed_section(&mut self, cx: &mut Context<Self>) -> Div {
        let idle = !self.busy;
        let act = |id: (&'static str, usize), label: &'static str| {
            button(id, label, ButtonKind::Secondary, idle)
        };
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
                                .child(p.title.clone()),
                        )
                        // The name is what the command line and a plugin file use.
                        .child(
                            div()
                                .type_role(tk::TypeRole::Value)
                                .text_color(theme::color(tk::ColorRole::Muted))
                                .child(format!("{} {}", p.name, p.version)),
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
                            d.child(act(("plugins-update", i), "Update…").when(idle, |b| {
                                b.on_click(cx.listener(move |this, _, _, cx| {
                                    this.update(name_u.clone(), cx)
                                }))
                            }))
                            .child(
                                act(("plugins-pin", i), "Pin…").when(idle, |b| {
                                    b.on_click(cx.listener(move |this, _, _, cx| {
                                        this.pin(name_p.clone(), cx)
                                    }))
                                }),
                            )
                        })
                        .when(removable, |d| {
                            d.child(act(("plugins-remove", i), "Remove…").when(idle, |b| {
                                b.on_click(cx.listener(move |this, _, window, cx| {
                                    this.ask_remove(name_r.clone(), window, cx)
                                }))
                            }))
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
                button(
                    "plugins-gc",
                    "Remove unused versions…",
                    ButtonKind::Secondary,
                    idle,
                )
                .when(idle, |b| {
                    b.on_click(cx.listener(|this, _, _, cx| this.unused_versions(cx)))
                }),
            );
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(header)
            .child(list)
    }
}

#[cfg(test)]
mod tests {
    use super::{environment_words, tk};

    /// Before the first setup every built-in plugin is in this state: it is not fifteen warnings.
    #[test]
    fn a_plugin_not_set_up_yet_is_no_problem() {
        let (word, ink, next) = environment_words("missing");
        assert_eq!((word, ink), ("not set up yet", tk::ColorRole::Muted));
        assert!(next.is_some());
    }
}
