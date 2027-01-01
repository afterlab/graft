//! "Install what this workflow needs": the one question for everything that is missing. A row for each file with its
//! source, licence and what the licence leaves out; a tick where the workflow runs without it; another size where
//! several files would do; the total, and what is free.

use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{ApprovalRequest, PrepareDownload, PreparePlan};
use graft_tokens as tk;
use std::collections::{HashMap, HashSet};

use super::{button, buttons, frame, head, note, size};
use crate::assistant::panel::AssistantPanel;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt as _};

type Cx<'a> = Context<'a, AssistantPanel>;
type Key = (String, String);

fn key(d: &PrepareDownload) -> Key {
    (d.plugin.clone(), d.model.clone())
}

/// What the user changed in the list.
#[derive(Clone, Debug, Default, PartialEq)]
pub(in crate::assistant) struct Choices {
    /// Rows whose tick was pressed: the opposite of what the plan proposed.
    flipped: HashSet<Key>,
    /// Rows that take another file: the row, and the other file (plugin, model).
    instead: HashMap<Key, Key>,
}

impl Choices {
    pub fn ticked(&self, d: &PrepareDownload) -> bool {
        // Only a row the workflow runs without can be left out.
        !d.optional || d.chosen != self.flipped.contains(&key(d))
    }

    pub fn flip(&mut self, d: &PrepareDownload) {
        if d.optional && !self.flipped.remove(&key(d)) {
            self.flipped.insert(key(d));
        }
    }

    /// The other file this row takes now, if any.
    pub fn other<'a>(&self, d: &'a PrepareDownload) -> Option<&'a graft_core::PrepareOther> {
        let (plugin, model) = self.instead.get(&key(d))?;
        d.others
            .iter()
            .find(|o| o.plugin == *plugin && o.model == *model)
    }

    /// Takes the other file `at` of the row, or the proposed one for `None`.
    pub fn take(&mut self, d: &PrepareDownload, at: Option<usize>) {
        match at.and_then(|i| d.others.get(i)) {
            Some(o) => self
                .instead
                .insert(key(d), (o.plugin.clone(), o.model.clone())),
            None => self.instead.remove(&key(d)),
        };
    }

    /// What this row downloads: its title, and its size.
    pub fn file(&self, d: &PrepareDownload) -> (String, u64) {
        match self.other(d) {
            Some(o) => (o.title.clone(), o.bytes),
            None => (d.title.clone(), d.left_bytes),
        }
    }

    /// Everything that is downloaded: the ticked rows and the Python parts.
    pub fn total(&self, plan: &PreparePlan) -> u64 {
        let python = plan.python.as_ref().map_or(0, |p| p.bytes);
        let rows = plan.downloads.iter().filter(|d| self.ticked(d));
        python + rows.map(|d| self.file(d).1).sum::<u64>()
    }

    pub fn files(&self, plan: &PreparePlan) -> usize {
        plan.downloads.iter().filter(|d| self.ticked(d)).count()
            + usize::from(plan.python.is_some())
    }

    /// The answer: the rows left out, and the files taken instead.
    pub fn answer(&self, plan: &PreparePlan) -> (Vec<Key>, Vec<Key>) {
        let skip = plan.downloads.iter().filter(|d| !self.ticked(d));
        let instead = plan.downloads.iter().filter(|d| self.ticked(d));
        let instead = instead.filter_map(|d| self.instead.get(&key(d)).cloned());
        (skip.map(key).collect(), instead.collect())
    }
}

/// "Install what Text to video needs", with everything it needs.
pub(super) fn plan(
    panel: &mut AssistantPanel,
    req: &ApprovalRequest,
    plan: &PreparePlan,
    cx: &mut Cx,
) -> Div {
    let choices = panel.cards.plans.get(&req.id).cloned().unwrap_or_default();
    let total = choices.total(plan);
    let space = plan.free_bytes.is_none_or(|free| free >= total);
    let me = cx.entity();
    let rows = plan.downloads.iter().enumerate().map(|(ix, d)| {
        let on = choices.ticked(d);
        let (title, bytes) = choices.file(d);
        let lead = match d.optional {
            true => {
                let (me, id, row) = (me.clone(), req.id.clone(), d.clone());
                Checkbox::new(("plan-tick", ix))
                    .checked(on)
                    .aria_label(format!("Download {}", d.title))
                    .on_click(move |_, _, cx| {
                        me.update(cx, |this, cx| {
                            this.cards.plans.entry(id.clone()).or_default().flip(&row);
                            cx.notify();
                        })
                    })
                    .into_any_element()
            }
            false => div()
                .size(theme::px_size(tk::Size::ChatIcon))
                .flex_none()
                .child(icon(Icon::Models, tk::Size::ChatIcon, tk::ColorRole::Muted))
                .into_any_element(),
        };
        let facts = row_facts(d, &choices);
        let others = (!d.others.is_empty()).then(|| {
            let current = choices
                .other(d)
                .map(|o| (o.plugin.clone(), o.model.clone()));
            let proposed = d.title.clone();
            let mut all = vec![(None, proposed, d.left_bytes, current.is_none())];
            for (i, o) in d.others.iter().enumerate() {
                let here = current == Some((o.plugin.clone(), o.model.clone()));
                all.push((Some(i), o.title.clone(), o.bytes, here));
            }
            div()
                .w_full()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .child(
                    div()
                        .type_role(tk::TypeRole::UiSmall)
                        .text_color(theme::color(tk::ColorRole::Muted))
                        .child("Another size"),
                )
                .children(all.into_iter().map(|(at, title, bytes, here)| {
                    let (me, id, row) = (me.clone(), req.id.clone(), d.clone());
                    size_choice(
                        ("plan-size", ix * 8 + at.map_or(0, |a| a + 1)),
                        format!("{title}, {}", size(bytes)),
                        here,
                    )
                    .on_click(move |_, _, cx| {
                        me.update(cx, |this, cx| {
                            this.cards
                                .plans
                                .entry(id.clone())
                                .or_default()
                                .take(&row, at);
                            cx.notify();
                        })
                    })
                }))
        });
        div()
            .w_full()
            .flex()
            .items_start()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .h(theme::px_size(tk::Size::ChatLine))
                    .flex_none()
                    .flex()
                    .items_center()
                    .child(lead),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::Xxs))
                    .when(!on, |c| c.opacity(tk::DIM_OPACITY))
                    .child(
                        div()
                            .w_full()
                            .flex()
                            .justify_between()
                            .gap(theme::px_space(tk::Space::S))
                            .child(div().min_w_0().child(title))
                            .child(
                                div()
                                    .flex_none()
                                    .text_color(theme::color(tk::ColorRole::Muted))
                                    .child(size(bytes)),
                            ),
                    )
                    .children(facts)
                    .children(others),
            )
    });
    let python = plan.python.as_ref().map(|p| {
        div()
            .w_full()
            .flex()
            .items_start()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .h(theme::px_size(tk::Size::ChatLine))
                    .flex_none()
                    .flex()
                    .items_center()
                    .child(icon(
                        Icon::Terminal,
                        tk::Size::ChatIcon,
                        tk::ColorRole::Muted,
                    )),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .w_full()
                            .flex()
                            .justify_between()
                            .gap(theme::px_space(tk::Space::S))
                            .child("Graft's Python parts")
                            .child(
                                div()
                                    .flex_none()
                                    .text_color(theme::color(tk::ColorRole::Muted))
                                    .child(size(p.bytes)),
                            ),
                    )
                    .child(small(
                        format!(
                            "The nodes of this workflow need them; {} while they are unpacked",
                            size(p.disk_bytes)
                        ),
                        tk::ColorRole::Muted,
                    ))
                    // What an environment built on demand downloads, and its licence (bpy for Sand3D).
                    .children((p.notices.iter()).map(|n| small(n.clone(), tk::ColorRole::Warn))),
            )
    });
    let here: Vec<String> = plan.found.iter().map(|f| f.name.clone()).collect();
    let words = |n: usize, what: &str| match n {
        1 => format!("1 {what}"),
        n => format!("{n} {what}s"),
    };
    let title = match choices.files(plan) {
        0 => format!("{} needs nothing to download", plan.title),
        n => format!("{} needs {}", plan.title, words(n, "download")),
    };
    let free = match (&plan.free_bytes, space) {
        (Some(free), true) => (
            format!(
                "Together {}. {} free in {}",
                size(total),
                size(*free),
                plan.folder.display()
            ),
            tk::ColorRole::Muted,
        ),
        (Some(free), false) => (
            format!(
                "{} needed, {} free in {}. Free some space, or choose another folder in Preferences",
                size(total),
                size(*free),
                plan.folder.display()
            ),
            tk::ColorRole::Error,
        ),
        (None, _) => (format!("Together {}", size(total)), tk::ColorRole::Muted),
    };
    let (yes_me, id) = (me.clone(), req.id.clone());
    let no_me = me.clone();
    let id_no = req.id.clone();
    let plan_now = plan.clone();
    frame()
        .child(head(Icon::Models, tk::ColorRole::Muted, title))
        .children(rows)
        .children(python)
        .children(
            licences(plan, &choices)
                .into_iter()
                .map(|l| note(l, tk::ColorRole::Warn)),
        )
        .children(
            plan.unknown
                .iter()
                .map(|u| note(u.message.clone(), tk::ColorRole::Warn)),
        )
        .children(
            plan.plugins
                .iter()
                .map(|p| note(p.message.clone(), tk::ColorRole::Warn)),
        )
        .children(
            plan.problems
                .iter()
                .map(|p| note(p.clone(), tk::ColorRole::Warn)),
        )
        .children((!here.is_empty()).then(|| {
            note(
                format!("Already on this PC and filled in: {}", here.join(", ")),
                tk::ColorRole::Muted,
            )
        }))
        .child(note(free.0, free.1))
        .child(
            buttons()
                .child(
                    button("question-no", "Not now", false).on_click(move |_, _, cx| {
                        no_me.update(cx, |this, cx| {
                            this.answer(&id_no, false, false, "You chose not to download", cx)
                        })
                    }),
                )
                .child(
                    button(
                        "question-yes",
                        format!("Download all, {}", size(total)),
                        true,
                    )
                    .on_click(move |_, _, cx| {
                        yes_me.update(cx, |this, cx| {
                            let choices = this.cards.plans.get(&id).cloned().unwrap_or_default();
                            let said = format!(
                                "You chose to download {} ({})",
                                words(choices.files(&plan_now), "file"),
                                size(choices.total(&plan_now))
                            );
                            this.answer_plan(&id, &plan_now, &choices, said, cx)
                        })
                    }),
                ),
        )
}

/// Why this file, where from and under which licence: one line. What a licence leaves out is said once, under the list.
fn row_facts(d: &PrepareDownload, choices: &Choices) -> Vec<Div> {
    let mut out = Vec::new();
    let why = match choices.other(d) {
        Some(o) => o.why.clone(),
        None => d.why.clone(),
    };
    let license = d.license.as_ref().map(|l| l.name.clone());
    let parts = [Some(d.source.clone()), Some(why), license];
    let line: Vec<String> = parts
        .into_iter()
        .flatten()
        .filter(|p| !p.is_empty())
        .collect();
    out.push(small(line.join(" · "), tk::ColorRole::Muted));
    if d.needs_token {
        out.push(small(
            "Its owner wants the terms accepted on its page first. The token belongs in Preferences, never in the chat",
            tk::ColorRole::Warn,
        ));
    }
    out
}

/// What the licences of the ticked rows leave out, each once: "minimax: not for the EU, ...".
fn licences(plan: &PreparePlan, choices: &Choices) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for d in plan.downloads.iter().filter(|d| choices.ticked(d)) {
        let Some(l) = d.license.as_ref().filter(|l| !l.note.is_empty()) else {
            continue;
        };
        let said = format!("The licence {} leaves out: {}", l.name, l.note);
        if !out.contains(&said) {
            out.push(said);
        }
    }
    out
}

fn small(text: impl Into<SharedString>, ink: tk::ColorRole) -> Div {
    div()
        .w_full()
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(ink))
        .child(text.into())
}

/// One of the sizes of a file: a small button, lit when it is the one.
fn size_choice(id: (&'static str, usize), label: String, on: bool) -> Stateful<Div> {
    div()
        .id(id)
        .role(Role::RadioButton)
        .aria_label(label.clone())
        .tab_index(1)
        .px(theme::px_space(tk::Space::S))
        .py(theme::px_space(tk::Space::Xxs))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(theme::color(match on {
            true => tk::ColorRole::Accent,
            false => tk::ColorRole::Border,
        }))
        .cursor_pointer()
        .hover(|s| s.bg(theme::color(tk::ColorRole::Field)))
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::BorderActive)))
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(match on {
            true => tk::ColorRole::Foreground,
            false => tk::ColorRole::Muted,
        }))
        .child(label)
}

#[cfg(test)]
mod tests {
    use super::Choices;
    use graft_assistant::fake::prepare;

    #[test]
    fn the_total_follows_the_ticks_and_the_sizes() {
        let plan = prepare::plan();
        let mut choices = Choices::default();
        let all = plan.download_bytes;
        assert_eq!(choices.total(&plan), all);
        // The turbo LoRA is optional: left out, its 1.96 GB go.
        let lora = plan.downloads.iter().find(|d| d.model == "turbo").unwrap();
        choices.flip(lora);
        assert_eq!(choices.total(&plan), all - lora.left_bytes);
        // A row the workflow needs has no tick to press.
        let model = &plan.downloads[0];
        choices.flip(model);
        assert!(choices.ticked(model));
        // The larger file of the model row takes its size.
        choices.take(model, Some(0));
        let int8 = &model.others[0];
        assert_eq!(
            choices.total(&plan),
            all - lora.left_bytes - model.left_bytes + int8.bytes
        );
        choices.take(model, None);
        assert_eq!(choices.total(&plan), all - lora.left_bytes);
    }

    #[test]
    fn what_a_licence_leaves_out_is_said_once() {
        let plan = prepare::plan();
        let said = super::licences(&plan, &Choices::default());
        assert_eq!(said.len(), 1, "four rows share it: {said:?}");
        assert!(said[0].contains("No use in the EU"));
    }

    #[test]
    fn the_answer_names_the_rows_left_out_and_the_files_taken_instead() {
        let plan = prepare::plan();
        let mut choices = Choices::default();
        let lora = plan.downloads.iter().find(|d| d.model == "turbo").unwrap();
        choices.flip(lora);
        choices.take(&plan.downloads[0], Some(0));
        let (skip, instead) = choices.answer(&plan);
        assert_eq!(skip, [("graft-example".to_owned(), "turbo".to_owned())]);
        assert_eq!(
            instead,
            [("graft-example".to_owned(), "video-int8".to_owned())]
        );
        // A row that is left out takes no other file.
        choices.take(lora, None);
        assert_eq!(choices.files(&plan), 5);
    }
}
