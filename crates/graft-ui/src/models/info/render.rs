//! Drawing the page of a file: its picture or the icon of its kind, what it is, the words that trigger it, notes, and at
//! the side what one does with it, who uses it and the values it starts with. What the file says of itself is folded.

use gpui_kit::component::Sizable;
use gpui_kit::component::input::{Input, InputState, Textarea};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::InstalledFile;
use graft_tokens as tk;
use graft_types::fs_util::size_label;

use super::panel::{InfoPane, NOT_SET};
use crate::actions;
use crate::icons::{Icon, icon};
use crate::models::controls::{link, small, table, table_row};
use crate::models::library::installed;
use crate::models::shelf;
use crate::models::view::{Row, format_name};
use crate::pick_list;
use crate::popup;
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button, chip};

/// Characters of a description shown.
const DESCRIPTION_MAX: usize = 600;

/// A part of the page under its heading.
fn part(title: &'static str, body: impl IntoElement) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::S))
        .child(
            div()
                .id(title)
                .role(Role::Heading)
                .aria_level(2)
                .aria_label(title)
                .type_role(tk::TypeRole::Title)
                .child(title),
        )
        .child(body)
}

/// A name and its value, the value at the right.
fn fact(name: &'static str, value: impl IntoElement) -> Div {
    table_row()
        .child(
            div()
                .flex_none()
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(name),
        )
        // A long value wraps; its name never does.
        .child(div().flex_1().min_w_0().text_right().child(value))
}

impl InfoPane {
    /// The picture beside the model, else the icon of its kind on a quiet field.
    fn cover(&self, row: &Row, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let preview = self.info.as_ref().and_then(|i| i.preview.clone());
        let line = theme::px_size(tk::Size::Hairline);
        let (width, stacked) = self.room;
        let aside = match stacked {
            true => Pixels::ZERO,
            false => self.aside() + theme::px_space(tk::Space::Xl),
        };
        let wide = (width - aside).max(line);
        let high = match preview.is_some() {
            true => wide * tk::library::PAGE_RATIO,
            false => theme::scaled(tk::library::FILE_COVER),
        };
        let radius = theme::px_radius(tk::Radius::Large);
        let picture = preview
            .and_then(|p| crate::gallery::pictures::picture(&p, size(wide, high), window, cx));
        let kind = crate::display::words(&row.kind);
        div()
            .w_full()
            .h(high)
            .flex_none()
            .flex()
            .flex_col()
            .items_center()
            .justify_center()
            .gap(theme::px_space(tk::Space::S))
            .overflow_hidden()
            .rounded(radius)
            .bg(theme::color(tk::ColorRole::Field))
            .map(|d| match picture {
                Some(p) => d.child(
                    img(p)
                        .size_full()
                        .object_fit(ObjectFit::Cover)
                        .rounded(radius),
                ),
                None => d
                    .child(icon(
                        installed::kind_icon(&row.kind),
                        tk::Size::IconLarge,
                        tk::ColorRole::Muted,
                    ))
                    .child(small(kind, tk::ColorRole::Muted)),
            })
    }

    fn aside(&self) -> Pixels {
        theme::scaled(match self.room.0 < theme::scaled(tk::library::ASIDE_FROM) {
            true => tk::library::ASIDE_SMALL,
            false => tk::library::ASIDE,
        })
    }

    fn head(row: &Row, about: String) -> Div {
        let name = row.leaf.strip_suffix(".safetensors").unwrap_or(&row.leaf);
        let name = SharedString::from(name.to_owned());
        div()
            .child(
                div()
                    .id("library-title")
                    .role(Role::Heading)
                    .aria_level(1)
                    .aria_label(name.clone())
                    .type_role(tk::TypeRole::PageTitle)
                    .child(name),
            )
            .child(
                div()
                    .text_color(theme::color(tk::ColorRole::Muted))
                    .child(about),
            )
    }

    fn words_row(id: &'static str, words: &[String], cx: &mut Context<Self>) -> Div {
        let one = |(i, w): (usize, &String)| {
            let text = w.clone();
            crate::models::controls::tab_stop(
                div()
                    .id((id, i))
                    .role(Role::Button)
                    .aria_label(SharedString::from(format!("Copy {w}")))
                    .rounded(theme::px_radius(tk::Radius::Small))
                    .cursor_pointer()
                    .child(chip(w.clone(), tk::ColorRole::Foreground)),
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                cx.write_to_clipboard(ClipboardItem::new_string(text.clone()));
                this.notice = Some(format!("Copied “{text}”"));
                cx.notify();
            }))
        };
        div()
            .flex()
            .flex_wrap()
            .gap(theme::px_space(tk::Space::Xs))
            .children(words.iter().enumerate().map(one).collect::<Vec<_>>())
    }

    /// What the file says of itself: its header, its hash and the rule that recognised it.
    fn facts(&self, row: &Row, cx: &mut Context<Self>) -> Div {
        let d = &row.entry.detected;
        let open = self.facts;
        // Its caret stands at the edge of the page, as the other headings do.
        let fold = crate::rows::fold_heading("model-facts", "File", open, 0)
            .pl_0()
            .tab_index(0)
            .on_click(cx.listener(|this, _, _, cx| {
                this.facts = !this.facts;
                cx.notify();
            }))
            .on_key_down(cx.listener(|this, e: &KeyDownEvent, _, cx| {
                match crate::rows::turn(&e.keystroke.key, Some(this.facts)) {
                    Some(crate::rows::Turn::Open) => this.facts = true,
                    Some(crate::rows::Turn::Close) => this.facts = false,
                    _ => return,
                }
                cx.stop_propagation();
                cx.notify();
            }));
        if !open {
            return div().child(fold);
        }
        let sha = row.sha().map(str::to_owned);
        let hash = sha.clone().unwrap_or_else(|| "Not known yet".to_owned());
        let hash = div()
            .type_role(tk::TypeRole::Value)
            .child(hash.chars().take(16).collect::<String>())
            .map(|d| match sha {
                Some(sha) => div()
                    .flex()
                    .justify_end()
                    .gap(theme::px_space(tk::Space::S))
                    .child(d)
                    .child(link("model-copy-hash", "Copy", move |_, cx| {
                        cx.write_to_clipboard(ClipboardItem::new_string(sha.clone()))
                    })),
                None => d,
            });
        let mut rows = vec![
            fact("Name in workflows", row.entry.name.clone()),
            fact("Format", format_name(row.entry.format)),
        ];
        if let Some(dtype) = &d.dtype {
            rows.push(fact("Precision", dtype.clone()));
        }
        if !d.capabilities.is_empty() {
            rows.push(fact("Can", d.capabilities.join(", ")));
        }
        rows.push(fact("SHA-256", hash));
        rows.push(fact("Recognised by", row.why()));
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .child(fold)
            .child(crate::rows::inside_of(Pixels::ZERO, 1, table(rows)))
    }

    /// Size, use, workflows and folder.
    fn use_of(&self, row: &Row, file: Option<&InstalledFile>, since_ms: u64) -> Div {
        let zone = jiff::tz::TimeZone::system();
        let now = installed::now_ms();
        let used = match file.and_then(|f| f.last_used_ms) {
            Some(ms) => installed::used(ms, now, &zone),
            None if since_ms > 0 => {
                let since = installed::date(since_ms, &zone).unwrap_or_default();
                format!("Not since {since}")
            }
            None => "Not yet".to_owned(),
        };
        let uses = file.map(|f| f.used_by.clone()).unwrap_or_default();
        let by = match uses.len() {
            0 => div().child("None").into_any_element(),
            n => {
                let text = match n {
                    1 => uses[0].title.clone(),
                    n => format!("{n} workflows"),
                };
                let all = uses.clone();
                link("model-uses", text, |_, _| {})
                    .on_click(move |e, window, cx| {
                        popup::open(installed::use_menu(&all), e.position(), window, cx)
                    })
                    .into_any_element()
            }
        };
        let path = row.entry.path.clone();
        let folder = path.parent().unwrap_or(&path).to_path_buf();
        let whole = folder.display().to_string();
        let folder = link(
            "model-reveal",
            installed::short_folder(&folder),
            move |_, cx| cx.reveal_path(&path),
        )
        .tooltip(move |window, cx| popup::tooltip(whole.clone(), window, cx));
        table([
            fact("Size", size_label(row.entry.size)),
            fact("Last used", used),
            fact("Used by", by),
            fact("Folder", folder),
        ])
    }

    /// The press that puts it to use, and the way to the trash.
    fn presses(&self, row: &Row, file: Option<&InstalledFile>, cx: &mut Context<Self>) -> Div {
        let path = row.entry.path.clone();
        let loads = self.shelf.as_ref().is_some_and(|s| {
            let shelf = s.read(cx);
            shelf.catalog.loads.contains_key(&path)
        });
        let kept = file.and_then(|f| f.kept);
        let (gone, name) = (path.clone(), row.leaf.clone());
        let shelf = self.shelf.clone();
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::S))
            .when(loads, |d| {
                d.child(
                    button(
                        "model-use",
                        "Use in the workflow",
                        ButtonKind::Primary,
                        true,
                    )
                    .w_full()
                    .on_click(move |_, window, cx| {
                        let path = path.clone();
                        window.dispatch_action(Box::new(actions::UseModel { path }), cx)
                    }),
                )
            })
            .when_some(shelf.filter(|_| file.is_some()), |d, shelf| {
                d.child(
                    button(
                        "model-trash",
                        "Move to trash",
                        ButtonKind::Secondary,
                        kept.is_none(),
                    )
                    .w_full()
                    .on_click(move |_, window, cx| {
                        let files = vec![gone.clone()];
                        shelf::throw_away(&shelf, files, name.clone(), window, cx)
                    }),
                )
            })
            .children(kept.map(|k| small(format!("{}.", k.why()), tk::ColorRole::Muted)))
    }

    /// What the samplers it feeds are set to when it is picked.
    fn starts(&self, cx: &mut Context<Self>) -> Option<Div> {
        let e = self.editors.as_ref()?;
        let label = |text: &'static str| {
            div()
                .flex_1()
                .min_w_0()
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(text)
        };
        let field = |name: &'static str, state: &Entity<InputState>| {
            table_row().child(label(name)).child(
                div()
                    .w(theme::scaled(tk::library::COL_FOLDER))
                    .child(Input::new(state).small().aria_label(name)),
            )
        };
        let list = |name: &'static str, sampler: bool, now: &Option<String>| {
            let mut all = self.choices[usize::from(!sampler)].clone();
            // One a plugin had that is not installed now stays as it is.
            all.extend(
                now.iter()
                    .filter(|n| !all.contains(n))
                    .cloned()
                    .collect::<Vec<_>>(),
            );
            let mut items = vec![pick_list::Item::new(NOT_SET).on(now.is_none())];
            let of = |c: &String| {
                pick_list::Item::new(crate::display::words(c)).on(now.as_ref() == Some(c))
            };
            items.extend(all.iter().map(of));
            let me = cx.entity();
            let pick = move |ix: usize, _: &mut Window, cx: &mut App| {
                let value = ix.checked_sub(1).and_then(|ix| all.get(ix)).cloned();
                me.update(cx, |this, cx| this.choose(sampler, value, cx))
            };
            table_row()
                .child(label(name))
                .child(pick_list::dropdown(name, name, items, pick))
        };
        Some(part(
            "Start values",
            div()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::S))
                .child(table([
                    list("Sampler", true, &e.sampler),
                    list("Scheduler", false, &e.scheduler),
                    field("Steps", &e.steps),
                    field("CFG", &e.cfg),
                    field("Shift", &e.shift),
                ]))
                .child(small(
                    "Set in the samplers this model feeds when you pick it in a loader.",
                    tk::ColorRole::Muted,
                )),
        ))
    }

    fn civitai(&self, row: &Row, cx: &mut Context<Self>) -> Div {
        let known = self.info.as_ref().and_then(|i| i.civitai.as_ref());
        let page = known.and_then(|c| c.url());
        let name = known.map(|c| div().child(c.label()));
        let can = self.busy.is_none() && !row.entry.is_folder() && row.sha().is_some();
        let label = match self.busy {
            Some(_) => "Looking up…",
            None if name.is_some() => "Look up again",
            None => "Look up on Civitai",
        };
        let said = match row.sha().is_none() && !row.entry.is_folder() {
            true => "This waits until the content of the file is known.",
            false => {
                "Sends only the SHA-256 of this file to civitai.com, and only when you press it."
            }
        };
        part(
            "Civitai",
            div()
                .flex()
                .flex_col()
                .items_start()
                .gap(theme::px_space(tk::Space::S))
                .children(name)
                .children(page.map(|url| {
                    link("model-info-civitai-open", "Open the page", move |_, cx| {
                        cx.open_url(&url)
                    })
                }))
                .child(
                    button("model-info-lookup", label, ButtonKind::Secondary, can)
                        .on_click(cx.listener(|this, _, _, cx| this.civitai_lookup(cx))),
                )
                .child(small(said, tk::ColorRole::Muted)),
        )
    }

    fn page(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let Some(row) = self.row.clone() else {
            return Empty.into_any_element();
        };
        let info = self.info.clone().unwrap_or_default();
        let all = self.shelf.as_ref().map(|s| s.read(cx).all.clone());
        let file = all.as_ref().and_then(|all| {
            let mut files = all.files.iter();
            files.find(|f| f.path == row.entry.path).cloned()
        });
        let since = all.map_or(0, |a| a.since_ms);
        // A trainer writes a name of its own there ("sdxl_base_v1-0"); Graft's is the one to read.
        let base = info.base_model.clone().filter(|b| !b.contains('_'));
        let base = base.or_else(|| {
            let arch = row.entry.detected.arch.as_ref();
            arch.map(|a| crate::models::arch_label(a.as_str()))
        });
        let kind = crate::display::words(&row.kind);
        let about = match base {
            Some(base) => format!("{kind} for {base}"),
            None => kind,
        };
        let mut words = info.trigger_words();
        words.dedup();
        let description = info.description.as_ref().map(|d| {
            let mut text: String = d.chars().take(DESCRIPTION_MAX).collect();
            if d.chars().count() > DESCRIPTION_MAX {
                text.push('…');
            }
            text
        });
        let notes = self.editors.as_ref().map(|e| {
            div()
                .w_full()
                .h(theme::px_size(tk::Size::NodePromptMinHeight) * 2.0)
                .rounded(theme::px_radius(tk::Radius::Medium))
                .border_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .bg(theme::color(tk::ColorRole::Field))
                .overflow_hidden()
                .child(
                    Textarea::new(&e.notes)
                        .aria_label("Notes")
                        .appearance(false)
                        .bordered(false)
                        .size_full()
                        .px(theme::px_space(tk::Space::S))
                        .py(theme::px_space(tk::Space::S)),
                )
        });
        let typed = self
            .editors
            .as_ref()
            .map(|e| Input::new(&e.words).aria_label("Trigger words of your own"));
        let sidecar = info.sidecar.file_name().map(|n| {
            let name = n.to_string_lossy().into_owned();
            small(
                format!("Kept beside the model as {name}."),
                tk::ColorRole::Muted,
            )
        });
        // Only what belongs to it: a VAE has no words, and nothing starts with a sampler of its own.
        let speaks = matches!(row.kind.as_str(), "lora" | "checkpoint" | "embedding");
        let starts = matches!(row.kind.as_str(), "lora" | "checkpoint" | "diffusion_model");
        let gap = theme::px_space(tk::Space::Xl);
        let (width, stacked) = self.room;
        let aside = self.aside();
        let presses = self.presses(&row, file.as_ref(), cx);
        let use_of = self.use_of(&row, file.as_ref(), since);
        let left = div()
            .when(stacked, |d| d.w_full())
            .when(!stacked, |d| d.w(width - aside - gap))
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::L))
            .child(Self::head(&row, about))
            .child(self.cover(&row, window, cx))
            .when(speaks || !words.is_empty(), |d| {
                let body = div()
                    .flex()
                    .flex_col()
                    .gap(theme::px_space(tk::Space::S))
                    .when(!words.is_empty(), |d| {
                        d.child(Self::words_row("model-info-word", &words, cx))
                    })
                    .children(typed);
                d.child(part("Trigger words", body))
            })
            .when(!info.top_tags.is_empty(), |d| {
                let tags = Self::words_row("model-info-tag", &info.top_tags, cx);
                d.child(part("Trained with", tags))
            })
            .children(description.map(|t| part("Description", div().child(t))))
            .children(notes.map(|n| {
                part(
                    "Notes",
                    div()
                        .flex()
                        .flex_col()
                        .gap(theme::px_space(tk::Space::Xs))
                        .child(n)
                        .children(sidecar),
                )
            }));
        let right = div()
            .when(stacked, |d| d.w_full())
            .when(!stacked, |d| d.w(aside))
            .flex_none()
            .flex()
            .flex_col()
            .gap(gap)
            .child(presses)
            .child(use_of)
            .children(starts.then(|| self.starts(cx)).flatten())
            .when(speaks, |d| d.child(self.civitai(&row, cx)))
            .child(self.facts(&row, cx));
        div()
            .flex()
            .when(stacked, |d| d.flex_col())
            .items_start()
            .gap(gap)
            .child(left)
            .child(right)
            .into_any_element()
    }
}

impl Render for InfoPane {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.editors(window, cx);
        // "Saved", or why not: beside the pointer's place it would be in the way, so it stands over the page's end.
        let notice = self.notice.clone().map(|text| {
            let ink = match text.starts_with("Not saved") {
                true => tk::ColorRole::Error,
                false => tk::ColorRole::Muted,
            };
            div()
                .id("model-info-said")
                .role(Role::Status)
                .aria_label(SharedString::from(text.clone()))
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .when(text == "Saved", |d| {
                    d.child(icon(Icon::Check, tk::Size::IconSmall, tk::ColorRole::Ok))
                })
                .child(small(text, ink))
        });
        let page = self.page(window, cx);
        div()
            .id("model-info")
            .track_focus(&self.focus)
            .w_full()
            .flex()
            .flex_col()
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .child(
                // Its height is always there, so the page does not jump when something is said.
                div()
                    .h(theme::px_size(tk::Size::Control))
                    .flex()
                    .items_center()
                    .justify_end()
                    .children(notice),
            )
            .child(page)
    }
}
