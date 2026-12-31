//! Import…: what is in a file of assets, or in the folder of a Character card, before anything of it is taken. Each asset can
//! be left out or get another name; one with a name that is taken here comes with a free one.

use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{AssetsExt as _, CoreError, LocalEngine};
use graft_tokens as tk;
use graft_types::asset_names::{check_name, name_key};
use graft_types::fs_util::size_label;
use graft_types::{ImportChoice, ImportItem, ImportPlan, ImportState};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use super::card::tick_box;
use super::{after, files, read_out, words};
use crate::dialog::{self, Dialog, Held, Width};
use crate::file_dialog::{Purpose, open_files};
use crate::icons::icon;
use crate::models::controls::{small, table, table_row};
use crate::theme::{self, StyledExt};

/// Asks for a file and shows what is in it.
pub fn choose(window: &mut Window, cx: &mut App) {
    let chosen = open_files(Purpose::OpenAssets, false, &files::start_dir(cx), cx);
    window
        .spawn(cx, async move |cx| {
            let Some(file) = chosen.await.and_then(|p| p.into_iter().next()) else {
                return;
            };
            cx.update(|window, cx| open(file, window, cx)).ok();
        })
        .detach();
}

/// Shows what is in `file`; Import takes it.
pub fn open(file: PathBuf, window: &mut Window, cx: &mut App) {
    let Some(engine) = super::engine(cx) else {
        return;
    };
    let (asked, from) = (engine.clone(), file.clone());
    let answer = crate::rt::spawn(async move {
        let plan = asked.assets().import_plan(from).await?;
        let names = asked.assets().names().await?;
        Ok::<_, CoreError>((plan, names))
    });
    super::when_in(answer, window, cx, move |read, window, cx| match read {
        Ok((plan, names)) => {
            let taken = names.iter().map(|n| (n.id.clone(), name_key(&n.name)));
            let taken = taken.collect();
            dialog::open(window, cx, |held, window, cx| {
                ImportDialog::new(engine, file, plan, taken, held, window, cx)
            });
        }
        Err(e) => after::failed(format!("Nothing was imported: {}", words::failure(&e)), cx),
    });
}

struct Line {
    item: ImportItem,
    take: bool,
    name: Entity<InputState>,
    _follow: Subscription,
}

pub struct ImportDialog {
    engine: Arc<LocalEngine>,
    file: PathBuf,
    lines: Vec<Line>,
    taken: Vec<(graft_types::AssetId, String)>,
    held: Held,
    busy: bool,
    error: Option<String>,
}

/// What an import does with an asset, for its line.
fn state(item: &ImportItem, taken: &[(graft_types::AssetId, String)]) -> String {
    let here = taken.iter().any(|(id, _)| *id == item.asset.id);
    match item.state {
        ImportState::New => "new".to_owned(),
        ImportState::NameTaken => format!("@{} is taken here", item.asset.name),
        ImportState::NewVersions if !here => format!("brings back your deleted @{}", item.name),
        ImportState::NewVersions => format!("adds versions to your @{}", item.name),
        ImportState::Same => "you have it already".to_owned(),
    }
}

impl ImportDialog {
    fn new(
        engine: Arc<LocalEngine>,
        file: PathBuf,
        plan: ImportPlan,
        taken: Vec<(graft_types::AssetId, String)>,
        held: Held,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let lines = plan.assets.into_iter().map(|item| {
            let name = cx.new(|cx| {
                InputState::new(window, cx)
                    .placeholder("name")
                    .default_value(item.name.clone())
            });
            let follow = cx.subscribe(&name, |this: &mut Self, _, e: &InputEvent, cx| {
                if matches!(e, InputEvent::Change) {
                    this.error = None;
                    cx.notify();
                }
            });
            Line {
                take: item.state != ImportState::Same,
                item,
                name,
                _follow: follow,
            }
        });
        Self {
            engine,
            file,
            lines: lines.collect(),
            taken,
            held,
            busy: false,
            error: None,
        }
    }

    /// What is wrong with the names of those that are taken, by their line.
    fn problems(&self, cx: &App) -> Vec<Option<String>> {
        let mut seen = HashSet::new();
        let lines = self.lines.iter().map(|line| {
            if !line.take || !renames(&line.item) {
                return None;
            }
            let typed = line.name.read(cx).value();
            let name = match check_name(&typed) {
                Ok(name) => name,
                Err(e) => return Some(e),
            };
            let key = name_key(&name);
            let twice = !seen.insert(key.clone());
            let here = (self.taken.iter()).any(|(id, k)| *k == key && *id != line.item.asset.id);
            (twice || here).then(|| format!("There is an asset @{name} already."))
        });
        lines.collect()
    }

    fn count(&self) -> usize {
        self.lines.iter().filter(|l| l.take).count()
    }

    fn import(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let choices = self.lines.iter().map(|l| {
            let typed = l
                .name
                .read(cx)
                .value()
                .trim()
                .trim_start_matches('@')
                .to_owned();
            ImportChoice {
                id: l.item.asset.id.clone(),
                name: renames(&l.item).then_some(typed),
                skip: !l.take,
            }
        });
        let choices: Vec<ImportChoice> = choices.collect();
        let (engine, file) = (self.engine.clone(), self.file.clone());
        self.busy = true;
        cx.notify();
        let answer = crate::rt::spawn(async move { engine.assets().import(file, choices).await });
        cx.spawn_in(window, async move |this, cx| {
            let Ok(done) = answer.recv().await else {
                return;
            };
            this.update_in(cx, |this, window, cx| match done {
                Ok(changes) => {
                    dialog::close(window, cx);
                    let names = words::names(changes.iter().map(|c| c.asset.name.as_str()));
                    after::done(format!("Imported {names}."), &changes, cx);
                }
                Err(e) => {
                    this.busy = false;
                    this.error = Some(words::failure(&e));
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
    }

    fn line(&self, ix: usize, wrong: Option<String>, cx: &mut Context<Self>) -> Div {
        let line = &self.lines[ix];
        let a = &line.item.asset;
        let same = line.item.state == ImportState::Same;
        let on = line.take;
        let tick = div()
            .id(("import-take", ix))
            .debug_selector(move || format!("import-take-{ix}"))
            .role(Role::CheckBox)
            .aria_label(format!(
                "Import @{}, {}",
                a.name,
                state(&line.item, &self.taken)
            ))
            .aria_toggled(if on { Toggled::True } else { Toggled::False })
            .size(theme::px_size(tk::Size::Control))
            .flex_none()
            .flex()
            .items_center()
            .justify_center()
            .rounded(theme::px_radius(tk::Radius::Small))
            .border_1()
            .border_color(transparent_black())
            .when(!same && !self.busy, |d| {
                d.tab_index(0)
                    .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::AccentHover)))
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.lines[ix].take = !this.lines[ix].take;
                        this.error = None;
                        cx.notify();
                    }))
            })
            .when(same, |d| d.opacity(tk::DIM_OPACITY))
            .child(tick_box(on));
        let facts = [
            words::kind(a.kind).to_owned(),
            words::files(a.files.len()),
            size_label(words::bytes(&a.files)),
            state(&line.item, &self.taken),
        ];
        let name = match renames(&line.item) {
            true => super::dialog::tall(Input::new(&line.name))
                .prefix(super::dialog::at_sign())
                .aria_label(match &wrong {
                    Some(e) => format!("Name of @{} here. {e}", a.name),
                    None => format!("Name of @{} here", a.name),
                })
                .disabled(self.busy || !on)
                .when(wrong.is_some(), |i| {
                    i.border_color(theme::color(tk::ColorRole::Error))
                })
                .into_any_element(),
            false => div()
                .truncate()
                .type_role(tk::TypeRole::RowTitle)
                .child(format!("@{}", line.item.name))
                .into_any_element(),
        };
        table_row()
            .child(tick)
            .child(icon(
                words::icon(a.kind),
                tk::Size::Icon,
                tk::ColorRole::Muted,
            ))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(small(facts.join(" · "), tk::ColorRole::Muted))
                    .children(wrong.map(|e| {
                        small(e.clone(), tk::ColorRole::Error)
                            .id(("import-problem", ix))
                            .role(Role::Alert)
                            .aria_label(e)
                    })),
            )
            .child(
                div()
                    .w(theme::scaled(tk::assets::ROW_NAME))
                    .flex_none()
                    .child(name),
            )
    }
}

/// Those that come in as an asset of their own can get another name; one the library has keeps its name.
fn renames(item: &ImportItem) -> bool {
    matches!(item.state, ImportState::New | ImportState::NameTaken)
}

impl Render for ImportDialog {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let n = self.count();
        let problems = self.problems(cx);
        let good = problems.iter().all(Option::is_none);
        let rows: Vec<Div> = problems
            .into_iter()
            .enumerate()
            .map(|(ix, wrong)| self.line(ix, wrong, cx))
            .collect();
        let bytes = (self.lines.iter()).filter(|l| l.take).map(|l| l.item.bytes);
        let bytes: u64 = bytes.sum();
        let name = self
            .file
            .file_name()
            .map(|n| n.to_string_lossy().into_owned());
        let foot = match n {
            0 => "Nothing is chosen.".to_owned(),
            _ if bytes == 0 => "The library has these files already, nothing is copied.".to_owned(),
            _ => format!("Copies {} into the library.", size_label(bytes)),
        };
        let error = self.error.clone().map(|e| {
            let e = format!("Nothing was imported. {e}");
            small(e.clone(), tk::ColorRole::Error)
                .id("import-error")
                .role(Role::Alert)
                .aria_label(e)
        });
        let main = match (self.busy, n) {
            (true, _) => "Importing…".to_owned(),
            (_, 0) => "Import".to_owned(),
            _ => format!("Import {}", words::assets(n)),
        };
        Dialog::new("import", "Import assets", &self.held)
            .width(Width::Large)
            .busy(self.busy)
            .child(read_out(
                "import-holds",
                div(),
                format!(
                    "{} holds {}.",
                    name.unwrap_or_default(),
                    words::assets(self.lines.len())
                ),
            ))
            .child(table(rows))
            .children(error)
            .aside(read_out(
                "import-foot",
                small("", tk::ColorRole::Muted),
                foot,
            ))
            .cancel("Cancel", |_, window, cx| dialog::close(window, cx))
            .main(
                main,
                n > 0 && good,
                cx.listener(|this, _: &(), window, cx| this.import(window, cx)),
            )
    }
}
