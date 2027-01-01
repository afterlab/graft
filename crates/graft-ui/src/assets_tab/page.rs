//! The page of an asset: its files as large as there is room, what a prompt makes of it, who uses it and its earlier
//! versions. Tags are saved at once; everything else is changed in the dialog.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::AssetsExt as _;
use graft_tokens as tk;
use graft_types::fs_util::size_label;
use graft_types::{
    Asset, AssetFile, AssetFileState, AssetId, AssetUse, AssetVersion, FileKind, FileState,
};
use std::collections::HashMap;
use std::path::PathBuf;

use super::card::play_plate;
use super::shelf::Place;
use super::tab::AssetsView;
use super::thumbs::{self, Small};
use super::{after, dialog, explains, read_out, tag_chip, words};
use crate::chrome::icon_button;
use crate::dialog::{Ask, confirm};
use crate::file_dialog::{Purpose, open_files};
use crate::gallery::stage::Places;
use crate::icons::{Icon, icon};
use crate::models::controls::{link, small, tab_stop, table, table_row};
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button, with_icon};

/// What the page shows, read in the background.
pub struct PageData {
    pub asset: Asset,
    pub deleted: bool,
    /// Where the files of all versions are, by SHA-256.
    pub files: HashMap<String, FileState>,
    pub uses: Vec<AssetUse>,
    /// The LoRAs of the asset that are not installed, by SHA-256.
    pub missing: Vec<String>,
}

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

/// A name with a quiet line under it, taking the room that is left.
/// `id` is its own on the page; `said` is what a screen reader reads after the name.
fn named(
    id: impl Into<ElementId>,
    name: impl Into<SharedString>,
    said: impl std::fmt::Display,
    about: impl IntoElement,
) -> Stateful<Div> {
    let name = name.into();
    div()
        .id(id)
        .role(Role::Paragraph)
        .aria_label(format!("{name}. {said}"))
        .flex_1()
        .min_w_0()
        .child(
            div()
                .truncate()
                .type_role(tk::TypeRole::RowTitle)
                .child(name),
        )
        .child(about)
}

/// The same with a quiet line below the name.
fn lines(
    id: impl Into<ElementId>,
    name: impl Into<SharedString>,
    line: impl Into<SharedString>,
) -> Stateful<Div> {
    let line = line.into();
    named(id, name, line.clone(), quiet(line))
}

fn quiet(text: impl Into<SharedString>) -> Div {
    small(text, tk::ColorRole::Muted)
}

fn file_id(f: &AssetFile) -> SharedString {
    format!("asset-about-{}", f.label).into()
}

/// How wide a picture is beside others of the same height.
fn weight(f: &AssetFile) -> f32 {
    let shape = match (f.width, f.height) {
        (Some(w), Some(h)) if h > 0 => w as f32 / h as f32,
        _ => 1.0,
    };
    shape.clamp(0.75, 1.8)
}

/// Pictures in rows of three at most; a fourth alone would stand under three, so four are two and two.
fn rows_of(count: usize) -> usize {
    if count == 4 { 2 } else { 3 }
}

impl AssetsView {
    /// Reads what the page shows, when a page is open.
    pub(super) fn read_page(&mut self, cx: &mut Context<Self>) {
        let Place::Asset(id, _) = self.place.clone() else {
            self.data = None;
            return;
        };
        if self.data.as_ref().is_some_and(|d| d.asset.id != id) {
            self.data = None;
        }
        let Some(engine) = super::engine(cx) else {
            return;
        };
        let of = id.clone();
        let read = async move {
            let assets = engine.assets();
            let asset = assets.get(of.clone()).await?;
            let Some(asset) = asset else { return Ok(None) };
            let query = graft_types::AssetQuery {
                deleted: true,
                ..Default::default()
            };
            let gone = assets.list(query).await?.assets;
            let mut files = HashMap::new();
            for v in &asset.versions {
                let all = assets
                    .files(of.clone(), Some(v.n))
                    .await
                    .unwrap_or_default();
                files.extend(
                    all.into_iter()
                        .map(|f: AssetFileState| (f.sha256.to_string(), f.state)),
                );
            }
            let have = engine.models().list(&Default::default());
            let missing: Vec<String> = asset
                .versions
                .iter()
                .flat_map(|v| &v.loras)
                .filter(|l| {
                    // A file whose content was not read yet counts by its name.
                    !have.iter().any(|e| match &e.sha256 {
                        Some(sha) => *sha == l.sha256,
                        None => words::file_name(&e.name) == words::file_name(&l.name),
                    })
                })
                .map(|l| l.sha256.to_string())
                .collect();
            Ok::<_, graft_core::CoreError>(Some(PageData {
                deleted: gone.iter().any(|a| a.id == of),
                uses: assets.used_by(of).await?,
                asset,
                files,
                missing,
            }))
        };
        crate::rt::call(cx, read, move |this, data, cx| {
            if !matches!(&this.place, Place::Asset(now, _) if *now == id) {
                return;
            }
            match data {
                Ok(None) => this.page_is_gone(cx),
                Ok(data) => this.data = data,
                Err(e) => after::failed(words::failure(&e), cx),
            }
            cx.notify();
        });
    }

    /// How many versions stand before the current one or beside it.
    pub(super) fn earlier(&self) -> usize {
        let data = self.data.as_ref();
        data.map_or(0, |d| d.asset.versions.len().saturating_sub(1))
    }

    /// Asks, naming the workflows that hold one, and removes every version but the current one.
    pub(super) fn remove_earlier(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(d) = &self.data else { return };
        let (id, rev, current) = (d.asset.id.clone(), d.asset.rev, d.asset.current);
        let old = d.asset.versions.iter().map(|v| v.n);
        let old: Vec<u32> = old.filter(|n| *n != current).collect();
        let mut holds: Vec<String> = (d.uses.iter())
            .filter(|u| u.version != current)
            .map(|u| format!("“{}” uses version {}", u.title, u.version))
            .collect();
        holds.dedup();
        let bytes: u64 = old.iter().map(|n| words::added_bytes(&d.asset, *n)).sum();
        let title = match old.len() {
            1 => format!("Remove the other version of @{}?", d.asset.name),
            n => format!("Remove {n} other versions of @{}?", d.asset.name),
        };
        let mut ask = Ask::danger(title, "Remove").text(format!(
            "Version {current} stays. This frees up to {}; files that only the others had are removed for good.",
            size_label(bytes)
        ));
        if !holds.is_empty() {
            ask = ask.text(format!(
                "{} and could not run any more, until it takes version {current}.",
                holds.join(", ")
            ));
        }
        window.defer(cx, move |window, cx| {
            confirm(ask, window, cx, move |_, cx| {
                let Some(engine) = super::engine(cx) else {
                    return;
                };
                let done =
                    crate::rt::spawn(
                        async move { engine.assets().remove_versions(id, rev, old).await },
                    );
                super::when(done, cx, |done, cx| match done {
                    Ok(c) => after::done(
                        format!("Only version {} is left.", c.asset.current),
                        &[c],
                        cx,
                    ),
                    Err(e) => after::failed(format!("Not removed: {}", words::failure(&e)), cx),
                });
            });
        });
    }

    fn change(&mut self, edit: graft_types::AssetEdit, said: String, cx: &mut Context<Self>) {
        let (Some(engine), Some(d)) = (super::engine(cx), &self.data) else {
            return;
        };
        let (id, rev) = (d.asset.id.clone(), d.asset.rev);
        let answer = crate::rt::spawn(async move { engine.assets().edit(id, rev, edit).await });
        super::when(answer, cx, move |done, cx| match done {
            Ok(c) if said.is_empty() => after::edited(&[c], cx),
            Ok(c) => after::done(said, &[c], cx),
            Err(e) => after::failed(format!("Not saved: {}", words::failure(&e)), cx),
        });
    }

    /// Another version, or another file, becomes part of a new Save.
    fn use_version(&mut self, n: u32, window: &mut Window, cx: &mut Context<Self>) {
        let Some(id) = self.data.as_ref().map(|d| d.asset.id.clone()) else {
            return;
        };
        let edit = graft_types::AssetEdit {
            current: Some(n),
            ..Default::default()
        };
        self.change(edit, format!("Version {n} is used from now on."), cx);
        self.go(Place::Asset(id, None), window, cx);
    }

    /// A linked file with other content is taken as it is now, as a new version.
    fn take_changed(&mut self, file: AssetFile, path: PathBuf, cx: &mut Context<Self>) {
        let Some(now) = self.data.as_ref().and_then(|d| d.asset.now()) else {
            return;
        };
        let files = now.files.iter().map(|f| match f.sha256 == file.sha256 {
            true => graft_types::FileInput::of(graft_types::FileSource::Path {
                path: path.clone(),
                link: true,
            })
            .label(f.label.clone()),
            false => graft_types::FileInput::keep(f.sha256.clone()).label(f.label.clone()),
        });
        let edit = graft_types::AssetEdit {
            files: Some(files.collect()),
            ..Default::default()
        };
        self.change(edit, String::new(), cx);
    }

    fn find_file(&mut self, file: AssetFile, cx: &mut Context<Self>) {
        let Some(id) = self.data.as_ref().map(|d| d.asset.id.clone()) else {
            return;
        };
        let start = super::files::start_dir(cx);
        let chosen = open_files(Purpose::FindAssetFile, false, &start, cx);
        cx.spawn(async move |_, cx| {
            let Some(path) = chosen.await.and_then(|p| p.into_iter().next()) else {
                return;
            };
            cx.update(|cx| {
                let Some(engine) = super::engine(cx) else {
                    return;
                };
                let answer = crate::rt::spawn(async move {
                    engine.assets().find_file(id, file.sha256, path).await
                });
                super::when(answer, cx, |done, cx| match done {
                    Ok(c) => after::done("The file is found again.", &[c], cx),
                    Err(e) => after::failed(words::failure(&e), cx),
                });
            });
        })
        .detach();
    }

    // ----- drawing -----

    fn trail(&self, cx: &mut Context<Self>) -> Div {
        let kind = self.data.as_ref().map(|d| match d.deleted {
            true => (Place::Deleted, "Deleted"),
            false => (Place::Kind(d.asset.kind), words::kinds(d.asset.kind)),
        });
        let to = |id: &'static str, label: &'static str, place: Place, cx: &mut Context<Self>| {
            let me = cx.entity().downgrade();
            link(id, label, move |window, cx| {
                me.update(cx, |this, cx| this.go(place.clone(), window, cx))
                    .ok();
            })
            .text_color(theme::color(tk::ColorRole::Muted))
        };
        div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::Xs))
            .text_color(theme::color(tk::ColorRole::Muted))
            .child(
                tab_stop(icon_button("assets-back", Icon::Back, false, true))
                    .aria_label("Back")
                    .on_click(cx.listener(|this, _, window, cx| {
                        if !this.back(window, cx) {
                            this.go(Place::All, window, cx);
                        }
                    })),
            )
            .child(to("assets-trail", "Assets", Place::All, cx))
            .children(kind.map(|(place, label)| {
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child("/")
                    .child(to("assets-trail-kind", label, place, cx))
            }))
    }

    pub(super) fn page(
        &mut self,
        width: Pixels,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let top = self.trail(cx).pt(theme::px_space(tk::Space::L));
        let Some(d) = self.data.take() else {
            return div()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::L))
                .child(top)
                .into_any_element();
        };
        let wanted = match &self.place {
            Place::Asset(_, Some(n)) => d.asset.version_no(*n),
            _ => None,
        };
        let version = wanted.or(d.asset.now()).cloned().unwrap_or_default();
        let aside = match width < theme::scaled(tk::library::ASIDE_FROM) {
            true => theme::scaled(tk::library::ASIDE_SMALL),
            false => theme::scaled(tk::library::ASIDE),
        };
        let gap = theme::px_space(tk::Space::Xxl);
        let stacked = width < theme::scaled(tk::library::STACKED);
        let main = match stacked {
            true => width,
            false => width - aside - gap,
        };
        let left = self.main(&d, &version, main, window, cx);
        let right = self.aside(&d, &version, window, cx);
        self.data = Some(d);
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .child(top)
            .child(
                div()
                    .flex()
                    .when(stacked, |f| f.flex_col())
                    .items_start()
                    .gap(gap)
                    .child(left.w(main).flex_none())
                    .child(right.w(if stacked { width } else { aside }).flex_none()),
            )
            .into_any_element()
    }

    fn main(
        &mut self,
        d: &PageData,
        v: &AssetVersion,
        width: Pixels,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let a = &d.asset;
        let name = format!("@{}", a.name);
        let about = format!(
            "{} · {}, {} · version {}",
            words::kind(a.kind),
            words::files(v.files.len()),
            size_label(words::bytes(&v.files)),
            v.n
        );
        let head = div()
            .child(
                div()
                    .id("assets-title")
                    .role(Role::Heading)
                    .aria_level(1)
                    .aria_label(name.clone())
                    .type_role(tk::TypeRole::PageTitle)
                    .child(name.clone()),
            )
            .child(read_out(
                "asset-about",
                div()
                    .pt(theme::px_space(tk::Space::Xs))
                    .text_color(theme::color(tk::ColorRole::Muted)),
                about,
            ));
        let old = v.n != a.current;
        let banner = (old || d.deleted).then(|| self.banner(d, v, cx));
        let seen: Vec<&AssetFile> = (v.files.iter())
            .filter(|f| matches!(f.kind, FileKind::Picture | FileKind::Video))
            .collect();
        let others: Vec<&AssetFile> = (v.files.iter())
            .filter(|f| !matches!(f.kind, FileKind::Picture | FileKind::Video))
            .collect();
        let gap = theme::px_space(tk::Space::M);
        let per = rows_of(seen.len());
        let rows: Vec<Div> = seen
            .chunks(per)
            .map(|row| {
                let all: f32 = row.iter().map(|f| weight(f)).sum();
                // A row that is not full keeps the height of the others and does not grow.
                let share = all.max(tk::assets::PAGE_ROW);
                let room = f32::from(width) - f32::from(gap) * (row.len() as f32 - 1.0);
                let pictures: Vec<_> = row
                    .iter()
                    .map(|f| {
                        let wide = px((room * weight(f) / share).floor());
                        self.picture(d, f, wide, window, cx)
                    })
                    .collect();
                div().flex().gap(gap).children(pictures)
            })
            .collect();
        let others: Vec<_> = others
            .into_iter()
            .map(|f| self.other(d, f, window, cx))
            .collect();
        let prompt = self.in_a_prompt(d, v);
        let description = self.description(d, v, cx);
        let loras = (!v.loras.is_empty()).then(|| self.loras(d, v));
        let space = theme::px_space(tk::Space::Xl);
        div()
            .flex()
            .flex_col()
            .gap(space)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(gap)
                    .child(head)
                    .children(banner)
                    .children(rows),
            )
            .children(
                (!others.is_empty()).then(|| div().flex().flex_col().gap(gap).children(others)),
            )
            .child(part("In a prompt", prompt))
            .child(part("Description", description))
            .children(loras.map(|l| part("LoRAs", l)))
    }

    /// Over an earlier version, or a deleted asset: what one looks at, and the way back.
    fn banner(&self, d: &PageData, v: &AssetVersion, cx: &mut Context<Self>) -> Stateful<Div> {
        let a = &d.asset;
        let (id, n) = (a.id.clone(), v.n);
        let (text, buttons) = match d.deleted {
            true => (
                "This asset is deleted. Workflows that use it cannot run until it is restored."
                    .to_owned(),
                vec![
                    button("asset-restore", "Restore", ButtonKind::Primary, true).on_click(
                        cx.listener(move |this, _, _, cx| this.restore(vec![id.clone()], cx)),
                    ),
                ],
            ),
            false => (
                format!(
                    "Version {n} of {}. Version {} is the one in use.",
                    a.last.max(a.current),
                    a.current
                ),
                vec![
                    button(
                        "asset-to-current",
                        format!("Show version {}", a.current),
                        ButtonKind::Secondary,
                        true,
                    )
                    .on_click(cx.listener(move |this, _, window, cx| {
                        this.go(Place::Asset(id.clone(), None), window, cx)
                    })),
                    button(
                        "asset-again",
                        "Use this one again",
                        ButtonKind::Primary,
                        true,
                    )
                    .on_click(
                        cx.listener(move |this, _, window, cx| this.use_version(n, window, cx)),
                    ),
                ],
            ),
        };
        div()
            .id("asset-banner")
            .role(Role::Status)
            .aria_label(text.clone())
            .w_full()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .px(theme::px_space(tk::Space::M))
            .py(theme::px_space(tk::Space::S))
            .rounded(theme::px_radius(tk::Radius::Large))
            .border_1()
            .border_color(theme::color(tk::ColorRole::Border))
            .bg(theme::color(tk::ColorRole::Surface))
            .child(icon(
                if d.deleted { Icon::Trash } else { Icon::Clock },
                tk::Size::Icon,
                tk::ColorRole::Muted,
            ))
            .child(
                div()
                    .flex_1()
                    .min_w(theme::scaled(tk::library::SEARCH_MIN))
                    .child(text),
            )
            .children(buttons)
    }

    /// What is wrong with a file, and what can be done about it.
    fn trouble(
        &self,
        d: &PageData,
        f: &AssetFile,
        cx: &mut Context<Self>,
    ) -> Option<(SharedString, Stateful<Div>)> {
        let id = SharedString::from(format!("asset-fix-{}", f.label));
        let file = f.clone();
        match d.files.get(f.sha256.as_str())? {
            FileState::Ready { .. } => None,
            FileState::Gone { path } => Some((
                match f.link.is_some() {
                    true => format!("The file is not there any more: {}", path.display()),
                    false => "The copy in the library is gone.".to_owned(),
                }
                .into(),
                button(id, "Find file…", ButtonKind::Secondary, true)
                    .on_click(cx.listener(move |this, _, _, cx| this.find_file(file.clone(), cx))),
            )),
            FileState::Changed { path } => {
                let path = path.clone();
                Some((
                    "The file was changed outside Graft.".into(),
                    button(id, "Take it as a new version", ButtonKind::Secondary, true).on_click(
                        cx.listener(move |this, _, _, cx| {
                            this.take_changed(file.clone(), path.clone(), cx)
                        }),
                    ),
                ))
            }
        }
    }

    fn picture(
        &mut self,
        d: &PageData,
        f: &AssetFile,
        width: Pixels,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let high = theme::scaled(tk::assets::PAGE_PICTURE);
        let key: SharedString = format!("{}/{}", d.asset.id, f.label).into();
        let radius = theme::px_radius(tk::Radius::Large);
        let line = theme::px_size(tk::Size::Hairline);
        let inner = size(width - line * 2.0, high - line * 2.0);
        let alt = words::alt(f, d.asset.alt.get(f.sha256.as_str()));
        let trouble = self.trouble(d, f, cx);
        let path = match d.files.get(f.sha256.as_str()) {
            Some(FileState::Ready { path }) => Some(path.clone()),
            _ => None,
        };
        let corners = Corners::all(radius - line);
        let face = if let Some((why, fix)) = trouble {
            div()
                .size_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(theme::px_space(tk::Space::S))
                .p(theme::px_space(tk::Space::M))
                .child(icon(
                    Icon::ErrorCircle,
                    tk::Size::IconLarge,
                    tk::ColorRole::Error,
                ))
                .child(div().text_center().child(why))
                .child(fix)
        } else {
            // The file itself: its small picture would be soft at this size.
            let small = match (f.kind, &path) {
                (FileKind::Picture, Some(path)) => Some(Small::Picture(path.as_path().into())),
                _ => thumbs::seen(&d.asset.id, f, window, cx).map(|s| s.small.clone()),
            };
            let film = path.clone().filter(|_| f.kind == FileKind::Video);
            let face = thumbs::face(small.as_ref(), f.kind, inner, corners, true, window, cx);
            face.relative()
                .child(self.places.mark(key.clone(), corners))
                .children(film.map(|film| self.page_play(&key, &f.label, film)))
        };
        let bad = matches!(
            d.files.get(f.sha256.as_str()),
            Some(FileState::Gone { .. } | FileState::Changed { .. })
        );
        let shown = div()
            .id(SharedString::from(format!("asset-file-{}", f.label)))
            .role(Role::Image)
            .aria_label(alt)
            .w(width)
            .h(high)
            .rounded(radius)
            .border_1()
            .when(bad, |d| d.border_dashed())
            .border_color(theme::color(match bad {
                true => tk::ColorRole::Error,
                false => tk::ColorRole::Border,
            }))
            .child(face);
        let shown = crate::opener::opens(shown, path);
        div()
            .w(width)
            .flex_none()
            .child(shown)
            .child(self.under(f).pt(theme::px_space(tk::Space::Gutter)))
    }

    /// "face 1024 × 1024", under a file.
    fn under(&self, f: &AssetFile) -> Stateful<Div> {
        let mut facts: Vec<String> = words::measure(f).into_iter().collect();
        if f.link.is_some() {
            facts.push("stays where it is".into());
        }
        let said = f
            .said
            .as_ref()
            .filter(|s| !s.is_empty() && f.kind == FileKind::Video);
        facts.extend(said.map(|s| format!("Says: “{s}”")));
        let facts = facts.join(" · ");
        div()
            .id(file_id(f))
            .role(Role::Paragraph)
            .aria_label(format!("{}. {facts}", f.label))
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme::px_space(tk::Space::Xs))
            .child(
                div()
                    .type_role(tk::TypeRole::RowTitle)
                    .child(f.label.clone()),
            )
            .child(quiet(facts))
    }

    /// The sign on a film: a press plays it in its place, the next one ends it.
    fn page_play(&self, key: &SharedString, label: &str, path: PathBuf) -> Stateful<Div> {
        let (stage, of) = (self.stage.clone(), key.clone());
        play_plate(Icon::PlayFilled)
            .id(SharedString::from(format!("asset-play-{label}")))
            .role(Role::Button)
            .aria_label(format!("Play {label}"))
            .tab_index(0)
            .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Foreground)))
            .cursor_pointer()
            .on_click(move |_, window, cx| {
                cx.stop_propagation();
                let scale = window.scale_factor();
                stage.update(cx, |s, cx| match s.film_on() == Some(&of) {
                    true => s.leave(&of, cx),
                    false => s.play(of.clone(), &path, scale, cx),
                });
            })
    }

    /// A sound with its waveform, a text with its lines, any other file with its name.
    fn other(
        &mut self,
        d: &PageData,
        f: &AssetFile,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let card = crate::models::controls::card().p(theme::px_space(tk::Space::M));
        if let Some((why, fix)) = self.trouble(d, f, cx) {
            return card.border_color(theme::color(tk::ColorRole::Error)).child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(theme::px_space(tk::Space::M))
                    .child(icon(
                        Icon::ErrorCircle,
                        tk::Size::Icon,
                        tk::ColorRole::Error,
                    ))
                    .child(lines(file_id(f), f.label.clone(), why))
                    .child(fix),
            );
        }
        let path = match d.files.get(f.sha256.as_str()) {
            Some(FileState::Ready { path }) => Some(path.clone()),
            _ => None,
        };
        let seen = thumbs::seen(&d.asset.id, f, window, cx);
        match f.kind {
            FileKind::Sound => {
                let key: SharedString = format!("{}/{}", d.asset.id, f.label).into();
                let plays = self.stage.read(cx).plays(&key, cx);
                let peaks = seen.as_ref().and_then(|s| match &s.small {
                    Small::Wave(peaks) => Some(peaks.clone()),
                    _ => None,
                });
                let said = f.said.as_ref().filter(|s| !s.is_empty());
                let said = match said {
                    Some(said) => format!("Says: “{said}”"),
                    None => "Nobody wrote down what is said in it".to_owned(),
                };
                card.child(sound_row(
                    &key,
                    &f.label,
                    plays,
                    peaks,
                    f.seconds.map(words::length),
                    path.map(|path| (self.stage.clone(), path)),
                    &self.places,
                ))
                .child(
                    div()
                        .id(file_id(f))
                        .role(Role::Paragraph)
                        .aria_label(format!("{}. {said}", f.label))
                        .flex()
                        .flex_wrap()
                        .gap(theme::px_space(tk::Space::Xs))
                        .pt(theme::px_space(tk::Space::S))
                        .pl(theme::scaled(tk::assets::PAGE_PLAY) + theme::px_space(tk::Space::L))
                        .child(
                            div()
                                .type_role(tk::TypeRole::RowTitle)
                                .child(f.label.clone()),
                        )
                        .child(quiet(said).flex_1()),
                )
            }
            FileKind::Text => {
                let text = seen.as_ref().and_then(|s| match &s.small {
                    Small::Text(text, n) => Some((text.clone(), *n)),
                    _ => None,
                });
                let (text, count) = text.unwrap_or_default();
                let opens = div()
                    .id(SharedString::from(format!("asset-file-{}", f.label)))
                    .role(Role::Paragraph)
                    .aria_label(format!("{}. {text}", f.label));
                card.child(
                    crate::opener::opens(opens, path)
                        .max_h(theme::scaled(tk::assets::PAGE_TEXT))
                        .overflow_hidden()
                        .type_role(tk::TypeRole::Value)
                        .text_color(
                            theme::color(tk::ColorRole::Foreground).opacity(tk::assets::TEXT_INK),
                        )
                        .child(text),
                )
                .child(
                    div()
                        .flex()
                        .gap(theme::px_space(tk::Space::Xs))
                        .pt(theme::px_space(tk::Space::S))
                        .child(
                            div()
                                .type_role(tk::TypeRole::RowTitle)
                                .child(f.label.clone()),
                        )
                        .child(quiet(words::count(count, "word", "words"))),
                )
            }
            _ => card.child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::M))
                    .child(icon(Icon::File, tk::Size::Icon, tk::ColorRole::Muted))
                    .child(lines(file_id(f), f.label.clone(), words::facts(f, true))),
            ),
        }
    }

    fn in_a_prompt(&self, d: &PageData, v: &AssetVersion) -> Div {
        let a = &d.asset;
        let called = match v.called.is_empty() {
            true => a.kind.default_called(),
            false => Some(v.called.as_str()),
        };
        let title = match called {
            Some(called) => format!("Called “{called}”"),
            None => format!("Write @{}", a.name),
        };
        let line = words::one_file(&a.name, &v.files)
            .unwrap_or_else(|| format!("@{} in any prompt sends the file", a.name));
        table([table_row().child(lines("asset-called", title, line))])
    }

    fn description(&self, d: &PageData, v: &AssetVersion, cx: &mut Context<Self>) -> Div {
        let name = &d.asset.name;
        if v.description.is_empty() {
            let id = d.asset.id.clone();
            let _ = cx;
            return div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::Xs))
                .child(explains(
                    "asset-no-words",
                    format!("There is none. Models that read words only get nothing at @{name}."),
                ))
                .when(!d.deleted, |r| {
                    r.child(link("asset-describe", "Write one", move |window, cx| {
                        dialog::edit(id.clone(), window, cx, |_, _, _| {})
                    }))
                });
        }
        div()
            .child(read_out(
                "asset-words",
                div().type_role(tk::TypeRole::Read),
                v.description.clone(),
            ))
            .child(explains(
                "asset-words-for",
                format!("Models that read words only get this at @{name}."),
            ))
    }

    fn loras(&self, d: &PageData, v: &AssetVersion) -> Div {
        let rows = v.loras.iter().enumerate().map(|(ix, l)| {
            let name = words::file_name(&l.name).to_owned();
            let mut line = format!(
                "For {}, strength {}",
                crate::models::arch_label(&l.family),
                l.strength
            );
            if !l.words.is_empty() {
                line.push_str(&format!(", with the words “{}”", l.words));
            }
            let missing = d.missing.iter().any(|sha| *sha == l.sha256.as_str());
            let page = l
                .source
                .clone()
                .filter(|s| missing && s.starts_with("https://"));
            let said = match missing {
                true => format!("{line}. Not in the Model library"),
                false => line.clone(),
            };
            table_row()
                .child(named(("asset-lora", ix), name.clone(), said, quiet(line)))
                .when(missing, |r| {
                    r.child(
                        div()
                            .flex()
                            .items_center()
                            .gap(theme::px_space(tk::Space::Xs))
                            .child(icon(
                                Icon::Warning,
                                tk::Size::IconSmall,
                                tk::ColorRole::Warn,
                            ))
                            .child(small("Not in the Model library", tk::ColorRole::Warn)),
                    )
                })
                .children(page.map(|page| {
                    let host = page.split('/').nth(2).unwrap_or_default().to_owned();
                    link(
                        SharedString::from(format!("asset-lora-{name}")),
                        format!("Its page on {host}"),
                        move |_, cx| cx.open_url(&page),
                    )
                }))
        });
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(table(rows))
            .child(explains(
                "asset-loras-stay",
                "The files stay in the Model library and are never exported.",
            ))
    }

    fn aside(
        &mut self,
        d: &PageData,
        v: &AssetVersion,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let a = &d.asset;
        let id = a.id.clone();
        let _ = window;
        let actions = (!d.deleted).then(|| {
            let flow = super::canvas(cx).map(|c| c.read(cx).workflow_title());
            let used = match flow {
                Some(flow) => format!("Use in {flow}"),
                None => "Use".to_owned(),
            };
            let high = theme::px_size(tk::Size::ListRow);
            let (used_id, edit_id, more_id) = (id.clone(), id.clone(), id.clone());
            div()
                .flex()
                .gap(theme::px_space(tk::Space::S))
                .p(theme::px_space(tk::Space::M))
                .rounded(theme::px_radius(tk::Radius::Large))
                .border_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .bg(theme::color(tk::ColorRole::Surface))
                .child(
                    // The name of the workflow may be longer than the button: it ends in dots, and the hint has all of it.
                    button("asset-use", "", ButtonKind::Primary, true)
                        .aria_label(used.clone())
                        .flex_1()
                        .min_w_0()
                        .h(high)
                        .child(div().min_w_0().truncate().child(used.clone()))
                        .tooltip(move |window, cx| {
                            use gpui_kit::component::tooltip::Tooltip;
                            Tooltip::new(used.clone()).build(window, cx)
                        })
                        .on_click(move |_, window, cx| {
                            super::use_in_workflow(used_id.clone(), window, cx)
                        }),
                )
                .child(
                    with_icon(
                        button("asset-edit", "Edit", ButtonKind::Secondary, true),
                        Icon::Edit,
                        tk::ColorRole::Foreground,
                    )
                    .flex_1()
                    .min_w_0()
                    .h(high)
                    .on_click(move |_, window, cx| {
                        dialog::edit(edit_id.clone(), window, cx, |_, _, _| {})
                    }),
                )
                .child(
                    tab_stop(icon_button("asset-more", Icon::More, false, true))
                        .aria_label("More")
                        .size(high)
                        .flex_none()
                        .rounded(theme::px_radius(tk::Radius::Medium))
                        .bg(theme::color(tk::ColorRole::Field))
                        .border_color(theme::color(tk::ColorRole::BorderHover))
                        .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                            this.menu(&more_id, e.position(), window, cx)
                        })),
                )
        });
        let tags = self.page_tags(d, cx);
        let uses = self.used_by(d, cx);
        let versions = self.versions(d, v, cx);
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xl))
            .children(actions)
            .children(tags.map(|t| part("Tags", t)))
            .child(part("Used by", uses))
            .child(part("Versions", versions))
    }

    fn page_tags(&self, d: &PageData, cx: &mut Context<Self>) -> Option<Div> {
        if d.deleted {
            return None;
        }
        let id = d.asset.id.clone();
        let chips: Vec<_> = (d.asset.tags.iter().enumerate())
            .map(|(ix, tag)| {
                let (id, gone) = (id.clone(), tag.clone());
                tag_chip(("asset-page-tag", ix), tag.clone(), move |_, cx| {
                    let Some(engine) = super::engine(cx) else {
                        return;
                    };
                    let (id, tag) = (id.clone(), gone.clone());
                    let answer = crate::rt::spawn(async move {
                        engine.assets().tag(vec![id], vec![], vec![tag]).await
                    });
                    let said = format!("Removed the tag {gone}.");
                    super::when(answer, cx, move |done, cx| match done {
                        Ok(changes) => after::done(said, &changes, cx),
                        Err(e) => after::failed(words::failure(&e), cx),
                    });
                })
            })
            .collect();
        let add = with_icon(
            button("asset-tag-add", "Add tag", ButtonKind::Secondary, true),
            Icon::Plus,
            tk::ColorRole::Foreground,
        )
        .on_click(
            cx.listener(move |this, _, window, cx| this.add_tag(vec![id.clone()], window, cx)),
        );
        Some(
            div()
                .flex()
                .flex_wrap()
                .gap(theme::px_space(tk::Space::Gutter))
                .children(chips)
                .child(add),
        )
    }

    fn used_by(&self, d: &PageData, cx: &mut Context<Self>) -> Div {
        if d.uses.is_empty() {
            return div().child(explains("asset-unused", "No workflow uses it yet."));
        }
        let current = d.asset.current;
        let _ = cx;
        let open = |u: &AssetUse| u.doc.is_some();
        let rows = d.uses.iter().enumerate().map(|(ix, u)| {
            let old = u.version != current;
            let version = format!("version {}", u.version);
            let line = match old {
                true => div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .when(open(u), |r| r.child(quiet("open ·")))
                    .child(icon(Icon::Clock, tk::Size::IconSmall, tk::ColorRole::Warn))
                    .child(small(version, tk::ColorRole::Warn)),
                false if open(u) => quiet(format!("open · {version}")),
                false => quiet(version),
            };
            let of = u.clone();
            let mut said = format!("version {}", u.version);
            if open(u) {
                said.insert_str(0, "open, ");
            }
            if old {
                said.push_str(&format!(", {current} is the newest"));
            }
            let about = named(("asset-user", ix), u.title.clone(), said, line);
            table_row().child(about).child(
                button(("asset-used", ix), "Open", ButtonKind::Secondary, true)
                    .aria_label(format!("Open {}", u.title))
                    .on_click(move |_, window, cx| show_workflow(&of, window, cx)),
            )
        });
        let behind = after::behind(&d.asset, cx).filter(|_| !d.deleted);
        let asset = d.asset.clone();
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(table(rows))
            .children(behind.map(|who| {
                let one = who.starts_with("1 ");
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .child(explains("asset-behind", who))
                    .child(link(
                        "asset-update",
                        if one { "Update it" } else { "Update them" },
                        move |_, cx| after::update(&asset, cx),
                    ))
            }))
    }

    fn versions(&self, d: &PageData, shown: &AssetVersion, cx: &mut Context<Self>) -> Div {
        let a = &d.asset;
        let id: AssetId = a.id.clone();
        let mut all: Vec<&AssetVersion> = a.versions.iter().collect();
        all.sort_by_key(|v| std::cmp::Reverse(v.n));
        let rows: Vec<Div> = all
            .iter()
            .enumerate()
            .map(|(ix, v)| {
                let what = words::change(v, all.get(ix + 1).copied());
                let made = words::when(&v.made);
                let mut line = vec![made, what];
                line.extend(v.made_by.clone().map(|by| format!("made by {by}")));
                line.retain(|t| !t.is_empty());
                let (id, n) = (id.clone(), v.n);
                let to = (n != a.current).then_some(n);
                table_row()
                    .child(lines(
                        ("asset-version-row", ix),
                        format!("Version {n}"),
                        line.join(" · "),
                    ))
                    .children(Some(words::added_bytes(a, n)).filter(|b| *b > 0).map(|b| {
                        div()
                            .flex_none()
                            .type_role(tk::TypeRole::Value)
                            .text_color(theme::color(tk::ColorRole::Muted))
                            .child(size_label(b))
                    }))
                    .when(n != shown.n, |r| {
                        r.child(
                            button(
                                ("asset-version", n as usize),
                                "View",
                                ButtonKind::Secondary,
                                true,
                            )
                            .aria_label(format!("View version {n}"))
                            .on_click(cx.listener(
                                move |this, _, window, cx| {
                                    this.go(Place::Asset(id.clone(), to), window, cx)
                                },
                            )),
                        )
                    })
            })
            .collect();
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(table(rows))
            .child(explains(
                "asset-keeps",
                "A workflow keeps the version it was made with.",
            ))
    }
}

/// Goes to a workflow that uses an asset, opening it when it is not.
fn show_workflow(of: &AssetUse, window: &mut Window, cx: &mut App) {
    let number = super::canvas(cx).and_then(|c| {
        let doc = of.doc.as_deref()?;
        let all = c.read(cx).workflows();
        let named = |w: &crate::canvas::WorkflowInfo| w.doc.as_ref().is_some_and(|d| d.0 == doc);
        all.iter().position(named).map(|ix| ix + 1)
    });
    let action: Box<dyn Action> = match (number, &of.path) {
        (Some(number), _) => Box::new(crate::actions::GoToWorkflow { number }),
        (None, Some(path)) => Box::new(crate::actions::OpenRecent { path: path.clone() }),
        (None, None) => return after::failed("This workflow is not open any more.", cx),
    };
    window.dispatch_action(action, cx);
}

/// The play button, the waveform and the length of a sound.
fn sound_row(
    key: &SharedString,
    label: &str,
    plays: bool,
    peaks: Option<crate::gallery::cover::Peaks>,
    length: Option<String>,
    source: Option<(Entity<crate::gallery::stage::Stage>, PathBuf)>,
    places: &Places,
) -> Div {
    let glyph = if plays { Icon::PauseFilled } else { Icon::Play };
    let verb = if plays { "Pause" } else { "Play" };
    let of = key.clone();
    let press = div()
        .id(SharedString::from(format!("asset-play-{label}")))
        .debug_selector({
            let label = label.to_owned();
            move || format!("asset-play-{label}")
        })
        .role(Role::Button)
        .aria_label(format!("{verb} {label}"))
        .tab_index(0)
        .size(theme::scaled(tk::assets::PAGE_PLAY))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Divider))
        .bg(theme::color(tk::ColorRole::Field))
        .hover(|s| s.bg(theme::color(tk::ColorRole::ChromeLit)))
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::AccentHover)))
        .cursor_pointer()
        .child(icon(glyph, tk::Size::Icon, tk::ColorRole::Foreground))
        .when_some(source, |d, (stage, path)| {
            d.on_click(move |_, _, cx| stage.update(cx, |s, cx| s.press(of.clone(), &path, cx)))
        });
    div()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::L))
        .child(press)
        .child(
            div()
                .relative()
                .flex_1()
                .min_w_0()
                .h(theme::scaled(tk::assets::PAGE_WAVE))
                .children(peaks.map(|peaks| {
                    div()
                        .size_full()
                        .relative()
                        .child(thumbs::wave(peaks.clone(), thumbs::sound_ink()))
                        .child(places.mark_wave(key, peaks))
                })),
        )
        .children(length.map(|length| {
            div()
                .flex_none()
                .type_role(tk::TypeRole::Value)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(length)
        }))
}
