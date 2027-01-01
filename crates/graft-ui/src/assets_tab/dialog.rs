//! The dialog Add asset and Edit @name, the only place where an asset is put together. The tab opens it, and so does
//! everything that makes an asset of something else ("Save as asset…" on a result):
//!
//! - [`add`] with a [`Start`]: files, a name, a description on offer. Nothing is stored until Save.
//! - [`edit`]: the asset as it is now. One Save is one version at most.
//! - [`add_files_to`]: the same, with more files in it ("Add to an asset…").
//!
//! What was saved is said in the window with its way back ([`super::after`]); `then` gets it too.

use gpui_kit::component::Sizable as _;
use gpui_kit::component::input::{Enter, Input, InputEvent, InputState, Textarea, TextareaState};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_core::{AssetsExt as _, CoreError, LocalEngine};
use graft_tokens as tk;
use graft_types::asset_names::name_key;
use graft_types::fs_util::size_label;
use graft_types::{AssetChange, AssetError, AssetId, AssetKind, AssetLora, FileKind, FileState};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use super::draft::{self, At, Draft, Found};
use super::thumbs::{self, Small};
use super::{after, explains, files, words};
use crate::dialog::{self, Dialog, Held, Width};
use crate::file_dialog::{Purpose, open_files};
use crate::icons::{Icon, icon};
use crate::models::controls::{link, small, tab_stop};
use crate::models::loader::DragGhost;
use crate::theme::{self, StyledExt};
use crate::widgets::{ButtonKind, button, with_icon};
use crate::{pick_list, popup};
use graft_assistant::agent::{Describing, NoWords, Words};

/// What the dialog begins with.
#[derive(Clone, Default)]
pub struct Start {
    pub files: Vec<PathBuf>,
    /// The files are no files of the user (results, pasted pictures): they are copied, never only pointed to.
    pub must_copy: bool,
    /// Empty: guessed from the file names.
    pub name: String,
    /// The prompt a result was made with. It is offered as the description and not taken by itself.
    pub offer: Option<String>,
    /// Who made it, when it was not the user by hand.
    pub made_by: Option<String>,
    /// The files are results: the dialog is "Save as Asset", and not "Add asset".
    pub results: bool,
}

impl Start {
    pub fn files(files: Vec<PathBuf>) -> Self {
        Self {
            files,
            ..Self::default()
        }
    }
}

type Then = Rc<dyn Fn(&[AssetChange], &mut Window, &mut App)>;

/// Opens Add asset. `then` runs after a Save.
pub fn add(
    start: Start,
    window: &mut Window,
    cx: &mut App,
    then: impl Fn(&[AssetChange], &mut Window, &mut App) + 'static,
) {
    let Some(engine) = super::engine(cx) else {
        return;
    };
    let mut draft = Draft::new();
    draft.made_by = start.made_by;
    if !start.name.is_empty() {
        draft.name = graft_types::asset_names::clean_name(&start.name, "");
        draft.named = true;
    }
    let (offer, paths, must_copy) = (start.offer, start.files, start.must_copy);
    let results = start.results;
    let view = dialog::open(window, cx, |held, window, cx| {
        AssetDialog::new(engine, draft, held, Rc::new(then), window, cx)
    });
    view.update(cx, |this, cx| {
        this.results = results;
        this.opening = !paths.is_empty();
        this.offer = offer.filter(|o| !o.trim().is_empty());
        this.take(paths, must_copy, window, cx);
    });
}

/// Opens Edit of an asset. `then` runs after a Save.
pub fn edit(
    id: AssetId,
    window: &mut Window,
    cx: &mut App,
    then: impl Fn(&[AssetChange], &mut Window, &mut App) + 'static,
) {
    add_files_to(id, Vec::new(), false, window, cx, then);
}

/// Opens Edit with these files added to those there are.
pub fn add_files_to(
    id: AssetId,
    paths: Vec<PathBuf>,
    must_copy: bool,
    window: &mut Window,
    cx: &mut App,
    then: impl Fn(&[AssetChange], &mut Window, &mut App) + 'static,
) {
    let Some(engine) = super::engine(cx) else {
        return;
    };
    let asked = engine.clone();
    let answer = crate::rt::spawn(async move { asked.assets().get(id).await });
    window
        .spawn(cx, async move |cx| {
            let Ok(found) = answer.recv().await else {
                return;
            };
            cx.update(|window, cx| match found {
                Ok(Some(asset)) => {
                    let draft = Draft::of(&asset);
                    let view = dialog::open(window, cx, |held, window, cx| {
                        AssetDialog::new(engine, draft, held, Rc::new(then), window, cx)
                    });
                    view.update(cx, |this, cx| {
                        this.results = !paths.is_empty();
                        this.opening = this.results;
                        this.take(paths, must_copy, window, cx)
                    });
                }
                Ok(None) => after::failed("It is not in the library any more", cx),
                Err(e) => after::failed(words::failure(&e), cx),
            })
            .ok();
        })
        .detach();
}

/// The fields of a file.
struct Fields {
    label: Entity<InputState>,
    /// What a picture shows, or what is said in a sound.
    words: Option<Entity<InputState>>,
    _follow: Vec<Subscription>,
}

/// The fields of a LoRA.
struct LoraFields {
    strength: Entity<InputState>,
    words: Entity<InputState>,
    _follow: Vec<Subscription>,
}

/// What a model on this PC is asked to describe.
#[derive(Clone, Copy, Debug, PartialEq)]
enum About {
    Asset,
    Picture(u64),
}

enum Suggest {
    Off,
    /// Letting go of what it holds stops the model.
    Looking(About, #[allow(dead_code)] Option<Describing>),
    /// No model on this PC can look at pictures.
    NoModel,
    Failed(String),
}

/// A row of the files while it is dragged to another place.
#[derive(Clone)]
struct RowDrag(u64);

pub struct AssetDialog {
    engine: Arc<LocalEngine>,
    pub(crate) draft: Draft,
    held: Held,
    then: Then,
    name: Entity<InputState>,
    called: Entity<InputState>,
    description: Entity<TextareaState>,
    tag: Entity<InputState>,
    fields: HashMap<u64, Fields>,
    loras: Vec<LoraFields>,
    pictures: HashMap<u64, Small>,
    handles: HashMap<u64, FocusHandle>,
    /// The names of the other assets, by their keys.
    taken: HashSet<String>,
    /// How many workflows use the asset.
    used: usize,
    /// Tags of the library, the ones used most first.
    known_tags: Vec<String>,
    offer: Option<String>,
    /// It was opened with results, to keep them.
    results: bool,
    /// The files on their way are those it was opened with.
    opening: bool,
    /// Files on their way into the dialog.
    looking: usize,
    /// Files that could not be taken.
    refused: Vec<String>,
    /// Save was pressed: empty fields are said to be missing.
    tried: bool,
    error: Option<Refusal>,
    busy: bool,
    /// The type whose word stands in the empty field "Call it".
    hinted: Option<AssetKind>,
    suggest: Suggest,
    choose_lora: Option<Entity<pick_list::PickList>>,
    /// Pasted pictures were written there; they go with the dialog.
    pasted: Vec<PathBuf>,
    _follow: Vec<Subscription>,
}

#[derive(Clone, Debug, PartialEq)]
enum Refusal {
    /// The disk is full: what is missing.
    NoRoom(String),
    /// Somebody else changed the asset; what was typed is kept.
    Outdated,
    Other(String),
}

/// The dialog that is open.
#[cfg(test)]
pub(crate) fn top(window: &Window, cx: &App) -> Option<Entity<AssetDialog>> {
    dialog::top_view(window, cx)
}

impl Drop for AssetDialog {
    fn drop(&mut self) {
        // The results this dialog was made with may be cleaned up again.
        self.engine.hold_files(super::from::HOLD, &[]);
        for file in &self.pasted {
            std::fs::remove_file(file).ok();
        }
    }
}

impl AssetDialog {
    fn new(
        engine: Arc<LocalEngine>,
        draft: Draft,
        held: Held,
        then: Then,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let text =
            |value: &str, hint: SharedString, window: &mut Window, cx: &mut Context<Self>| {
                let value = value.to_owned();
                cx.new(|cx| {
                    InputState::new(window, cx)
                        .placeholder(hint)
                        .default_value(value)
                })
            };
        let name = text(&draft.name, "name".into(), window, cx);
        let called = text(
            &draft.called,
            called_by_default(draft.kind).into(),
            window,
            cx,
        );
        let tag = text("", "Add a tag".into(), window, cx);
        let description = {
            let value = draft.description.clone();
            cx.new(|cx| {
                TextareaState::new(window, cx)
                    .auto_grow(2, tk::assets::DESCRIPTION_ROWS)
                    .placeholder("What it looks like, in a sentence or two")
                    .default_value(value)
            })
        };
        let follow = vec![
            cx.subscribe(&name, |this, field, e: &InputEvent, cx| {
                if matches!(e, InputEvent::Change) {
                    let now = field.read(cx).value().trim_start_matches('@').to_owned();
                    if now != this.draft.name {
                        this.draft.name = now;
                        this.draft.named = true;
                        this.changed(cx);
                    }
                }
            }),
            cx.subscribe(&called, |this, field, e: &InputEvent, cx| {
                if matches!(e, InputEvent::Change) {
                    this.draft.called = field.read(cx).value().to_string();
                    this.changed(cx);
                }
            }),
            cx.subscribe(&description, |this, field, e: &InputEvent, cx| {
                if matches!(e, InputEvent::Change) {
                    this.draft.description = field.read(cx).value().to_string();
                    this.changed(cx);
                }
            }),
            cx.subscribe_in(&tag, window, |this, field, e: &InputEvent, window, cx| {
                match e {
                    InputEvent::Change if field.read(cx).value().contains([',', ';']) => {
                        this.take_tag(window, cx)
                    }
                    // What stands there when the field is left was meant as a tag.
                    InputEvent::Blur => this.take_tag(window, cx),
                    InputEvent::Change => cx.notify(),
                    _ => {}
                }
            }),
        ];
        let mut this = Self {
            engine,
            draft,
            held,
            then,
            name,
            called,
            description,
            tag,
            fields: HashMap::new(),
            loras: Vec::new(),
            pictures: HashMap::new(),
            handles: HashMap::new(),
            taken: HashSet::new(),
            used: 0,
            known_tags: Vec::new(),
            offer: None,
            results: false,
            opening: false,
            looking: 0,
            refused: Vec::new(),
            tried: false,
            error: None,
            busy: false,
            hinted: None,
            suggest: Suggest::Off,
            choose_lora: None,
            pasted: Vec::new(),
            _follow: follow,
        };
        this.make_fields(window, cx);
        this.make_loras(window, cx);
        this.read_library(cx);
        this
    }

    /// The names that are taken, the tags there are, and who uses this asset.
    fn read_library(&mut self, cx: &mut Context<Self>) {
        let (engine, own) = (
            self.engine.clone(),
            self.draft.was.as_ref().map(|a| a.id.clone()),
        );
        let read = async move {
            let names = engine.assets().names().await.unwrap_or_default();
            let query = graft_types::AssetQuery {
                limit: Some(0),
                ..Default::default()
            };
            let counts = engine.assets().list(query).await.map(|l| l.counts);
            let used = match &own {
                Some(id) => engine
                    .assets()
                    .used_by(id.clone())
                    .await
                    .unwrap_or_default(),
                None => Vec::new(),
            };
            let taken: HashSet<String> = (names.into_iter())
                .filter(|n| Some(&n.id) != own.as_ref())
                .map(|n| name_key(&n.name))
                .collect();
            let mut tags: Vec<_> = counts.unwrap_or_default().tags.into_iter().collect();
            tags.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
            let tags = tags.into_iter().map(|(t, _)| t).collect();
            (taken, tags, used.len())
        };
        crate::rt::call(cx, read, |this, (taken, tags, used), cx| {
            (this.taken, this.known_tags, this.used) = (taken, tags, used);
            let taken = this.taken.clone();
            if this.draft.was.is_none() && !this.draft.named && !this.draft.name.is_empty() {
                // A proposal is free from the start.
                let free = |key: &str| taken.contains(key);
                this.draft.name = graft_types::asset_names::free_name(&this.draft.name, free);
            }
            this.draft.free_parts(&taken);
            this.changed(cx);
        });
    }

    fn changed(&mut self, cx: &mut Context<Self>) {
        self.error = None;
        cx.notify();
    }

    // ---- files ----------------------------------------------------------------------------------

    /// Looks at files and puts them into the list. Nothing is stored.
    pub(super) fn take(
        &mut self,
        paths: Vec<PathBuf>,
        must_copy: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.look_at(paths, must_copy, window, cx, |this, found, window, cx| {
            this.draft.add(found);
            let free = this.taken.clone();
            this.draft.free_parts(&free);
            if !this.draft.named && !this.draft.name.is_empty() {
                let name = this.draft.name.clone();
                this.draft.name =
                    graft_types::asset_names::free_name(&name, |key| free.contains(key));
            }
            this.make_fields(window, cx);
        });
    }

    fn look_at(
        &mut self,
        paths: Vec<PathBuf>,
        must_copy: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
        then: impl FnOnce(&mut Self, Vec<Found>, &mut Window, &mut Context<Self>) + 'static,
    ) {
        if paths.is_empty() {
            return;
        }
        self.looking += 1;
        self.refused.clear();
        let answer = files::look(self.engine.clone(), paths);
        cx.spawn_in(window, async move |this, cx| {
            let looked = answer.recv().await.unwrap_or_default();
            this.update_in(cx, |this, window, cx| {
                this.looking -= 1;
                this.refused = looked.refused;
                let from = this.draft.rows.len();
                let (found, thumbs): (Vec<Found>, Vec<Small>) = looked
                    .files
                    .into_iter()
                    .map(|(path, look)| {
                        let found = Found {
                            path,
                            file: look.file,
                            must_copy,
                        };
                        (found, Small::from(look.thumb))
                    })
                    .unzip();
                let before: HashSet<u64> = this.draft.rows.iter().map(|r| r.key).collect();
                then(this, found, window, cx);
                if std::mem::take(&mut this.opening) {
                    this.draft.given = this.draft.inputs();
                    this.draft.given_name = this.draft.name.clone();
                }
                let new = this.draft.rows.iter().skip(from);
                let new = new.filter(|r| !before.contains(&r.key)).map(|r| r.key);
                for (key, thumb) in new.zip(thumbs) {
                    this.pictures.insert(key, thumb);
                }
                this.changed(cx);
            })
            .ok();
        })
        .detach();
        cx.notify();
    }

    fn choose_files(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let chosen = open_files(Purpose::AddAssetFiles, true, &files::start_dir(cx), cx);
        cx.spawn_in(window, async move |this, cx| {
            let Some(paths) = chosen.await else { return };
            this.update_in(cx, |this, window, cx| this.take(paths, false, window, cx))
                .ok();
        })
        .detach();
    }

    fn replace(&mut self, key: u64, window: &mut Window, cx: &mut Context<Self>) {
        let chosen = open_files(Purpose::AddAssetFiles, false, &files::start_dir(cx), cx);
        cx.spawn_in(window, async move |this, cx| {
            let Some(paths) = chosen.await else { return };
            this.update_in(cx, |this, window, cx| {
                let engine = this.engine.clone();
                this.looking += 1;
                let answer = files::look(engine, paths);
                cx.spawn_in(window, async move |this, cx| {
                    let looked = answer.recv().await.unwrap_or_default();
                    this.update_in(cx, |this, window, cx| {
                        this.looking -= 1;
                        this.refused = looked.refused;
                        if let Some((path, look)) = looked.files.into_iter().next() {
                            let found = Found {
                                path,
                                file: look.file,
                                must_copy: false,
                            };
                            this.draft.replace(key, found);
                            this.pictures.insert(key, look.thumb.into());
                            this.fields.remove(&key);
                            this.make_fields(window, cx);
                        }
                        this.changed(cx);
                    })
                    .ok();
                })
                .detach();
            })
            .ok();
        })
        .detach();
    }

    /// Files or a picture from the clipboard; whether there were any.
    fn paste(&mut self, item: &ClipboardItem, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let (paths, made) = files::pasted(item, &self.engine);
        let took = !paths.is_empty();
        self.pasted.extend(made.iter().cloned());
        self.take(paths, !made.is_empty(), window, cx);
        took
    }

    /// The fields of rows that have none yet; those of rows that are gone go.
    fn make_fields(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let rows: Vec<_> = self.draft.rows.clone();
        self.fields
            .retain(|key, _| rows.iter().any(|r| r.key == *key));
        for row in rows {
            let key = row.key;
            if self.fields.contains_key(&key) {
                continue;
            }
            let label = {
                let value = self.label_of(&row).to_owned();
                cx.new(|cx| {
                    InputState::new(window, cx)
                        .placeholder("label")
                        .default_value(value)
                })
            };
            let spoken = row.takes_words();
            let words = (spoken || row.file.kind == FileKind::Picture).then(|| {
                let (hint, value) = match spoken {
                    true => ("Write what is said, word for word", row.said.clone()),
                    false => ("Describe this picture", row.alt.clone()),
                };
                cx.new(|cx| {
                    InputState::new(window, cx)
                        .placeholder(hint)
                        .default_value(value)
                })
            });
            let mut follow = vec![
                cx.subscribe(&label, move |this, field, e: &InputEvent, cx| {
                    if matches!(e, InputEvent::Change) {
                        let text = field.read(cx).value().to_string();
                        let parts = this.draft.parts();
                        if let Some(row) = this.draft.row_mut(key) {
                            match parts {
                                true => row.part = text.trim_start_matches('@').to_owned(),
                                false => row.label = text,
                            }
                        }
                        this.changed(cx);
                    }
                }),
            ];
            follow.extend(words.as_ref().map(|words| {
                cx.subscribe(words, move |this, field, e: &InputEvent, cx| {
                    if matches!(e, InputEvent::Change) {
                        let text = field.read(cx).value().to_string();
                        if let Some(row) = this.draft.row_mut(key) {
                            match row.takes_words() {
                                true => row.said = text,
                                false => row.alt = text,
                            }
                        }
                        this.changed(cx);
                    }
                })
            }));
            let fields = Fields {
                label,
                words,
                _follow: follow,
            };
            self.fields.insert(key, fields);
        }
    }

    /// What the first field of a row holds: its label, or the name of the asset made of it alone.
    fn label_of<'a>(&self, row: &'a draft::Row) -> &'a str {
        match self.draft.parts() {
            true => &row.part,
            false => &row.label,
        }
    }

    fn set_apart(&mut self, apart: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.draft.apart = apart;
        self.sync(window, cx);
        self.changed(cx);
    }

    /// Fields show what the draft holds, after a change that was not typed.
    fn sync(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let set = |field: &Entity<InputState>, text: &str, window: &mut Window, cx: &mut App| {
            if field.read(cx).value() != text {
                let text = text.to_owned();
                field.update(cx, |f, cx| f.set_value(text, window, cx));
            }
        };
        set(&self.name, &self.draft.name, window, cx);
        set(&self.called, &self.draft.called, window, cx);
        if self.hinted != self.draft.kind {
            self.hinted = self.draft.kind;
            let hint = called_by_default(self.hinted);
            self.called
                .update(cx, |c, cx| c.set_placeholder(hint, window, cx));
        }
        for row in &self.draft.rows {
            let Some(fields) = self.fields.get(&row.key) else {
                continue;
            };
            set(&fields.label, self.label_of(row), window, cx);
            if let Some(words) = &fields.words {
                let text = if row.takes_words() {
                    &row.said
                } else {
                    &row.alt
                };
                set(words, text, window, cx);
            }
        }
        if self.description.read(cx).value() != self.draft.description.as_str() {
            let text = self.draft.description.clone();
            self.description
                .update(cx, |f, cx| f.set_value(text, window, cx));
        }
    }

    fn shift(&mut self, key: u64, down: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.draft.shift(key, down) {
            if let Some(handle) = self.handles.get(&key) {
                window.focus(handle, cx);
            }
            self.changed(cx);
        }
    }

    fn remove(&mut self, key: u64, window: &mut Window, cx: &mut Context<Self>) {
        let at = self.draft.rows.iter().position(|r| r.key == key);
        self.draft.remove(key);
        self.fields.remove(&key);
        self.pictures.remove(&key);
        self.sync(window, cx);
        // The keyboard goes on to the row that took its place.
        let next = at.and_then(|at| {
            let rows = &self.draft.rows;
            rows.get(at).or(rows.last()).map(|r| r.key)
        });
        match next.and_then(|key| self.handles.get(&key)) {
            Some(handle) => window.focus(handle, cx),
            None => window.focus(&self.held.frame(), cx),
        }
        self.changed(cx);
    }

    // ---- tags and LoRAs -------------------------------------------------------------------------

    fn take_tag(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let typed = draft::tags(&self.tag.read(cx).value());
        if self.tag.read(cx).value().is_empty() {
            return;
        }
        for tag in typed {
            self.add_tag(tag, cx);
        }
        self.tag.update(cx, |t, cx| t.set_value("", window, cx));
    }

    fn add_tag(&mut self, tag: String, cx: &mut Context<Self>) {
        let same = |t: &String| t.to_lowercase() == tag.to_lowercase();
        if !self.draft.tags.iter().any(same) {
            // Written as it is written elsewhere.
            let known = self.known_tags.iter().find(|t| same(t)).cloned();
            self.draft.tags.push(known.unwrap_or(tag));
        }
        self.changed(cx);
    }

    fn make_loras(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.loras.clear();
        for ix in 0..self.draft.loras.len() {
            let lora = &self.draft.loras[ix];
            let (strength, words) = (lora.strength.to_string(), lora.words.clone());
            let strength = cx.new(|cx| InputState::new(window, cx).default_value(strength));
            let words = cx.new(|cx| {
                InputState::new(window, cx)
                    .placeholder("Its trigger words")
                    .default_value(words)
            });
            let follow = vec![
                cx.subscribe(&strength, move |this, field, e: &InputEvent, cx| {
                    let typed = field
                        .read(cx)
                        .value()
                        .trim()
                        .replace(',', ".")
                        .parse::<f64>();
                    if matches!(e, InputEvent::Change)
                        && let (Ok(typed), Some(lora)) = (typed, this.draft.loras.get_mut(ix))
                        && typed.is_finite()
                    {
                        lora.strength = typed.clamp(-tk::assets::LORA_MOST, tk::assets::LORA_MOST);
                        this.changed(cx);
                    }
                }),
                cx.subscribe(&words, move |this, field, e: &InputEvent, cx| {
                    if matches!(e, InputEvent::Change)
                        && let Some(lora) = this.draft.loras.get_mut(ix)
                    {
                        lora.words = field.read(cx).value().trim().to_owned();
                        this.changed(cx);
                    }
                }),
            ];
            self.loras.push(LoraFields {
                strength,
                words,
                _follow: follow,
            });
        }
    }

    /// The LoRAs of the Model library, to pick one from.
    fn list_loras(&mut self, at: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let engine = self.engine.clone();
        let asked = engine.clone();
        let answer = crate::rt::spawn(async move {
            let query = graft_core::ModelQuery {
                kind: Some("lora".into()),
                ..Default::default()
            };
            graft_core::EngineApi::list_models(&*asked, query).await
        });
        cx.spawn_in(window, async move |this, cx| {
            let Ok(Ok(all)) = answer.recv().await else {
                return;
            };
            this.update_in(cx, |this, window, cx| {
                let names: Vec<String> = all.iter().map(|e| e.name.clone()).collect();
                let items: Vec<pick_list::Item> = all
                    .iter()
                    .map(|e| {
                        let family = e.detected.arch.as_ref().map(|a| a.to_string());
                        let family = family.map(|a| crate::models::arch_label(&a));
                        let name = e.name.rsplit('/').next().unwrap_or(&e.name);
                        pick_list::Item::new(name.to_owned())
                            .detail(family.unwrap_or_default())
                            .words(e.name.clone())
                    })
                    .collect();
                if items.is_empty() {
                    this.error = Some(Refusal::Other(
                        "There is no LoRA in the Model library yet.".into(),
                    ));
                    return cx.notify();
                }
                let me = cx.entity().downgrade();
                let list = pick_list::PickList::open(
                    "LoRAs of the Model library",
                    items,
                    at,
                    window,
                    cx,
                    move |row, window, cx| {
                        me.update(cx, |this, cx| {
                            this.choose_lora = None;
                            if let Some(name) = row.and_then(|r| names.get(r)) {
                                this.take_lora(name.clone(), window, cx);
                            }
                            cx.notify();
                        })
                        .ok();
                    },
                );
                this.choose_lora = Some(list);
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn take_lora(&mut self, name: String, window: &mut Window, cx: &mut Context<Self>) {
        let engine = self.engine.clone();
        let answer = crate::rt::spawn(async move {
            // The file is read once to know it by its content.
            tokio::task::spawn_blocking(move || engine.asset_lora(&name))
                .await
                .ok()
                .flatten()
        });
        self.looking += 1;
        cx.spawn_in(window, async move |this, cx| {
            let lora: Option<AssetLora> = answer.recv().await.ok().flatten();
            this.update_in(cx, |this, window, cx| {
                this.looking -= 1;
                match lora {
                    Some(l) if this.draft.loras.iter().any(|x| x.sha256 == l.sha256) => {}
                    Some(lora) => {
                        this.draft.loras.push(lora);
                        this.make_loras(window, cx);
                    }
                    None => {
                        this.error = Some(Refusal::Other(
                            "Graft cannot tell which models this LoRA is for, so it cannot belong to an asset.".into(),
                        ));
                        return cx.notify();
                    }
                }
                this.changed(cx);
            })
            .ok();
        })
        .detach();
    }

    // ---- Suggest --------------------------------------------------------------------------------

    /// Asks a model on this PC for words. Only the button does it; the words stand in the field until Save.
    fn suggest(&mut self, about: About, window: &mut Window, cx: &mut Context<Self>) {
        let assistant = crate::assistant::shared(&self.engine, cx);
        let rows: Vec<_> = self
            .draft
            .rows
            .iter()
            .filter(|r| r.file.kind == FileKind::Picture)
            .filter(|r| about == About::Asset || about == About::Picture(r.key))
            .map(|r| (r.path.clone(), r.file.sha256.clone()))
            .collect();
        let (engine, id) = (
            self.engine.clone(),
            self.draft.was.as_ref().map(|a| a.id.clone()),
        );
        let what = self.draft.kind.unwrap_or(AssetKind::Other).as_str();
        self.suggest = Suggest::Looking(about, None);
        let can = {
            let assistant = assistant.clone();
            crate::rt::spawn(async move {
                if !assistant.can_look().await {
                    return Err(NoWords::NoModel);
                }
                let kept = match id {
                    Some(id) => engine.assets().files(id, None).await.unwrap_or_default(),
                    None => Vec::new(),
                };
                let place = |sha| {
                    let file = kept.iter().find(|f| f.sha256 == sha)?;
                    match &file.state {
                        FileState::Ready { path } => Some(path.clone()),
                        _ => None,
                    }
                };
                let all = rows.into_iter();
                Ok(all
                    .filter_map(|(path, sha)| path.or_else(|| place(sha)))
                    .collect())
            })
        };
        cx.spawn_in(window, async move |this, cx| {
            let pictures: Vec<PathBuf> = match can.recv().await {
                Ok(Ok(pictures)) => pictures,
                Ok(Err(e)) => {
                    return this
                        .update(cx, |this, cx| this.no_words(e, cx))
                        .unwrap_or(());
                }
                Err(_) => return,
            };
            let kind = match about {
                About::Asset => Words::Asset { what },
                About::Picture(_) => Words::Picture,
            };
            let on_its_way = assistant.describe(pictures, kind);
            let answer = on_its_way.answer.clone();
            let waits = this.update(cx, |this, cx| {
                // It was stopped meanwhile.
                if !matches!(&this.suggest, Suggest::Looking(a, _) if *a == about) {
                    return false;
                }
                this.suggest = Suggest::Looking(about, Some(on_its_way));
                cx.notify();
                true
            });
            if !waits.unwrap_or(false) {
                return;
            }
            let Ok(words) = answer.recv().await else {
                return;
            };
            this.update_in(cx, |this, window, cx| match words {
                Err(e) => this.no_words(e, cx),
                Ok(words) => {
                    this.suggest = Suggest::Off;
                    match about {
                        About::Asset => this.draft.description = words,
                        About::Picture(key) => {
                            if let Some(row) = this.draft.row_mut(key) {
                                row.alt = words;
                            }
                        }
                    }
                    this.sync(window, cx);
                    this.changed(cx);
                }
            })
            .ok();
        })
        .detach();
        cx.notify();
    }

    fn no_words(&mut self, why: NoWords, cx: &mut Context<Self>) {
        self.suggest = match why {
            NoWords::NoModel => Suggest::NoModel,
            NoWords::Failed(why) => Suggest::Failed(why),
        };
        cx.notify();
    }

    // ---- Save -----------------------------------------------------------------------------------

    fn problems(&self) -> BTreeMap<At, String> {
        let mut all = self.draft.problems(&self.taken);
        if !self.tried {
            all.remove(&At::Files);
            if self.draft.name.trim().is_empty() {
                all.remove(&At::Name);
            }
        }
        all
    }

    /// Every file that was given is in.
    #[cfg(test)]
    pub(crate) fn settled(&self) -> bool {
        self.looking == 0 && !self.busy
    }

    pub(crate) fn save(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.busy || self.looking > 0 {
            return;
        }
        self.take_tag(window, cx);
        self.tried = true;
        if let Some((at, _)) = self.draft.problems(&self.taken).into_iter().next() {
            let field = match at {
                At::Name => Some(self.name.focus_handle(cx)),
                At::Label(key) => self.fields.get(&key).map(|f| f.label.focus_handle(cx)),
                At::Files => None,
            };
            if let Some(field) = field {
                window.focus(&field, cx);
            }
            return cx.notify();
        }
        if self.draft.was.is_some() && self.draft.edit().is_none() {
            return window.defer(cx, dialog::close);
        }
        self.busy = true;
        self.error = None;
        self.suggest = Suggest::Off;
        let (engine, draft) = (self.engine.clone(), self.draft.clone());
        let answer = crate::rt::spawn(async move { store(&engine, &draft).await });
        cx.spawn_in(window, async move |this, cx| {
            let Ok(done) = answer.recv().await else {
                return;
            };
            this.update_in(cx, |this, window, cx| {
                this.busy = false;
                match done {
                    Ok(changes) => {
                        let (then, new) = (this.then.clone(), this.draft.was.is_none());
                        // After the dialog is gone, so that the keyboard is back before anything else opens.
                        window.defer(cx, move |window, cx| {
                            dialog::close(window, cx);
                            match new {
                                true => after::added(&changes, cx),
                                false => after::edited(&changes, cx),
                            }
                            then(&changes, window, cx);
                        });
                    }
                    Err(Failed { error, now }) => this.refused_by(error, now, window, cx),
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
        cx.notify();
    }

    fn refused_by(
        &mut self,
        error: CoreError,
        now: Option<Box<graft_types::Asset>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let problem = match &error {
            CoreError::Asset { problem } => Some(problem),
            _ => None,
        };
        self.error = Some(match problem {
            Some(AssetError::NoRoom { .. }) => Refusal::NoRoom(words::failure(&error)),
            Some(AssetError::Outdated { .. }) if now.is_some() => {
                if let Some(now) = now {
                    self.draft.rebase(&now);
                    self.make_fields(window, cx);
                    self.make_loras(window, cx);
                    self.sync(window, cx);
                }
                Refusal::Outdated
            }
            Some(AssetError::NameTaken { name, .. }) => {
                self.taken.insert(name_key(name));
                window.focus(&self.name.focus_handle(cx), cx);
                return;
            }
            _ => Refusal::Other(words::failure(&error)),
        });
    }
}

struct Failed {
    error: CoreError,
    /// The asset as somebody else left it.
    now: Option<Box<graft_types::Asset>>,
}

/// All of it or nothing: when one of several assets is refused, those before it are taken back.
#[allow(clippy::result_large_err)]
async fn store(engine: &LocalEngine, draft: &Draft) -> Result<Vec<AssetChange>, Failed> {
    let assets = engine.assets();
    if let Some(was) = &draft.was {
        let edit = draft.edit().unwrap_or_default();
        return match assets.edit(was.id.clone(), was.rev, edit).await {
            Ok(change) => Ok(vec![change]),
            Err(error) => {
                let now = assets.get(was.id.clone()).await.ok().flatten();
                Err(Failed {
                    error,
                    now: now.filter(|a| a.rev != was.rev).map(Box::new),
                })
            }
        };
    }
    let mut done: Vec<AssetChange> = Vec::new();
    for asset in draft.new_assets() {
        match assets.add(asset).await {
            Ok(change) => done.push(change),
            Err(error) => {
                let back = done.iter().filter_map(|c| c.undo.clone()).collect();
                assets.undo(back).await.ok();
                return Err(Failed { error, now: None });
            }
        }
    }
    Ok(done)
}

fn called_by_default(kind: Option<AssetKind>) -> &'static str {
    kind.and_then(AssetKind::default_called).unwrap_or("it")
}

// ---- drawing ------------------------------------------------------------------------------------

/// The name of a field over it.
fn caption(text: impl Into<SharedString>) -> Div {
    div()
        .text_color(theme::color(tk::ColorRole::Foreground).opacity(tk::assets::TEXT_INK))
        .child(text.into())
}

/// A field as high as the lists beside it.
pub(super) fn tall(input: Input) -> Input {
    let input = input.large().rounded(theme::px_radius(tk::Radius::Medium));
    Styled::h(input, theme::scaled(tk::assets::FIELD))
}

/// The @ before a name in its field.
pub(super) fn at_sign() -> Div {
    div()
        .text_color(theme::color(tk::ColorRole::Foreground))
        // The room after what stands before a field does not grow with the scale.
        .mr(-theme::px_space(tk::Space::S) / theme::ui_scale())
        .child("@")
}

fn hint(text: impl Into<SharedString>) -> Div {
    small(text, tk::ColorRole::Muted)
}

fn problem(id: impl Into<ElementId>, text: impl Into<SharedString>) -> Stateful<Div> {
    let text = text.into();
    small(text.clone(), tk::ColorRole::Error)
        .id(id)
        .role(Role::Alert)
        .aria_label(text)
}

impl AssetDialog {
    fn name_field(&self, problems: &BTreeMap<At, String>, cx: &mut Context<Self>) -> Div {
        let wrong = problems.get(&At::Name);
        let below = match wrong {
            Some(text) => problem("asset-name-problem", text.clone()).into_any_element(),
            None if self.used > 0 => hint(format!(
                "{} it; a new name does not break {}.",
                match self.used {
                    1 => "1 workflow uses".to_owned(),
                    n => format!("{n} workflows use"),
                },
                if self.used == 1 { "it" } else { "them" }
            ))
            .into_any_element(),
            None if self.draft.name.trim().is_empty() => {
                hint("Letters, digits and _.").into_any_element()
            }
            None if self
                .draft
                .was
                .as_ref()
                .is_some_and(|a| a.name == self.draft.name) =>
            {
                hint("Letters, digits and _.").into_any_element()
            }
            None => hint("Letters, digits and _. This name is free.").into_any_element(),
        };
        let said = match wrong {
            Some(text) => format!("Name. {text}"),
            None => "Name".into(),
        };
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(caption("Name"))
            .child(self.field(
                Input::new(&self.name).prefix(at_sign()).aria_label(said),
                wrong.is_some(),
                cx,
            ))
            .child(below)
    }

    /// A field as this dialog has them, which takes files from the clipboard too.
    fn field(&self, input: Input, wrong: bool, cx: &mut Context<Self>) -> Input {
        let me = cx.entity().downgrade();
        tall(input)
            .disabled(self.busy)
            .when(wrong, |i| {
                i.border_color(theme::color(tk::ColorRole::Error))
            })
            .on_paste(move |item, window, cx| {
                me.update(cx, |this, cx| this.paste(item, window, cx))
                    .unwrap_or(false)
            })
    }

    fn type_field(&self, cx: &mut Context<Self>) -> Div {
        let now = self.draft.kind.unwrap_or(AssetKind::Character);
        let items = AssetKind::ALL
            .into_iter()
            .map(|k| pick_list::Item::new(words::kind(k)).on(k == now))
            .collect();
        let me = cx.entity().downgrade();
        let pick = move |ix: usize, _: &mut Window, cx: &mut App| {
            me.update(cx, |this, cx| {
                this.draft.kind = AssetKind::ALL.get(ix).copied();
                this.draft.typed = true;
                this.changed(cx);
            })
            .ok();
        };
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(caption("Type"))
            .child(pick_list::dropdown("asset-kind", "Type", items, pick).wide())
    }

    fn one_or_many(&self, cx: &mut Context<Self>) -> Option<Div> {
        if !self.draft.can_part() {
            return None;
        }
        let n = self.draft.rows.len();
        let choices = [
            (false, format!("One asset with {}", words::files(n))),
            (true, format!("{}, one of each file", words::assets(n))),
        ];
        let group = choices.into_iter().map(|(apart, label)| {
            let on = self.draft.apart == apart;
            let ring = match on {
                true => tk::ColorRole::Accent,
                false => tk::ColorRole::BorderActive,
            };
            div()
                .id(("asset-parts", usize::from(apart)))
                .debug_selector(move || format!("asset-parts-{apart}"))
                .role(Role::RadioButton)
                .aria_label(label.clone())
                .aria_toggled(if on { Toggled::True } else { Toggled::False })
                .tab_index(0)
                .h(theme::px_size(tk::Size::Control))
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .px(theme::px_space(tk::Space::Xs))
                .rounded(theme::px_radius(tk::Radius::Small))
                .border_1()
                .border_color(transparent_black())
                .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
                .cursor_pointer()
                .child(
                    div()
                        .flex_none()
                        .size(theme::scaled(tk::library::RADIO))
                        .rounded(theme::px_radius(tk::Radius::Full))
                        .border_color(theme::color(ring))
                        .map(|d| match on {
                            true => d
                                .border(theme::scaled(tk::library::RADIO_LINE))
                                .bg(theme::color(tk::ColorRole::OnAccent)),
                            false => d.border_1(),
                        }),
                )
                .child(label)
                .on_click(cx.listener(move |this, _, window, cx| this.set_apart(apart, window, cx)))
        });
        Some(
            div()
                .flex()
                .flex_wrap()
                .gap(theme::px_space(tk::Space::L))
                .children(group),
        )
    }

    fn row_menu(&self, key: u64, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let Some(ix) = self.draft.rows.iter().position(|r| r.key == key) else {
            return;
        };
        let row = &self.draft.rows[ix];
        let me = cx.entity().downgrade();
        let act = |label: &'static str,
                   run: fn(&mut Self, u64, &mut Window, &mut Context<Self>)| {
            let me = me.clone();
            popup::Item::new(label, move |window, cx| {
                me.update(cx, |this, cx| run(this, key, window, cx)).ok();
            })
        };
        let mut items = vec![
            act("Move Up", |this, key, window, cx| {
                this.shift(key, false, window, cx)
            })
            .icon(Icon::CaretUp)
            .enabled(ix > 0)
            .keys("Alt+Up"),
            act("Move Down", |this, key, window, cx| {
                this.shift(key, true, window, cx)
            })
            .icon(Icon::CaretDown)
            .enabled(ix + 1 < self.draft.rows.len())
            .keys("Alt+Down"),
            popup::Item::separator(),
        ];
        if row.file.kind == FileKind::Picture {
            items.push(
                act("Suggest a Description", |this, key, window, cx| {
                    this.suggest(About::Picture(key), window, cx)
                })
                .icon(Icon::Eye),
            );
        }
        items.push(act("Replace File…", Self::replace).icon(Icon::Swap));
        if row.path.is_some() {
            let stays = act("Keep Where It Is", |this, key, _, cx| {
                if let Some(row) = this.draft.row_mut(key) {
                    row.link = !row.link;
                }
                this.changed(cx);
            });
            items.push(stays.checked(row.link).enabled(!row.must_copy));
        }
        items.push(popup::Item::separator());
        items.push(act("Remove", Self::remove).icon(Icon::Trash).keys("Delete"));
        popup::open(items, at, window, cx);
    }

    fn row(
        &mut self,
        ix: usize,
        narrow: bool,
        problems: &BTreeMap<At, String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Option<Stateful<Div>> {
        let row = self.draft.rows.get(ix)?.clone();
        let key = row.key;
        let parts = self.draft.parts();
        let small_one = match self.pictures.get(&key) {
            Some(small) => Some(small.clone()),
            None => {
                let id = self.draft.was.as_ref().map(|a| a.id.clone())?;
                thumbs::seen(&id, &row.file, window, cx).map(|s| s.small.clone())
            }
        };
        let new = || cx.focus_handle();
        let handle = self.handles.entry(key).or_insert_with(new).clone();
        let file: SharedString = row.file.name.clone().into();
        let said = match parts {
            true => format!("{}, {file}", row.part),
            false => format!("{}, {file}", row.label),
        };
        let grip = div()
            .id(("asset-grip", key as usize))
            .debug_selector(move || format!("asset-grip-{ix}"))
            .role(Role::Button)
            .aria_label(format!(
                "File {} of {}: {said}. More",
                ix + 1,
                self.draft.rows.len()
            ))
            .aria_description("Alt+Up and Alt+Down move it, Delete removes it")
            .track_focus(&handle.tab_stop(true))
            .size(theme::px_size(tk::Size::Control))
            .flex_none()
            .flex()
            .items_center()
            .justify_center()
            .rounded(theme::px_radius(tk::Radius::Small))
            .border_1()
            .border_color(transparent_black())
            .hover(|s| s.bg(theme::color(tk::ColorRole::Field)))
            .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
            .cursor_grab()
            .tooltip(|window, cx| popup::tooltip("Drag to order, press for more", window, cx))
            .child(icon(Icon::List, tk::Size::IconSmall, tk::ColorRole::Muted))
            .on_drag(RowDrag(key), {
                let label = file.to_string();
                move |_, held, _, cx| {
                    cx.new(|_| DragGhost {
                        held,
                        label: label.clone(),
                    })
                }
            })
            .on_click(cx.listener(move |this, e: &ClickEvent, window, cx| {
                this.row_menu(key, e.position(), window, cx)
            }));
        let place = size(
            theme::scaled(tk::assets::ROW_PICTURE),
            theme::scaled(tk::assets::ROW_PICTURE_HIGH),
        );
        let corner = Corners::all(theme::px_radius(tk::Radius::Medium));
        let what = words::alt(&row.file, Some(&row.alt));
        let picture = thumbs::face(
            small_one.as_ref(),
            row.file.kind,
            place,
            corner,
            false,
            window,
            cx,
        )
        .id(("asset-row-picture", key as usize))
        .role(Role::Image)
        .aria_label(what);
        let wrong = problems.get(&At::Label(key)).cloned();
        let fields = self.fields.get(&key)?;
        let (label_field, words_field) = (fields.label.clone(), fields.words.clone());
        let title = if parts { "Name" } else { "Label" };
        let spoken = match &wrong {
            Some(wrong) => format!("{title} of {file}. {wrong}"),
            None => format!("{title} of {file}"),
        };
        let mut label = Input::new(&label_field).aria_label(spoken);
        if parts {
            label = label.prefix(at_sign());
        }
        let label = self.field(label, wrong.is_some(), cx);
        let looking = matches!(self.suggest, Suggest::Looking(About::Picture(k), _) if k == key);
        let is_picture = row.file.kind == FileKind::Picture;
        let words_input = words_field.map(|words| {
            let said = match is_picture {
                true => format!("What {file} shows"),
                false => format!("What is said in {file}"),
            };
            let eye = is_picture.then(|| {
                crate::chrome::icon_button(
                    ("asset-look", key as usize),
                    if looking { Icon::Busy } else { Icon::Eye },
                    false,
                    true,
                )
                .aria_label(format!("Suggest what {file} shows"))
                .tooltip(|window, cx| {
                    popup::tooltip("Suggest, with a model on this PC", window, cx)
                })
                .tab_index(0)
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.suggest(About::Picture(key), window, cx)
                }))
            });
            let input = Input::new(&words).aria_label(said);
            let input = match eye {
                Some(eye) => input.suffix(eye),
                None => input,
            };
            self.field(input, false, cx)
        });
        let facts = {
            let named = row.path.is_some();
            let mut facts = words::facts(&row.file, named);
            if row.link {
                facts.push_str(" · stays where it is");
            }
            facts
        };
        let large =
            row.path.is_some() && !row.must_copy && row.file.bytes >= graft_types::LINK_FROM_BYTES;
        let me = cx.entity().downgrade();
        let turn = large.then(|| {
            let label = if row.link {
                "Copy it instead"
            } else {
                "Keep where it is"
            };
            link(("asset-stay", key as usize), label, move |_, cx| {
                me.update(cx, |this, cx| {
                    if let Some(row) = this.draft.row_mut(key) {
                        row.link = !row.link;
                    }
                    this.changed(cx);
                })
                .ok();
            })
        });
        let below = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(hint(facts))
            .children(turn);
        let gone = tab_stop(crate::chrome::icon_button(
            ("asset-remove", key as usize),
            Icon::Trash,
            false,
            true,
        ))
        .debug_selector(move || format!("asset-remove-{ix}"))
        .bg(theme::color(tk::ColorRole::Field))
        .border_color(theme::color(tk::ColorRole::Divider))
        .aria_label(format!("Remove {file}"))
        .on_click(cx.listener(move |this, _, window, cx| this.remove(key, window, cx)));
        let inputs = div()
            .flex()
            .when(narrow, |d| d.flex_col())
            .gap(theme::px_space(if narrow {
                tk::Space::Xs
            } else {
                tk::Space::M
            }))
            .child(
                div()
                    .when(!narrow, |d| {
                        let wide = if parts {
                            tk::assets::ROW_NAME
                        } else {
                            tk::assets::ROW_LABEL
                        };
                        d.w(theme::scaled(wide)).flex_none()
                    })
                    .child(label),
            )
            .children(words_input.map(|w| div().flex_1().min_w_0().child(w)))
            .when(row.file.kind == FileKind::Text && !narrow, |d| {
                d.child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .items_center()
                        .child(hint("Its words are used as they are").truncate()),
                )
            });
        Some(
            div()
                .id(("asset-row", key as usize))
                .debug_selector(move || format!("asset-row-{ix}"))
                .w_full()
                .flex()
                .gap(theme::px_space(tk::Space::S))
                .py(theme::px_space(tk::Space::S))
                .border_t_1()
                .border_color(theme::color(tk::ColorRole::Border))
                .drag_over::<RowDrag>(|s, _, _, _| {
                    s.border_color(theme::color(tk::ColorRole::Accent))
                })
                .on_drop(cx.listener(move |this, drag: &RowDrag, _, cx| {
                    this.draft.place(drag.0, ix);
                    this.changed(cx);
                }))
                .on_key_down(cx.listener(move |this, e: &KeyDownEvent, window, cx| {
                    let k = &e.keystroke;
                    let on_grip = (this.handles.get(&key)).is_some_and(|h| h.is_focused(window));
                    match k.key.as_str() {
                        "up" if k.modifiers.alt => this.shift(key, false, window, cx),
                        "down" if k.modifiers.alt => this.shift(key, true, window, cx),
                        "delete" if on_grip => this.remove(key, window, cx),
                        _ => return,
                    }
                    cx.stop_propagation();
                }))
                .child(
                    div()
                        .h(place.height)
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::Xs))
                        .child(grip)
                        .child(picture),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap(theme::px_space(tk::Space::Xs))
                        .pt((place.height - theme::scaled(tk::assets::FIELD)) / 2.0)
                        .child(inputs)
                        .children(wrong.map(|w| problem(("asset-label-problem", key as usize), w)))
                        .child(below),
                )
                .child(div().h(place.height).flex().items_center().child(gone)),
        )
    }

    fn files_part(
        &mut self,
        narrow: bool,
        problems: &BTreeMap<At, String>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let add = with_icon(
            button(
                "asset-add-files",
                "Add files…",
                ButtonKind::Secondary,
                !self.busy,
            ),
            Icon::Plus,
            tk::ColorRole::Foreground,
        )
        .on_click(cx.listener(|this, _, window, cx| this.choose_files(window, cx)));
        let head = div()
            .flex()
            .items_center()
            .gap(theme::px_space(tk::Space::S))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .child(caption(match self.draft.parts() {
                        true => "Files",
                        false => "Files, the most important first",
                    })),
            )
            .child(add);
        let count = self.draft.rows.len();
        let rows: Vec<_> = (0..count)
            .filter_map(|ix| self.row(ix, narrow, problems, window, cx))
            .collect();
        let start = theme::px_size(tk::Size::Control)
            + theme::scaled(tk::assets::ROW_PICTURE)
            + theme::px_space(tk::Space::M);
        let label = if self.draft.parts() {
            (tk::assets::ROW_NAME, "Name")
        } else {
            (tk::assets::ROW_LABEL, "Label")
        };
        let titles = (count > 0 && !narrow).then(|| {
            div()
                .flex()
                .gap(theme::px_space(tk::Space::M))
                .pl(start)
                .pb(theme::px_space(tk::Space::Xs))
                .child(hint(label.1).w(theme::scaled(label.0)).flex_none())
                .child(hint("What it shows, or what is said"))
        });
        let empty = (count == 0).then(|| {
            let line = match problems.contains_key(&At::Files) {
                true => tk::ColorRole::Error,
                false => tk::ColorRole::BorderActive,
            };
            div()
                .id("asset-drop")
                .debug_selector(|| "asset-drop".into())
                .role(Role::Button)
                .aria_label("Choose files")
                .tab_index(0)
                .w_full()
                .h(theme::scaled(tk::assets::DROP))
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(theme::px_space(tk::Space::Xs))
                .rounded(theme::px_radius(tk::Radius::Large))
                .border_1()
                .border_dashed()
                .border_color(theme::color(line))
                .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
                .hover(|s| s.bg(theme::hsla(tk::surface(1, tk::State::Normal))))
                .cursor_pointer()
                .child(match self.looking {
                    0 => "Drop files here, or press to choose them",
                    _ => "Looking at the files…",
                })
                .child(hint(
                    "Pictures, sounds, videos, texts. All files of a character together.",
                ))
                .on_click(cx.listener(|this, _, window, cx| this.choose_files(window, cx)))
        });
        let waits = (count > 0 && self.looking > 0).then(|| hint("Looking at the files…"));
        let refused = self.refused.iter().enumerate();
        let refused: Vec<_> = refused
            .map(|(ix, text)| problem(("asset-refused", ix), text.clone()))
            .collect();
        div()
            .flex()
            .flex_col()
            .child(head.pb(theme::px_space(tk::Space::Xs)))
            .children(titles)
            .children(rows)
            .children(empty)
            .children(waits)
            .children(refused)
            .children(
                problems
                    .get(&At::Files)
                    .map(|text| problem("asset-files-problem", text.clone())),
            )
    }

    fn called_field(&self, cx: &mut Context<Self>) -> Div {
        let called = self.draft.called.trim();
        let called = match called.is_empty() {
            true => called_by_default(self.draft.kind),
            false => called,
        };
        let has = |kind| self.draft.rows.iter().any(|r| r.file.kind == kind);
        let reads = match (has(FileKind::Picture), has(FileKind::Video)) {
            (true, _) => format!("The model reads “{called} from Picture 1”."),
            (_, true) => format!("The model reads “{called} from Video 1”."),
            _ => format!("The model reads “{called}”."),
        };
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(caption("Call it in a prompt"))
            .child(self.field(
                Input::new(&self.called).aria_label("Call it in a prompt"),
                false,
                cx,
            ))
            .child(hint(reads))
    }

    fn tags_field(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let chips = self.draft.tags.iter().enumerate().map(|(ix, tag)| {
            super::tag_chip(("asset-tag", ix), tag.clone(), {
                let me = cx.entity().downgrade();
                let tag = tag.clone();
                move |_, cx| {
                    me.update(cx, |this, cx| {
                        this.draft.tags.retain(|t| *t != tag);
                        this.changed(cx);
                    })
                    .ok();
                }
            })
        });
        let typed = self.tag.read(cx).value().trim().to_lowercase();
        let on = |t: &&String| {
            !self.draft.tags.contains(t) && (typed.is_empty() || t.to_lowercase().contains(&typed))
        };
        let known = self
            .known_tags
            .iter()
            .filter(on)
            .take(tk::assets::TAGS_OFFERED);
        let known: Vec<_> = known
            .enumerate()
            .map(|(ix, tag)| {
                let (me, new) = (cx.entity().downgrade(), tag.clone());
                link(("asset-known-tag", ix), tag.clone(), move |window, cx| {
                    me.update(cx, |this, cx| {
                        this.tag.update(cx, |t, cx| t.set_value("", window, cx));
                        this.add_tag(new.clone(), cx);
                    })
                    .ok();
                })
                .aria_label(format!("Add the tag {tag}"))
            })
            .collect();
        let focused = self.tag.focus_handle(cx).is_focused(window);
        let edge = if focused {
            tk::ColorRole::Accent
        } else {
            tk::ColorRole::Divider
        };
        let below = match known.is_empty() {
            true => hint("Enter or a comma ends a tag."),
            false => div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(hint("Tags you have:"))
                .children(known),
        };
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(caption("Tags"))
            .child(
                div()
                    .id("asset-tags")
                    .min_h(theme::scaled(tk::assets::FIELD))
                    .w_full()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(theme::px_space(tk::Space::Xs))
                    .px(theme::px_space(tk::Space::S))
                    .py(theme::px_space(tk::Space::Xxs))
                    .rounded(theme::px_radius(tk::Radius::Medium))
                    .border_1()
                    .border_color(theme::color(edge))
                    .bg(theme::color(tk::ColorRole::Field))
                    // Enter ends a tag; in an empty field it saves, as in every other.
                    .capture_action(cx.listener(|this, _: &Enter, window, cx| {
                        if !this.tag.read(cx).value().trim().is_empty() {
                            this.take_tag(window, cx);
                            cx.stop_propagation();
                        }
                    }))
                    .capture_key_down(cx.listener(|this, e: &KeyDownEvent, _, cx| {
                        if e.keystroke.key == "backspace"
                            && this.tag.read(cx).value().is_empty()
                            && this.draft.tags.pop().is_some()
                        {
                            this.changed(cx);
                            cx.stop_propagation();
                        }
                    }))
                    .children(chips)
                    .child(
                        div()
                            .flex_1()
                            .min_w(theme::scaled(tk::assets::TAG_FIELD))
                            .child(
                                Input::new(&self.tag)
                                    .appearance(false)
                                    .h(theme::px_size(tk::Size::Control))
                                    .disabled(self.busy)
                                    .aria_label("Add a tag"),
                            ),
                    ),
            )
            .child(below)
    }

    fn description_part(&self, cx: &mut Context<Self>) -> Div {
        let pictures = (self.draft.rows.iter()).any(|r| r.file.kind == FileKind::Picture);
        let looking = matches!(self.suggest, Suggest::Looking(..));
        let press = match looking {
            true => button("asset-stop", "Stop", ButtonKind::Secondary, true).on_click(
                cx.listener(|this, _, _, cx| {
                    this.suggest = Suggest::Off;
                    cx.notify();
                }),
            ),
            false => with_icon(
                button(
                    "asset-suggest",
                    "Suggest",
                    ButtonKind::Secondary,
                    pictures && !self.busy,
                ),
                Icon::Eye,
                tk::ColorRole::Foreground,
            )
            .when(pictures && !self.busy, |b| {
                b.on_click(
                    cx.listener(|this, _, window, cx| this.suggest(About::Asset, window, cx)),
                )
            }),
        };
        let line = |text: String| {
            div()
                .id("asset-suggest-says")
                .role(Role::Status)
                .aria_label(text.clone())
                .child(hint(text))
        };
        let below = match &self.suggest {
            Suggest::Looking(..) => {
                line("A model on this PC looks at the pictures. The first time it is loaded, which takes a while.".into())
                    .into_any_element()
            }
            Suggest::NoModel => div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(line("Suggest needs a language model that sees pictures. There is none on this PC.".into()))
                .child(link("asset-get-model", "Get one in the Model library", |window, cx| {
                    let place = crate::models::library::Place::Section("language");
                    dialog::close(window, cx);
                    window.dispatch_action(
                        Box::new(crate::actions::OpenModelLibrary { place }),
                        cx,
                    );
                }))
                .into_any_element(),
            Suggest::Failed(why) => {
                problem("asset-suggest-problem", why.clone()).into_any_element()
            }
            Suggest::Off if !pictures => {
                hint("Suggest needs a picture. It works on this PC, nothing is sent.").into_any_element()
            }
            Suggest::Off => {
                hint("Suggest looks at the pictures with a model on this PC. Nothing is sent.")
                    .into_any_element()
            }
        };
        let offer = self
            .offer
            .clone()
            .filter(|_| self.draft.description.trim().is_empty());
        let offer = offer.map(|prompt| {
            let me = cx.entity().downgrade();
            div()
                .flex()
                .items_center()
                .gap(theme::px_space(tk::Space::S))
                .child(hint(format!("Its prompt: “{prompt}”")).flex_1().truncate())
                .child(link("asset-offer", "Use the prompt", move |window, cx| {
                    me.update(cx, |this, cx| {
                        this.draft.description = prompt.clone();
                        this.sync(window, cx);
                        this.changed(cx);
                    })
                    .ok();
                }))
        });
        let me = cx.entity().downgrade();
        div()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::Xs))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(caption("Description, for models that read words only")),
                    )
                    .child(press),
            )
            .child(
                Textarea::new(&self.description)
                    .aria_label("Description, for models that read words only")
                    .type_role(tk::TypeRole::Read)
                    .rounded(theme::px_radius(tk::Radius::Medium))
                    .disabled(self.busy)
                    .on_paste(move |item, window, cx| {
                        me.update(cx, |this, cx| this.paste(item, window, cx))
                            .unwrap_or(false)
                    }),
            )
            .children(offer)
            .child(below)
    }

    fn loras_part(&self, narrow: bool, cx: &mut Context<Self>) -> Option<Div> {
        let kind = self.draft.kind.unwrap_or(AssetKind::Character);
        let looks = matches!(
            kind,
            AssetKind::Character | AssetKind::Place | AssetKind::Object | AssetKind::Style
        );
        if self.draft.parts() || (!looks && self.draft.loras.is_empty()) {
            return None;
        }
        let bounds = Rc::new(std::cell::Cell::new(Bounds::default()));
        let measured = bounds.clone();
        let add = with_icon(
            button(
                "asset-add-lora",
                "Add LoRA…",
                ButtonKind::Secondary,
                !self.busy,
            ),
            Icon::Plus,
            tk::ColorRole::Foreground,
        )
        .on_click(
            cx.listener(move |this, _, window, cx| this.list_loras(bounds.get(), window, cx)),
        );
        let rows = self.draft.loras.iter().zip(&self.loras).enumerate();
        let rows: Vec<_> = rows
            .map(|(ix, (lora, fields))| {
                let name = lora
                    .name
                    .rsplit('/')
                    .next()
                    .unwrap_or(&lora.name)
                    .to_owned();
                let gone = tab_stop(crate::chrome::icon_button(
                    ("asset-lora-gone", ix),
                    Icon::Trash,
                    false,
                    true,
                ))
                .aria_label(format!("Remove {name}"))
                .on_click(cx.listener(move |this, _, window, cx| {
                    this.draft.loras.remove(ix);
                    this.make_loras(window, cx);
                    this.changed(cx);
                }));
                let strength =
                    Input::new(&fields.strength).aria_label(format!("Strength of {name}"));
                let words =
                    Input::new(&fields.words).aria_label(format!("Trigger words of {name}"));
                div()
                    .flex()
                    .when(narrow, |d| d.flex_wrap())
                    .items_center()
                    .gap(theme::px_space(tk::Space::M))
                    .py(theme::px_space(tk::Space::S))
                    .border_t_1()
                    .border_color(theme::color(tk::ColorRole::Border))
                    .child(
                        div()
                            .flex_1()
                            .min_w(theme::scaled(tk::assets::LORA_NAME))
                            .child(div().truncate().child(name))
                            .child(hint(format!(
                                "For {}",
                                crate::models::arch_label(&lora.family)
                            ))),
                    )
                    .child(
                        div()
                            .w(theme::scaled(tk::assets::LORA_STRENGTH))
                            .flex_none()
                            .child(self.field(strength, false, cx)),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w(theme::scaled(tk::assets::LORA_NAME))
                            .child(self.field(words, false, cx)),
                    )
                    .child(gone)
            })
            .collect();
        Some(
            div()
                .flex()
                .flex_col()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(theme::px_space(tk::Space::S))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .child(caption("LoRAs of it"))
                                .child(hint("Used by models they were trained for. The files stay in the Model library.")),
                        )
                        .child(
                            div()
                                .relative()
                                .child(add)
                                .child(
                                    canvas(move |b, _, _| measured.set(b), |_, _, _, _| ())
                                        .absolute()
                                        .inset_0(),
                                )
                                .children(self.choose_lora.clone()),
                        ),
                )
                .children(rows),
        )
    }

    /// What Save does, beside the buttons.
    fn foot(&self) -> String {
        let d = &self.draft;
        let new = d.rows.iter().filter(|r| r.path.is_some());
        let (stay, copy): (Vec<_>, Vec<_>) = new.partition(|r| r.link);
        let size = size_label(d.copies());
        let keeps = match (copy.len(), stay.len()) {
            (0, 0) => String::new(),
            (0, _) => "Graft points to the files and copies nothing. They stay on this PC.".into(),
            (1, 0) => format!("Graft keeps a copy of 1 file, {size}. It stays on this PC."),
            (n, 0) => format!("Graft keeps a copy of {n} files, {size}. They stay on this PC."),
            (n, _) => format!(
                "Graft keeps a copy of {}, {size}, and points to the rest. All stay on this PC.",
                words::files(n)
            ),
        };
        let Some(was) = &d.was else {
            return keeps;
        };
        if d.makes_version() {
            return format!(
                "Save makes version {}. Workflows made with version {} stay as they are.",
                was.last.max(was.current) + 1,
                was.current
            );
        }
        match d.edit() {
            Some(_) => "Workflows that use it stay as they are.".into(),
            None => format!("This is version {}.", was.current),
        }
    }
}

impl Render for AssetDialog {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // The name was guessed, or the parts were named, since the last draw.
        self.sync(window, cx);
        let narrow = window.viewport_size().width < theme::scaled(tk::assets::DIALOG_NARROW);
        let problems = self.problems();
        let parts = self.draft.parts();
        let two = |a: Div, b: Div| {
            div()
                .flex()
                .when(narrow, |d| d.flex_col())
                .gap_x(theme::px_space(tk::Space::L))
                .gap_y(theme::px_space(tk::Space::M))
                .child(a.flex_1().min_w_0())
                .child(b.flex_1().min_w_0())
        };
        let title: SharedString = match (&self.draft.was, self.results) {
            (Some(a), true) => format!("Add to Asset: @{}", a.name).into(),
            (Some(a), false) => format!("Edit @{}", a.name).into(),
            (None, true) if parts => "Save as Assets".into(),
            (None, true) => "Save as Asset".into(),
            (None, false) => "Add asset".into(),
        };
        let error = self.error.clone().map(|e| {
            let me = cx.entity().downgrade();
            let row = div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(theme::px_space(tk::Space::S));
            match e {
                Refusal::NoRoom(text) => row
                    .child(problem("asset-problem", format!("{text}. Nothing was saved, and what you typed is still here.")))
                    .when(self.draft.can_stay() > 0, |d| {
                        d.child(link("asset-stay-all", "Keep the files where they are", move |_, cx| {
                            me.update(cx, |this, cx| {
                                this.draft.keep_where_they_are();
                                this.changed(cx);
                            })
                            .ok();
                        }))
                    }),
                Refusal::Outdated => row.child(problem(
                    "asset-problem",
                    "It was changed somewhere else meanwhile. What you changed is kept, the rest is as it is now. Look again and save.",
                )),
                Refusal::Other(text) => row.child(problem("asset-problem", text)),
            }
        });
        let one_or_many = self.one_or_many(cx);
        let name = (!parts).then(|| two(self.name_field(&problems, cx), self.type_field(cx)));
        let files = self.files_part(narrow, &problems, window, cx);
        let tags = self.tags_field(window, cx);
        let words = match parts {
            true => tags,
            false => two(self.called_field(cx), tags),
        };
        let description = (!parts).then(|| self.description_part(cx));
        let loras = self.loras_part(narrow, cx);
        let first = match parts {
            true => self.held.frame(),
            false => self.name.focus_handle(cx),
        };
        let save = match (self.busy, parts) {
            (true, _) => "Saving…".to_owned(),
            (_, true) => format!("Save {}", words::assets(self.draft.rows.len())),
            _ => "Save".to_owned(),
        };
        let dialog = Dialog::new("asset", title, &self.held)
            .width(Width::Large)
            .dirty(self.draft.dirty())
            .busy(self.busy)
            .first(first)
            .children(one_or_many)
            .children(name)
            .child(files)
            .child(words)
            .children(description)
            .children(loras)
            .children(error)
            .aside(explains("asset-foot", self.foot()))
            .cancel("Cancel", |_, window, cx| dialog::close(window, cx))
            .main(
                save,
                self.looking == 0,
                cx.listener(|this, _: &(), window, cx| this.save(window, cx)),
            );
        div()
            .id("asset-dialog")
            .size_full()
            // Files dropped anywhere while it is open are for it.
            .on_drop(cx.listener(|this, paths: &ExternalPaths, window, cx| {
                cx.stop_propagation();
                this.take(paths.paths().to_vec(), false, window, cx);
            }))
            .child(dialog)
    }
}
