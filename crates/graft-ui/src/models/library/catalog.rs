//! What the library shows: the engine's cards with their artwork, by what one wants to make, and the search over them.
//! Pure but for [`read`].

use gpui_kit::SharedString;
use graft_core::library_art::{ArtKind, CardArt};
use graft_core::{
    CardModel, CardVersionInfo, DeclaredModelInfo, EngineApi as _, Fit, InstalledModels,
    LocalEngine, ModelCardInfo, Preparation,
};
use graft_types::{LicenseTerms, PluginName};
use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
    sync::{Arc, OnceLock},
};

use crate::gallery::grid::{Row, rows};
use crate::icons::Icon;
use crate::models::LoaderRequest;

/// A section: its id in the packs, its name in the list, its heading on Discover, and other words people look for.
pub struct Section {
    pub id: &'static str,
    pub name: &'static str,
    pub heading: &'static str,
    pub icon: Icon,
    words: &'static str,
}

/// In the order of the list. 3D stands last and is never suggested.
pub const SECTIONS: [Section; 9] = [
    Section {
        id: "pictures",
        name: "Pictures",
        heading: "Make pictures",
        icon: Icon::Image,
        words: "image images photo picture edit generate text to image",
    },
    Section {
        id: "video",
        name: "Video",
        heading: "Make video",
        icon: Icon::Play,
        words: "clip clips movie film animate motion text to video",
    },
    Section {
        id: "music",
        name: "Music and sound",
        heading: "Make music and sound",
        icon: Icon::Waveform,
        words: "audio song songs sounds effects",
    },
    Section {
        id: "speech",
        name: "Speech",
        heading: "Speak and listen",
        icon: Icon::Chat,
        words: "voice voices tts talk transcribe subtitles audio",
    },
    Section {
        id: "language",
        name: "Language",
        heading: "Describe and write",
        icon: Icon::TextAa,
        words: "text caption captions describe llm",
    },
    Section {
        id: "upscale",
        name: "Upscale and repair",
        heading: "Repair and enlarge",
        icon: Icon::Fit,
        words: "upscaler enlarge restore sharpen super resolution",
    },
    Section {
        id: "control",
        name: "Control and masks",
        heading: "Control and masks",
        icon: Icon::Sliders,
        words: "controlnet mask cut out background depth pose segment",
    },
    Section {
        id: "3d",
        name: "3D",
        heading: "3D",
        icon: Icon::Cube,
        words: "mesh model scene",
    },
    Section {
        id: "other",
        name: "Other models",
        heading: "Other models",
        icon: Icon::Plug,
        words: "",
    },
];

/// The shelves of Discover, below the first choices.
const SHELVES: [&str; 7] = [
    "video", "upscale", "pictures", "music", "speech", "control", "language",
];

pub fn section(id: &str) -> &'static Section {
    let found = SECTIONS.iter().find(|s| s.id == id);
    found.unwrap_or(&SECTIONS[SECTIONS.len() - 1])
}

/// The artwork by card id, read once.
pub fn art(card: &str) -> Option<&'static CardArt> {
    static ART: OnceLock<BTreeMap<String, CardArt>> = OnceLock::new();
    let id = card.rsplit('/').next().unwrap_or(card);
    ART.get_or_init(graft_core::library_art::library_art)
        .get(id)
}

/// One model of the library.
pub struct Entry {
    /// `plugin/id`, as downloads name it.
    pub key: SharedString,
    pub info: ModelCardInfo,
    pub art: Option<&'static CardArt>,
    title: String,
    words: String,
}

impl Entry {
    pub fn new(info: ModelCardInfo) -> Self {
        let place = section(&info.section);
        let licence = info.license.iter().flat_map(|l| {
            let limits = match l.terms {
                Some(LicenseTerms::NonCommercial) => "non-commercial noncommercial",
                Some(LicenseTerms::Free) => "free commercial open",
                _ => "",
            };
            let short = super::super::words::licence_short(l);
            [&*l.name, l.sentence(), short, limits]
        });
        let versions = info.versions.iter().flat_map(|v| {
            let models = v.models.iter().flat_map(|m| [&*m.title, &*m.model]);
            models.chain([&*v.label])
        });
        let extras = info.extras.iter().map(|m| &*m.title);
        let words: Vec<&str> = [
            &*info.id,
            &info.maker,
            &info.summary,
            place.name,
            place.words,
        ]
        .into_iter()
        .chain(info.tags.iter().map(String::as_str))
        .chain(licence)
        .chain(versions)
        .chain(extras)
        .collect();
        Self {
            key: format!("{}/{}", info.plugin, info.id).into(),
            art: art(&info.id),
            title: info.title.to_lowercase(),
            words: words.join(" ").to_lowercase(),
            info,
        }
    }

    /// The version for this machine.
    pub fn best(&self) -> &CardVersionInfo {
        &self.info.versions[self.info.recommended]
    }

    pub fn is_drawn(&self) -> bool {
        self.art.is_some_and(|a| a.kind == ArtKind::Drawn)
    }

    /// The name of what Try it opens with this version: the shot itself, else the template; none when no workflow
    /// takes it.
    pub fn opens(&self, version: &CardVersionInfo) -> Option<Opens> {
        let template = version.template.clone()?;
        let shot = self
            .art
            .filter(|a| a.workflow.is_some() && !version.by_hand);
        Some(match shot {
            Some(art) => Opens::Shot(art),
            None => Opens::Template(template),
        })
    }

    /// Everything the recommended version needs is here.
    pub fn is_ready(&self) -> bool {
        self.info.ready || self.best().download_bytes == 0
    }

    fn found(&self, words: &[String]) -> Option<usize> {
        let hit = |w: &String| self.title.contains(w.as_str()) || self.words.contains(w.as_str());
        if !words.iter().all(hit) {
            return None;
        }
        // The name first, then what it is good for.
        let named = words.iter().filter(|w| self.title.contains(w.as_str()));
        Some(words.len() - named.count())
    }
}

#[derive(Clone)]
pub enum Opens {
    Shot(&'static CardArt),
    Template(String),
}

/// What the two lists beside the search leave out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Filter {
    pub fits: bool,
    pub free: bool,
}

impl Filter {
    pub fn takes(self, e: &Entry) -> bool {
        (!self.fits || e.best().fit != Fit::Slower)
            && (!self.free || e.info.terms == Some(LicenseTerms::Free))
    }
}

#[derive(Default)]
pub struct Catalog {
    pub cards: Vec<Arc<Entry>>,
    by_key: HashMap<SharedString, usize>,
    /// The graphics card and its bytes.
    pub device: Option<(String, u64)>,
    /// Every declared model, for its kind and for the search over parts.
    pub models: Vec<DeclaredModelInfo>,
    /// The workflows of each card, name and title, its own first.
    pub workflows: HashMap<SharedString, Vec<(String, String)>>,
    /// The node that takes a file, with the file in it, for each file that some node loads.
    pub loads: HashMap<PathBuf, Arc<LoaderRequest>>,
    /// The samplers and the schedulers of the Sampler node.
    pub samplers: [Vec<String>; 2],
}

#[cfg(feature = "dev")]
static CARD: OnceLock<(String, u64)> = OnceLock::new();

/// The library as on another machine, for pictures.
#[cfg(feature = "dev")]
pub(crate) fn pretend_card(name: String, bytes: u64) {
    CARD.set((name, bytes)).ok();
}

/// The library, and what is on this PC. Off the window's thread: it reads every template and the workflows that changed.
pub async fn read(engine: Arc<LocalEngine>) -> Result<(Catalog, InstalledModels), String> {
    #[cfg(feature = "dev")]
    if let Some(card) = CARD.get() {
        // The driver is asked once, before the first list.
        engine.list_model_cards().await.map_err(|e| e.to_string())?;
        let room = engine.models().room();
        engine.models().set_room(graft_registry::Room {
            card: Some(card.clone()),
            ..room
        });
    }
    let cards = engine.list_model_cards().await.map_err(|e| e.to_string())?;
    let rest = tokio::task::spawn_blocking(move || {
        let workflows = engine.card_workflows().into_iter();
        let workflows = workflows.map(|((plugin, id), list)| (format!("{plugin}/{id}"), list));
        let device = engine.models().room().card;
        let workflows = workflows.map(|(key, list)| (key.into(), list)).collect();
        let installed = engine.installed_of(&cards);
        let mut catalog = Catalog::new(cards, engine.declared_models(), device, workflows);
        let specs = engine.registry();
        let files = engine.models().list(&Default::default()).into_iter();
        let loads = files.filter_map(|e| {
            let request = LoaderRequest::for_entry(&e, &*specs)?;
            Some((e.path, Arc::new(request)))
        });
        catalog.loads = loads.collect();
        let sampler = specs
            .versions(&PluginName::new("graft.core"), "Sampler")
            .pop();
        let of = |name: &str| {
            let port = sampler
                .as_ref()?
                .inputs
                .iter()
                .find(|p| p.name.as_str() == name)?;
            Some(port.constraints.choices.clone())
        };
        catalog.samplers = ["sampler", "scheduler"].map(|n| of(n).unwrap_or_default());
        (catalog, installed)
    });
    rest.await.map_err(|e| e.to_string())
}

impl Catalog {
    pub fn new(
        cards: Vec<ModelCardInfo>,
        models: Vec<DeclaredModelInfo>,
        device: Option<(String, u64)>,
        workflows: HashMap<SharedString, Vec<(String, String)>>,
    ) -> Self {
        let whole = cards.into_iter().filter(|c| !c.versions.is_empty());
        let cards: Vec<Arc<Entry>> = whole.map(|c| Arc::new(Entry::new(c))).collect();
        let by_key = (cards.iter().enumerate())
            .map(|(ix, e)| (e.key.clone(), ix))
            .collect();
        Self {
            cards,
            by_key,
            device,
            models,
            workflows,
            loads: HashMap::new(),
            samplers: Default::default(),
        }
    }

    /// A download under the name of its model, who made it, and what opens after it.
    pub fn known(&self, p: &Preparation) -> (Preparation, Option<String>, Option<SharedString>) {
        let entry = p.card.as_deref().and_then(|key| self.get(key));
        let mut shown = p.clone();
        let mut then = None;
        if let Some(e) = entry
            && !p.is_download()
        {
            shown.title = e.info.title.clone();
            then = Some(format!("Then opens “{}”", p.title).into());
        }
        (shown, entry.map(|e| e.info.maker.clone()), then)
    }

    pub fn get(&self, key: &str) -> Option<&Arc<Entry>> {
        self.by_key.get(key).map(|ix| &self.cards[*ix])
    }

    pub fn of(&self, section: &str) -> impl Iterator<Item = &Arc<Entry>> {
        let of = move |e: &&Arc<Entry>| self::section(&e.info.section).id == section;
        self.cards.iter().filter(of)
    }

    /// "16 GB".
    pub fn device_size(&self) -> Option<String> {
        let (_, bytes) = self.device.as_ref()?;
        Some(format!(
            "{} GB",
            (*bytes as f64 / (1u64 << 30) as f64).round()
        ))
    }

    /// The first choices, one of each section after the other, so that the first row shows what all is possible.
    pub fn picks(&self) -> Vec<&Arc<Entry>> {
        let of = |s: &Section| -> Vec<&Arc<Entry>> {
            let shelf = self.shelf(s.id).into_iter();
            shelf.filter(|e| e.info.pick && s.id != "3d").collect()
        };
        let all: Vec<Vec<&Arc<Entry>>> = SECTIONS.iter().map(of).collect();
        let longest = all.iter().map(Vec::len).max().unwrap_or(0);
        (0..longest)
            .flat_map(|at| all.iter().filter_map(move |s| s.get(at).copied()))
            .collect()
    }

    /// The cards of a section, those with a shot of their own first.
    pub fn shelf(&self, section: &str) -> Vec<&Arc<Entry>> {
        let mut all: Vec<&Arc<Entry>> = self.of(section).collect();
        all.sort_by_key(|e| (e.art.is_none_or(|a| a.kind == ArtKind::Drawn), !e.info.pick));
        all
    }

    /// The cards all words are found on, by name first. A word is found inside another ("scale" in "upscale").
    pub fn search(&self, query: &str) -> Vec<&Arc<Entry>> {
        let words: Vec<String> = (query.to_lowercase().split_whitespace())
            .map(str::to_owned)
            .collect();
        let hits = self
            .cards
            .iter()
            .filter_map(|e| Some((e.found(&words)?, e)));
        let mut hits: Vec<(usize, &Arc<Entry>)> = hits.collect();
        // 3D comes after everything else that fits as well.
        hits.sort_by_key(|(rank, e)| (*rank, e.info.section == "3d", !e.info.pick));
        hits.into_iter().map(|(_, e)| e).collect()
    }

    /// Files that are no model to try but a part of one, for people who know the file they want.
    pub fn parts(&self, query: &str) -> Vec<&DeclaredModelInfo> {
        let query = query.to_lowercase();
        let words: Vec<&str> = query.split_whitespace().collect();
        let versions: Vec<&CardModel> = (self.cards.iter())
            .flat_map(|e| e.info.versions.iter().flat_map(|v| &v.models))
            .collect();
        let of_a_card = |d: &DeclaredModelInfo| {
            let mut all = versions.iter();
            all.any(|m| m.plugin == d.plugin && m.model == d.model.id)
        };
        let named = |d: &&DeclaredModelInfo| {
            let text = format!("{} {} {}", d.model.title, d.name, d.model.kind).to_lowercase();
            words.iter().all(|w| text.contains(w))
        };
        let found = self.models.iter().filter(named);
        found.filter(|d| !of_a_card(d)).collect()
    }

    /// "LoRA", "Text encoder": what a model is.
    pub fn kind_of(&self, m: &CardModel) -> Option<String> {
        let mut all = self.models.iter();
        let d = all.find(|d| d.plugin == m.plugin && d.model.id == m.model)?;
        Some(crate::display::words(d.model.kind.as_str()))
    }

    /// The models that have a file for an input of this kind; no architectures: any.
    pub fn fitting(&self, kind: &str, archs: &[String]) -> Vec<&Arc<Entry>> {
        let of = |d: &&DeclaredModelInfo| {
            let arch = d.model.arch.as_ref().map(|a| a.to_string());
            d.model.kind.as_str() == kind
                && (archs.is_empty() || arch.is_some_and(|a| archs.contains(&a)))
        };
        let fits: Vec<&DeclaredModelInfo> = self.models.iter().filter(of).collect();
        let is = |m: &CardModel| {
            let mut all = fits.iter();
            all.any(|d| d.plugin == m.plugin && d.model.id == m.model)
        };
        let has = |e: &&Arc<Entry>| {
            let own = e.info.versions.iter().flat_map(|v| &v.models);
            own.chain(&e.info.extras).any(is)
        };
        self.cards.iter().filter(has).collect()
    }

    /// What a file of a download is for, in a few words.
    pub fn role(&self, m: &CardModel, of: &Entry, own: bool) -> String {
        let kind = self.models.iter();
        let mut kind = kind.filter(|d| d.plugin == m.plugin && d.model.id == m.model);
        let kind = kind.next().map(|d| d.model.kind.to_string());
        let makes = match of.info.section.as_str() {
            "video" => "makes the clip",
            "music" | "speech" => "makes the sound",
            "3d" => "makes the shape",
            _ => "makes the picture",
        };
        let does = match (own, kind.as_deref()) {
            (true, _) => "the model".to_owned(),
            (_, Some("text_encoder" | "llm")) => "reads your prompt".to_owned(),
            (_, Some("clip_vision" | "image_encoder")) => "looks at your picture".to_owned(),
            (_, Some("audio_encoder")) => "listens to your sound".to_owned(),
            (_, Some("g2p_model")) => "finds how words are spoken".to_owned(),
            (_, Some("latent_upscaler" | "upscale")) => "makes it larger".to_owned(),
            (_, Some("lora")) => "a LoRA, a small addition to the model".to_owned(),
            (_, Some("vae")) => makes.to_owned(),
            (_, Some(kind)) => crate::display::words(kind).to_lowercase(),
            (_, None) => String::new(),
        };
        let same = |o: &CardModel| (&o.plugin, &o.model) == (&m.plugin, &m.model);
        let uses = |e: &&Arc<Entry>| e.key != of.key && e.best().parts.iter().any(same);
        let others: Vec<&Arc<Entry>> = self.cards.iter().filter(uses).collect();
        match &others[..] {
            _ if own => does,
            [] => does,
            [one] => format!("{does}; {} uses it too", one.info.title),
            [one, two] => format!(
                "{does}; {} and {} use it too",
                one.info.title, two.info.title
            ),
            more => format!("{does}; {} other models use it too", more.len()),
        }
    }
}

/// A line between the cards.
#[derive(Clone, Debug, PartialEq)]
pub enum Line {
    /// A heading, and the link to all of it: its words and the section (`picks` for the first choices).
    Heading(&'static str, Option<(String, &'static str)>),
    /// Cards the filter leaves out: how many, and what the button turns off.
    Hidden(usize),
    /// Nothing was found.
    Nothing,
    /// Models by link.
    Link,
    /// Parts that fit the search.
    Parts,
    /// What stands between the lines of Installed.
    Shelf(super::installed::Between),
}

/// Discover: the first choices, then a row of each section.
pub fn discover(all: &Catalog, filter: Filter, columns: usize) -> Vec<Row<Line>> {
    let keys = |cards: &[&Arc<Entry>]| cards.iter().map(|e| e.key.clone()).collect::<Vec<_>>();
    let mut out = Vec::new();
    let picks = all.picks();
    let shown: Vec<&Arc<Entry>> = (picks.iter().copied())
        .filter(|e| filter.takes(e))
        .take(columns)
        .collect();
    if !shown.is_empty() {
        let more = (format!("All {} picks", picks.len()), "picks");
        out.push(Row::Other(Line::Heading("Good first choices", Some(more))));
        out.push(Row::Cards(keys(&shown)));
    }
    for id in SHELVES {
        let shelf = all.shelf(id);
        let row = shelf.iter().copied();
        let row = row.filter(|e| filter.takes(e) && !shown.iter().any(|s| s.key == e.key));
        let row: Vec<&Arc<Entry>> = row.take(columns).collect();
        if row.is_empty() {
            continue;
        }
        let more =
            (shelf.len() > row.len()).then(|| (format!("All {}", shelf.len()), section(id).id));
        out.push(Row::Other(Line::Heading(section(id).heading, more)));
        out.push(Row::Cards(keys(&row)));
    }
    if out.is_empty() {
        out.push(Row::Other(Line::Hidden(all.cards.len())));
    }
    out
}

/// A page of cards: those the filter takes, and how many it does not.
pub fn page(cards: &[&Arc<Entry>], filter: Filter, columns: usize) -> Vec<Row<Line>> {
    let shown = cards.iter().filter(|e| filter.takes(e));
    let mut out = rows(shown.map(|e| e.key.clone()), columns);
    let left = cards.iter().filter(|e| !filter.takes(e)).count();
    if left > 0 {
        out.push(Row::Other(Line::Hidden(left)));
    }
    out
}

/// What a search shows: the link when it is one, the cards, the parts.
pub fn found(all: &Catalog, query: &str, filter: Filter, columns: usize) -> Vec<Row<Line>> {
    if is_link(query) {
        return vec![Row::Other(Line::Link)];
    }
    let mut out = page(&all.search(query), filter, columns);
    if !all.parts(query).is_empty() {
        out.push(Row::Other(Line::Heading("Parts", None)));
        out.push(Row::Other(Line::Parts));
    }
    if out.is_empty() {
        out.push(Row::Other(Line::Nothing));
    }
    out
}

/// An address, or a repository as Hugging Face writes it (`owner/name`).
pub fn is_link(text: &str) -> bool {
    let text = text.trim();
    let address = ["://", "huggingface.co/", "hf.co/", "civitai.com/"];
    if text.contains(char::is_whitespace) {
        return false;
    }
    let mut parts = text.split('/');
    let repo = |part: Option<&str>| {
        part.is_some_and(|p| {
            !p.is_empty()
                && p.chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
        })
    };
    address.iter().any(|a| text.contains(a))
        || (repo(parts.next()) && repo(parts.next()) && parts.next().is_none())
}

#[cfg(test)]
#[path = "catalog_tests.rs"]
pub(crate) mod tests;
