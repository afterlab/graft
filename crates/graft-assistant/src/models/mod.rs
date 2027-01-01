//! The models of the assistant: the list for download ([`MODELS`], `models.toml`), which of them fits this PC, which one is
//! recommended, and the language models that are here already.

mod here;

pub use here::{Found, found};

use crate::outside::{Agent, Row};
use graft_core::{
    LocalEngine,
    host::{self, Card},
    sources::{Host, NetworkSettings, ResolvedFile, ResolvedModel},
    types::{LicenseInfo, ModelSource},
};
use serde::Deserialize;
use std::{
    path::{Path, PathBuf},
    sync::{Arc, LazyLock},
};

const GIB: f64 = (1u64 << 30) as f64;
/// What the window, the browser and the like hold on a card, in GB.
const OTHERS_GB: f64 = 0.6;
/// A conversation of 32,000 tokens only where this much stays free beside it, in GB; smaller cards get 16,000.
const ROOM_GB: f64 = 1.5;
pub const LONG_CONTEXT: u32 = 32_768;
pub const SHORT_CONTEXT: u32 = 16_384;
/// Under this much card memory (GiB) there is no model that fits.
const LEAST_CARD: f64 = 5.5;
/// RAM that stays beside a model which does not fit the card and is read from there, in GB.
const RAM_BESIDE_GB: f64 = 8.0;
/// A model is read into RAM whole before it goes to the card, and then takes about this much more than its file.
const IN_RAM: f64 = 1.1;
/// Of the PC's RAM, what models may take by default (`workers.ram_budget_mb`, graft-engine's `limits::models_ram`).
const MODELS_RAM: f64 = 0.6;

/// One model of the list.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub id: String,
    /// `Qwen3.5 9B`.
    pub title: String,
    /// One short line for the picker.
    pub good_at: String,
    /// The recommended one from this much card memory up, in GiB.
    card_gb: Option<f64>,
    vram_16k: f64,
    vram_32k: f64,
    /// The two numbers above are not measured yet.
    #[serde(default)]
    pub estimate: bool,
    /// Thoughts before an answer, in tokens; 0: none.
    #[serde(default)]
    pub thinking: u32,
    /// GB of the file that need not be on the card: experts (a mixture of experts keeps the most used there, the others come from
    /// RAM or from the file when chosen) and tables read on the processor; 0: the whole model is on the card.
    #[serde(default)]
    pub off_card_gb: f64,
    pub license: LicenseInfo,
    repo: String,
    revision: String,
    pub file: ModelFile,
    /// The file that lets it look at pictures.
    pub pictures: ModelFile,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelFile {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

/// The list, the best first.
pub static MODELS: LazyLock<Vec<Model>> = LazyLock::new(|| {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct List {
        model: Vec<Model>,
    }
    toml::from_str::<List>(include_str!("models.toml"))
        .expect("models.toml, checked by a test")
        .model
});

pub fn model(id: &str) -> Option<&'static Model> {
    MODELS.iter().find(|m| m.id == id)
}

/// What decides which model runs here.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pc {
    /// The NVIDIA card the worker computes on.
    pub card: Option<Card>,
    /// Bytes of RAM, used or not.
    pub ram: u64,
}

impl Pc {
    /// Asks the driver: some tenths of a second, so not for the window's own thread.
    pub fn look() -> Self {
        Self::with(host::cards(), host::ram().map_or(0, |(_, total)| total))
    }

    /// `cards` as [`host::cards`] gives them: the worker's own first. The model is sized for **that** card, the one the
    /// worker computes on, not for the largest of two.
    pub fn with(cards: Vec<Card>, ram: u64) -> Self {
        Self {
            card: host::worker_card(cards),
            ram,
        }
    }

    fn card_gib(&self) -> f64 {
        self.card.as_ref().map_or(0.0, |c| c.total as f64 / GIB)
    }

    fn card_gb(&self) -> f64 {
        self.card.as_ref().map_or(0.0, |c| c.total as f64 / 1e9)
    }

    /// The recommended model: by the card's whole memory, so it does not change with what is open. `None`: no NVIDIA
    /// card, or one too small for any model.
    pub fn recommended(&self) -> Option<&'static Model> {
        let card = self.card_gib();
        let fits =
            |m: &&Model| m.card_gb.is_some_and(|least| card >= least) && self.reads(m.file.size);
        let least = |m: &&Model| (m.card_gb.unwrap_or(0.0) * 10.0) as u32;
        MODELS.iter().filter(fits).max_by_key(least)
    }

    /// What the first screen offers: the recommended model; on a PC without a fitting card the user's own Claude Code or
    /// Codex, which needs none ([`crate::Assistant::outside`]).
    pub fn offer(&self, programs: &[Row]) -> Offer {
        match (self.recommended(), programs.first()) {
            (Some(model), _) => Offer::Model(model),
            (None, Some(row)) => Offer::Outside(row.agent),
            (None, None) => Offer::Nothing,
        }
    }

    /// Whether a model of the list works on this PC at all.
    pub fn can_run(&self) -> bool {
        self.card_gib() >= LEAST_CARD
    }

    /// Whether a model with a file of `size` bytes can be read into RAM at all (a PC whose RAM is not known: yes).
    fn reads(&self, size: u64) -> bool {
        self.ram == 0 || size as f64 * IN_RAM <= self.ram as f64 * MODELS_RAM
    }

    fn fit(&self, short: f64, long: f64, size: u64) -> Fit {
        let card = self.card_gb();
        if !self.reads(size) {
            // 17 GB on a PC with 16 GB of RAM: it would end Graft's Python before it reached the card.
            Fit::No
        } else if self.can_run() && short + OTHERS_GB <= card {
            // 8 GB cards keep the rest for their workflows.
            let small = self.card_gib() < 10.5;
            let context = match !small && long + ROOM_GB <= card {
                true => LONG_CONTEXT,
                false => SHORT_CONTEXT,
            };
            Fit::Card { context }
        } else if size as f64 / 1e9 + RAM_BESIDE_GB <= self.ram as f64 / 1e9 && self.can_run() {
            Fit::Slow
        } else {
            Fit::No
        }
    }
}

/// What a user who has chosen nothing yet is offered.
#[derive(Clone, Debug)]
pub enum Offer {
    Model(&'static Model),
    Outside(Agent),
    /// [`NO_CARD`], and how to install one of the programs ([`Agent::install`]).
    Nothing,
}

/// How a model runs on this PC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// "Fits your card", with conversations of this many tokens.
    Card { context: u32 },
    /// "Slow on this PC": it is moved to the card in parts for every word.
    Slow,
    /// "Too large for this PC".
    No,
}

impl Fit {
    pub fn context(self) -> u32 {
        match self {
            Self::Card { context } => context,
            _ => SHORT_CONTEXT,
        }
    }
}

impl Model {
    pub fn fit(&self, pc: &Pc) -> Fit {
        pc.fit(self.vram_16k, self.vram_32k, self.file.size)
    }

    /// Both files.
    pub fn size(&self) -> u64 {
        self.file.size + self.pictures.size
    }

    /// What a step holds on the card, in bytes.
    pub fn vram_bytes(&self, context: u32) -> u64 {
        let gb = match context > SHORT_CONTEXT {
            true => self.vram_32k,
            false => self.vram_16k,
        };
        (gb * 1e9) as u64
    }

    /// Where its files go, below a model folder: `llm/<id>`.
    pub fn folder(&self) -> String {
        format!("llm/{}", self.id)
    }

    /// As Graft's downloader takes it.
    pub fn resolved(&self, net: &NetworkSettings) -> ResolvedModel {
        let (repo, revision) = (&self.repo, &self.revision);
        let file = |f: &ModelFile| ResolvedFile {
            name: f.path.clone(),
            folder: self.folder(),
            size: f.size,
            sha256: Some(f.sha256.clone()),
            url: format!("{}/{repo}/resolve/{revision}/{}", net.hf_endpoint(), f.path),
            origin: Some(ModelSource::HuggingFace {
                repo: repo.clone(),
                file: f.path.clone(),
                revision: Some(revision.clone()),
            }),
        };
        ResolvedModel {
            key: format!("assistant:{}", self.id),
            title: self.title.clone(),
            host: Host::HuggingFace,
            source: format!("huggingface.co/{repo}"),
            page: Some(format!("https://huggingface.co/{repo}")),
            license: Some(self.license.clone()),
            gated: false,
            files: vec![file(&self.file), file(&self.pictures)],
        }
    }

    /// Its two files when both are there whole, in the download folder or a model folder.
    pub fn installed(&self, roots: &[PathBuf]) -> Option<(PathBuf, PathBuf)> {
        let whole = |dir: &Path, f: &ModelFile| {
            let path = dir.join(&f.path);
            let size = std::fs::metadata(&path).ok()?.len();
            (size == f.size).then_some(path)
        };
        roots.iter().find_map(|root| {
            let dir = root.join("llm").join(&self.id);
            Some((whole(&dir, &self.file)?, whole(&dir, &self.pictures)?))
        })
    }
}

/// The folders models are looked for in, the download folder first.
pub fn roots(engine: &LocalEngine) -> Vec<PathBuf> {
    let mut roots = vec![engine.download_folder()];
    let others = engine.models().roots().into_iter().map(|r| r.path);
    for root in others {
        if !roots.contains(&root) {
            roots.push(root);
        }
    }
    roots
}

/// Which model the user chose (config `[assistant] model, file`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Choice {
    /// Nothing chosen yet: the recommended one.
    #[default]
    Recommended,
    /// One of [`MODELS`], by id.
    Listed(String),
    /// A file of the user's own.
    File(PathBuf),
    /// The user's own Claude Code or Codex.
    Outside(Agent),
}

impl From<&graft_core::AssistantSection> for Choice {
    fn from(c: &graft_core::AssistantSection) -> Self {
        if let Some(agent) = c.agent.as_deref().and_then(Agent::from_id) {
            return Self::Outside(agent);
        }
        match (&c.file, &c.model) {
            (Some(file), _) => Self::File(file.clone()),
            (None, Some(id)) => Self::Listed(id.clone()),
            (None, None) => Self::Recommended,
        }
    }
}

impl Choice {
    /// As the config keeps it: `model`, `file` and `agent`, with `enabled` as it was.
    pub fn to_section(&self, enabled: bool) -> graft_core::AssistantSection {
        let (model, file, agent) = match self {
            Self::Recommended => (None, None, None),
            Self::Listed(id) => (Some(id.clone()), None, None),
            Self::File(file) => (None, Some(file.clone()), None),
            Self::Outside(agent) => (None, None, Some(agent.id().to_owned())),
        };
        graft_core::AssistantSection {
            model,
            file,
            agent,
            enabled,
            ..Default::default()
        }
    }
}

/// A model that is here and can be asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picked {
    /// The id of the list, or the file's path: tells two models apart.
    pub id: String,
    pub title: String,
    pub file: PathBuf,
    pub pictures: Option<PathBuf>,
    /// It can look at pictures.
    pub sees: bool,
    pub context: u32,
    pub thinking: u32,
    pub vram_bytes: u64,
    /// Not a model on the card but the user's own program; there is no file then.
    pub agent: Option<Agent>,
}

impl Picked {
    /// A program of the user's own in place of a model: nothing on the card, at any time.
    pub fn outside(agent: Agent) -> Self {
        Self {
            id: agent.id().into(),
            title: agent.title().into(),
            file: PathBuf::new(),
            pictures: None,
            sees: true,
            context: LONG_CONTEXT,
            thinking: 0,
            vram_bytes: 0,
            agent: Some(agent),
        }
    }

    /// Stands for a model where the answers are recorded.
    pub(crate) fn scripted(choice: &Choice) -> Self {
        if let Choice::Outside(agent) = choice {
            return Self::outside(*agent);
        }
        let listed = match choice {
            Choice::Listed(id) => model(id),
            _ => None,
        };
        Self {
            id: listed.map_or("scripted".into(), |m| m.id.clone()),
            title: listed.map_or("Recorded answers".into(), |m| m.title.clone()),
            file: PathBuf::from("recorded"),
            pictures: None,
            sees: false,
            context: LONG_CONTEXT,
            thinking: 0,
            vram_bytes: 0,
            agent: None,
        }
    }
}

/// The chosen model as it is on this PC now, or a sentence that says why there is none.
pub fn pick(choice: &Choice, pc: &Pc, roots: &[PathBuf]) -> Result<Arc<Picked>, String> {
    if let Choice::File(file) = choice {
        return own(file, pc).map(Arc::new);
    }
    if let Choice::Outside(agent) = choice {
        return Ok(Arc::new(Picked::outside(*agent)));
    }
    let model = match choice {
        // Chosen on a PC with a card, and now there is none (or the PC is another): no built-in assistant here (plan E).
        Choice::Listed(_) if !pc.can_run() => return Err(NO_CARD.to_owned()),
        Choice::Listed(id) => model(id).ok_or_else(|| format!("No model is called {id}"))?,
        _ => pc.recommended().ok_or(NO_CARD)?,
    };
    let Some((file, pictures)) = model.installed(roots) else {
        return Err(format!("{} is not on this PC yet", model.title));
    };
    let context = model.fit(pc).context();
    Ok(Arc::new(Picked {
        id: model.id.clone(),
        title: model.title.clone(),
        file,
        pictures: Some(pictures),
        sees: true,
        context,
        thinking: model.thinking,
        vram_bytes: model.vram_bytes(context),
        agent: None,
    }))
}

pub const NO_CARD: &str = "The assistant needs an NVIDIA graphics card with 6 GB or more";

/// What a file of the user's own takes on the card: itself and a conversation, by its size. The measured ones lie under it.
fn own_needs(size: u64) -> (f64, f64) {
    let gb = size as f64 / 1e9;
    (gb * 1.1 + 2.0, gb * 1.1 + 3.0)
}

fn own(file: &Path, pc: &Pc) -> Result<Picked, String> {
    let found = graft_core::language_model(file)?;
    let size = std::fs::metadata(file).map_or(0, |m| m.len());
    let (short, long) = own_needs(size);
    let context = pc.fit(short, long, size).context();
    let gb = if context > SHORT_CONTEXT { long } else { short };
    Ok(Picked {
        id: file.to_string_lossy().into_owned(),
        title: found.title,
        file: file.to_path_buf(),
        pictures: found.pictures,
        sees: found.sees,
        context,
        thinking: 0,
        vram_bytes: (gb * 1e9) as u64,
        agent: None,
    })
}

#[cfg(test)]
mod tests;
