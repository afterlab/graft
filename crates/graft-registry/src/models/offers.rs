//! Which declared model fills an open slot: what each declaration will be once it is installed, judged by the rules that
//! pick among installed files ([`super::open_slots`]), and among files that do equally the one this machine has room
//! for ([`Room::pick`]). The window, the assistant, MCP and `graft models` all ask here, so they name the same file.

use graft_graph::{GraphDoc, Node, Scope};
use graft_types::{ArchId, InPortRef, ModelKind, ModelRef, PortName};
use std::path::PathBuf;

use super::{
    DeclaredEntry, Detected, FileFormat, ModelEntry, ModelRegistry,
    open_slots::{self, Distance, arch_fits, is_pattern, name_fits, plain_distance},
};

/// What the machine can hold, for the choice between files of one model.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Room {
    /// The largest card: its name and its memory in bytes.
    pub card: Option<(String, u64)>,
    /// The machine's memory in bytes.
    pub ram: Option<u64>,
    /// A Hugging Face token is stored: a gated file can be fetched.
    pub token: bool,
}

/// What an open slot of a workflow got.
#[derive(Clone, Debug)]
pub struct OpenSlot {
    pub scope: Scope,
    pub to: InPortRef,
    /// The reference, with the architecture its node asks for.
    pub want: ModelRef,
    pub fill: Fill,
}

#[derive(Clone, Debug)]
pub enum Fill {
    /// This installed file.
    Installed(ModelRef),
    /// Nothing installed fits; these declared models do. The first is the one for this machine and `why` says so in a
    /// few words (empty when there is nothing to say); the others are other sizes of it.
    Declared {
        models: Vec<DeclaredEntry>,
        why: String,
    },
    Nothing,
}

/// One thing a declared model is once it is installed.
pub(super) struct Expected<'a> {
    pub(super) declared: &'a DeclaredEntry,
    pub(super) role: ModelEntry,
}

impl Expected<'_> {
    /// The reference a slot gets for it.
    pub(super) fn reference(&self) -> ModelRef {
        ModelRef {
            kind: self.role.detected.kind.clone(),
            ..self.declared.model_ref()
        }
    }
}

pub(super) fn expected(declared: &[DeclaredEntry]) -> Vec<Expected<'_>> {
    declared
        .iter()
        .flat_map(|d| {
            std::iter::once(&d.model.kind)
                .chain(&d.model.also)
                .map(move |kind| Expected {
                    declared: d,
                    role: role(d, kind),
                })
        })
        .collect()
}

fn role(d: &DeclaredEntry, kind: &ModelKind) -> ModelEntry {
    let mut detected = Detected::new(kind.as_str(), "declared");
    // The rules name a Wan variant beside its family, a declaration names both in one.
    (detected.arch, detected.subtype) = match d.model.arch.as_ref().map(|a| a.as_str()) {
        Some(arch) if kind.as_str() == "diffusion_model" && arch.starts_with("wan") => {
            let (family, variant) = arch.split_once('.').unzip();
            (
                Some(ArchId::new(family.unwrap_or(arch))),
                variant.map(str::to_owned),
            )
        }
        _ => (d.model.arch.clone(), None),
    };
    if kind.as_str() == "vae" {
        detected.capabilities = vec!["decoder".into(), "encoder".into()];
    }
    detected.plugin = Some(d.plugin.clone());
    let extension = d.name.rsplit('.').next().unwrap_or_default();
    ModelEntry {
        path: PathBuf::from(&d.name),
        name: d.name.clone(),
        size: d.model.total_bytes(),
        mtime_ns: 0,
        sha256: Some(d.digest.clone()),
        format: match d.model.folder {
            true => FileFormat::Folder,
            false => FileFormat::from_extension(extension).unwrap_or(FileFormat::Other),
        },
        detected,
        folder: None,
    }
}

impl Room {
    /// Weights up to three quarters of the card's memory leave room for the work itself.
    pub fn holds(&self, bytes: u64) -> bool {
        self.card
            .as_ref()
            .is_some_and(|(_, card)| bytes <= card / 4 * 3)
            && self.ram.is_none_or(|ram| bytes <= ram)
    }

    /// The smaller, the better a file is for this machine.
    fn order(&self, size: u64, gated: bool) -> (bool, bool, u64) {
        let fits = self.holds(size);
        let by_size = if fits { u64::MAX - size } else { size };
        (gated && !self.token, !fits, by_size)
    }

    /// Which of several versions of one model is for this machine, by the largest file of each and whether it is gated:
    /// the rule of [`Self::pick`]. Equals: the first.
    pub fn best(&self, versions: impl IntoIterator<Item = (u64, bool)>) -> Option<usize> {
        let versions = versions.into_iter().enumerate();
        versions
            .min_by_key(|(_, (size, gated))| self.order(*size, *gated))
            .map(|(at, _)| at)
    }

    /// Of the models nearest to what the slot asks for, the largest that fits the card and the memory, for a larger file
    /// of the same model loses less; without a card, or when none fits, the smallest. A file that needs an account is
    /// taken only when a token is stored or there is no other. Equals: safetensors first, then as declared.
    pub(super) fn pick<'e, 'a>(
        &self,
        fitting: Vec<(Distance, &'e Expected<'a>)>,
    ) -> Option<(Vec<&'e Expected<'a>>, String)> {
        let nearest = fitting.iter().map(|(d, _)| *d).min()?;
        let mut same: Vec<&Expected> = fitting
            .into_iter()
            .filter_map(|(d, e)| (d == nearest).then_some(e))
            .collect();
        same.sort_by_key(|e| {
            (
                self.order(e.role.size, e.declared.model.gated),
                e.role.format == FileFormat::Gguf,
            )
        });
        let why = self.why(same[0].role.size, same.len() > 1);
        Some((same, why))
    }

    /// What speaks for or against another size of a model than the one picked, in a few words.
    pub fn instead(&self, picked: u64, other: u64) -> String {
        match other.cmp(&picked) {
            std::cmp::Ordering::Less => "smaller, a little less exact".into(),
            std::cmp::Ordering::Equal => "the same size in another format".into(),
            std::cmp::Ordering::Greater if self.holds(other) => {
                "larger, a little more exact".into()
            }
            std::cmp::Ordering::Greater => {
                "larger: part of it waits in memory, so it runs slower".into()
            }
        }
    }

    /// Why this file, in a few words; `choice`: there were others.
    pub fn why(&self, bytes: u64, choice: bool) -> String {
        let Some((card, total)) = &self.card else {
            return match choice {
                true => "the smallest, as Graft found no graphics card".into(),
                false => String::new(),
            };
        };
        let short = card
            .trim_start_matches("NVIDIA ")
            .trim_start_matches("GeForce ");
        let slower = "part of it waits in memory, so it runs slower";
        match (self.holds(bytes), choice) {
            (true, true) => format!(
                "the best that fits your {short} ({})",
                graft_types::fs_util::card_label(*total)
            ),
            (true, false) => String::new(),
            (false, true) => format!("the smallest; on your {short} {slower}"),
            (false, false) => format!("on your {short} {slower}"),
        }
    }
}

impl ModelRegistry {
    /// What this machine has room for: the engine says so once it has asked the driver.
    pub fn set_room(&self, room: Room) {
        self.inner.state.write().expect("registry state").room = room;
    }

    pub fn room(&self) -> Room {
        self.inner
            .state
            .read()
            .expect("registry state")
            .room
            .clone()
    }

    /// Fills every open slot of `graph` in place, with an installed file or with the declared model to download for it,
    /// and tells what each one got. A slot nothing fits stays open.
    pub fn fill_with_offers(
        &self,
        graph: &mut GraphDoc,
        installed: &[ModelEntry],
    ) -> Vec<OpenSlot> {
        let (declared, room) = self.offered();
        open_slots::walk_open_slots(graph, installed, &expected(&declared), &room)
    }

    fn offered(&self) -> (std::sync::Arc<Vec<DeclaredEntry>>, Room) {
        let s = self.inner.state.read().expect("registry state");
        (s.declared.clone(), s.room.clone())
    }

    /// The declared model for an open slot that only its reference describes. A slot with no architecture (a pickle's:
    /// GFPGAN, Real-ESRGAN) takes a declared model that has none either; an annotator's says what it finds, which a
    /// slot need not name (`*yunet*`).
    pub(super) fn offer_for_pattern(&self, m: &ModelRef) -> Option<DeclaredEntry> {
        let (declared, room) = self.offered();
        let expected = expected(&declared);
        let unnamed = m.kind.as_str() == "annotator" && m.name != "*";
        let fits = |e: &&Expected| {
            e.role.detected.kind == m.kind
                && e.role.is_folder() == m.folder
                && match (&m.arch, &e.declared.model.arch) {
                    (Some(want), _) => arch_fits(want.as_str(), &e.role),
                    (None, arch) => arch.is_none() || unnamed,
                }
                && name_fits(&m.name, &e.role.name)
        };
        let fitting = expected.iter().filter(fits);
        let fitting = fitting.map(|e| (plain_distance(&e.role, m), e)).collect();
        let (models, _) = room.pick(fitting)?;
        Some(models.first()?.declared.clone())
    }

    /// The declared model a reference at an input of a node can be downloaded as: [`Self::declared_for`], and for an
    /// open slot with what the node itself says (a loader's family, the noise expert of a Wan pair).
    pub fn declared_at(&self, node: &Node, port: &PortName, m: &ModelRef) -> Option<DeclaredEntry> {
        if m.sha256.is_none() && is_pattern(&m.name) {
            let (declared, room) = self.offered();
            let expected = expected(&declared);
            if let Some(d) = open_slots::offer_at(node, port, m, &expected, &room) {
                return Some(d);
            }
        }
        self.declared_for(m)
    }
}

#[cfg(test)]
#[path = "offers_tests.rs"]
mod tests;
