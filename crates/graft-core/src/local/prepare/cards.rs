//! The model library: the plugins' cards, joined with what is installed and what this machine holds. What a card needs
//! besides its versions is what the preparation of its workflow would download, so the two never differ.

use super::plan::{Changes, Draft};
use crate::{
    CardModel, CardVersionInfo, DeclaredModelInfo, Fit, ModelCardInfo, OTHER_SECTION, Result,
    local::LocalEngine, templates, util::other,
};
use graft_graph::{GraphDoc, Input, Scope};
use graft_registry::{DeclaredEntry, Fill, Room};
use graft_types::{CardVersion, InPortRef, LicenseTerms, ModelCard, card_model};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    sync::LazyLock,
};

/// Plugin and id of a declared model.
type Key = (String, String);

const SECTIONS: [&str; 8] = [
    "pictures", "video", "music", "speech", "language", "upscale", "control", "3d",
];

/// Every model runs without a graphics card, in fp32 on the processor. Up to this size it takes minutes: SD 1.5, speech,
/// masks, depth. A larger one takes hours, and so does a video of any size; for 3D nobody has tried.
const PROCESSOR_BYTES: u64 = 4_500_000_000;

pub(super) fn on_processor(section: &str, largest: u64) -> bool {
    largest <= PROCESSOR_BYTES && !matches!(section, "video" | "3d")
}

static TEMPLATES: LazyLock<HashMap<String, GraphDoc>> = LazyLock::new(|| {
    let all = templates::templates().into_iter();
    all.map(|t| (t.name, t.graph)).collect()
});

/// Everything the cards are made from, read once.
struct Library<'a> {
    engine: &'a LocalEngine,
    room: Room,
    declared: BTreeMap<Key, DeclaredModelInfo>,
    /// Registry name of each installed copy of a declared model.
    installed: HashMap<String, Key>,
}

/// What a workflow needs besides the versions of a card.
#[derive(Default)]
struct Needs {
    parts: Vec<CardModel>,
    /// Inputs nobody has a file for, by the node's title.
    missing: Vec<String>,
    /// Nothing is to be downloaded.
    ready: bool,
    /// The models an input of it could be offered, in every size.
    offered: BTreeSet<Key>,
}

impl LocalEngine {
    /// [`Self::model_cards`], once it is known what this machine holds and whether there is a Hugging Face token.
    pub(crate) async fn list_cards(&self) -> Result<Vec<ModelCardInfo>> {
        self.know_room().await;
        let declared = self.models.declared();
        let mut gated = declared.iter().filter(|d| d.model.gated);
        if !self.models.room().token
            && gated.any(|d| self.models.installed(d).is_none())
            && self.hf_token().await.is_some()
        {
            let room = Room {
                token: true,
                ..self.models.room()
            };
            self.models.set_room(room);
        }
        let me = self.me.upgrade();
        let me = me.ok_or_else(|| other("the engine is shutting down"))?;
        tokio::task::spawn_blocking(move || me.model_cards())
            .await
            .map_err(|e| other(e.to_string()))
    }

    /// The shipped workflows that take one of the models of a card, by plugin and id of the card: name and title, the
    /// card's own first. It reads every template: call it once, off the window's thread.
    pub fn card_workflows(&self) -> BTreeMap<Key, Vec<(String, String)>> {
        let cards = self.nodes.get().model_cards();
        let mut of: HashMap<Key, Vec<Key>> = HashMap::new();
        for (plugin, card) in &cards {
            for name in card.versions.iter().flat_map(|v| &v.models) {
                let (from, id) = card_model(plugin.as_str(), name);
                let at = of.entry((from.to_owned(), id.to_owned())).or_default();
                at.push((plugin.to_string(), card.id.clone()));
            }
        }
        let mut out: BTreeMap<Key, Vec<(String, String)>> = BTreeMap::new();
        for (name, graph) in TEMPLATES.iter() {
            let mut takes = BTreeSet::new();
            let mut take = |d: &DeclaredEntry| {
                let key = (d.plugin.to_string(), d.model.id.clone());
                takes.extend(of.get(&key).into_iter().flatten().cloned());
            };
            let mut filled = graph.clone();
            graft_graph::for_each_node_mut(&mut filled.nodes, |_, node| {
                for (_, input) in node.inputs.iter_mut() {
                    if let Input::Const { value } = input {
                        graft_registry::for_each_ref(value, &mut |_, m| {
                            if !crate::sources::origins::is_open(&m)
                                && let Some(d) = self.models.declared_for(&m)
                            {
                                take(&d);
                            }
                        });
                    }
                }
            });
            for slot in self.models.fill_with_offers(&mut filled, &[]) {
                if let Fill::Declared { models, .. } = slot.fill {
                    models.iter().for_each(&mut take);
                }
            }
            for card in takes {
                let title = graph.meta.title.clone();
                out.entry(card).or_default().push((name.clone(), title));
            }
        }
        let own: HashMap<Key, Option<String>> = (cards.into_iter())
            .map(|(plugin, card)| ((plugin.to_string(), card.id), card.template))
            .collect();
        for (card, list) in &mut out {
            let own = own.get(card).and_then(Option::as_ref);
            list.sort_by(|a, b| (Some(&a.0) != own, &a.1).cmp(&(Some(&b.0) != own, &b.1)));
        }
        out
    }

    /// The model library: every card of the loaded plugins, and a plain one for each declared model no card names.
    pub fn model_cards(&self) -> Vec<ModelCardInfo> {
        let mut library = Library {
            engine: self,
            room: self.models.room(),
            declared: BTreeMap::new(),
            installed: HashMap::new(),
        };
        for info in self.declared_models() {
            let key = (info.plugin.clone(), info.model.id.clone());
            if let Some(name) = &info.installed {
                library.installed.insert(name.clone(), key.clone());
            }
            library.declared.insert(key, info);
        }
        let registry = self.nodes.get();
        let mut placed = BTreeSet::new();
        let mut cards: Vec<ModelCardInfo> = Vec::new();
        for (plugin, card) in registry.model_cards() {
            if let Some(info) = library.card(plugin.as_str(), &card, &mut placed) {
                let versions = info.versions.iter();
                let named = versions.flat_map(|v| v.models.iter().chain(&v.parts));
                let named = named.chain(&info.extras);
                placed.extend(named.map(|m| (m.plugin.clone(), m.model.clone())));
                cards.push(info);
            }
        }
        // A companion comes with the model that needs it.
        for (key, info) in &library.declared {
            let needs = info.model.needs.iter().cloned();
            placed.extend(needs.map(|id| (key.0.clone(), id)));
        }
        let title_of: HashMap<String, String> = registry
            .plugins()
            .map(|p| (p.manifest.name.to_string(), p.manifest.title.clone()))
            .collect();
        for (key, info) in &library.declared {
            if placed.contains(key) {
                continue;
            }
            let plain = ModelCard {
                id: info.model.id.clone(),
                title: info.model.title.clone(),
                maker: title_of.get(&key.0).cloned().unwrap_or_default(),
                section: OTHER_SECTION.into(),
                summary: info.model.description.clone(),
                tags: Vec::new(),
                versions: vec![CardVersion {
                    label: info.model.title.clone(),
                    models: vec![info.model.id.clone()],
                    by_hand: false,
                }],
                extras: Vec::new(),
                template: None,
                pick: false,
            };
            cards.extend(library.card(&key.0, &plain, &mut BTreeSet::new()));
        }
        cards
    }
}

impl Library<'_> {
    /// A card with the versions whose models are all declared; none without one.
    fn card(
        &self,
        plugin: &str,
        card: &ModelCard,
        placed: &mut BTreeSet<Key>,
    ) -> Option<ModelCardInfo> {
        let key = |name: &String| {
            let (plugin, id) = card_model(plugin, name);
            (plugin.to_owned(), id.to_owned())
        };
        let own: BTreeSet<Key> = card
            .versions
            .iter()
            .flat_map(|v| v.models.iter().map(key))
            .collect();
        let template = card.template.as_ref();
        let template = template.filter(|name| TEMPLATES.contains_key(*name));
        let needs = template.map(|name| self.needs(&TEMPLATES[name], &own, placed));
        let needs = needs.unwrap_or_default();
        let mut versions = Vec::new();
        for v in &card.versions {
            let keys: Vec<Key> = v.models.iter().map(key).collect();
            let models: Option<Vec<CardModel>> = keys.iter().map(|k| self.model(k)).collect();
            let (Some(models), false) = (models, keys.is_empty()) else {
                continue;
            };
            let mut parts = needs.parts.clone();
            for k in &keys {
                self.add_companions(k, &own, &mut parts);
            }
            let largest = keys.iter().map(|k| self.declared[k].model.total_bytes());
            let largest = largest.max().unwrap_or_default();
            versions.push(CardVersionInfo {
                label: v.label.clone(),
                bytes: models.iter().map(|m| m.bytes).sum(),
                download_bytes: models.iter().chain(&parts).map(|m| m.left_bytes).sum(),
                card_bytes: largest / 3 * 4,
                fit: match &self.room.card {
                    None if on_processor(&card.section, largest) => Fit::Processor,
                    None => Fit::NoCard,
                    Some(_) if self.room.holds(largest) => Fit::Fits,
                    Some(_) => Fit::Slower,
                },
                why: String::new(),
                by_hand: v.by_hand,
                installed: models.iter().all(|m| m.installed.is_some()),
                missing: needs.missing.clone(),
                // One that does another job has no workflow when the card's does not ask for it.
                template: template
                    .filter(|_| !v.by_hand || keys.iter().all(|k| needs.offered.contains(k)))
                    .cloned(),
                models,
                parts,
            });
        }
        let recommended = self.recommend(&mut versions)?;
        let best = &versions[recommended];
        let license = best.models[0].license.clone();
        let used = || best.models.iter().chain(&best.parts);
        let terms = used()
            .map(|m| m.license.as_ref()?.terms)
            .try_fold(LicenseTerms::Free, |all, one| Some(all.and(one?)));
        let extras: Vec<CardModel> = card
            .extras
            .iter()
            .filter_map(|e| self.model(&key(e)))
            .collect();
        let known = SECTIONS.contains(&card.section.as_str());
        Some(ModelCardInfo {
            plugin: plugin.to_owned(),
            id: card.id.clone(),
            title: card.title.clone(),
            maker: card.maker.clone(),
            section: if known {
                card.section.clone()
            } else {
                OTHER_SECTION.into()
            },
            summary: card.summary.clone(),
            tags: card.tags.clone(),
            pick: card.pick,
            recommended,
            installed: versions.iter().any(|v| v.installed),
            ready: needs.ready,
            downloading: versions
                .iter()
                .flat_map(|v| v.models.iter().chain(&v.parts))
                .chain(&extras)
                .any(|m| m.downloading),
            needs_token: used().any(|m| m.needs_token),
            license,
            terms,
            extras,
            versions,
        })
    }

    /// Marks the version for this machine, and says of the others what speaks for or against them.
    fn recommend(&self, versions: &mut [CardVersionInfo]) -> Option<usize> {
        let largest = |v: &CardVersionInfo| v.models.iter().map(|m| m.bytes).max().unwrap_or(0);
        let gated = |v: &CardVersionInfo| v.models.iter().any(|m| self.gated(m));
        let open: Vec<usize> = (0..versions.len())
            .filter(|at| !versions[*at].by_hand)
            .collect();
        // Only what is set aside is left, when the others are not declared.
        let open = if open.is_empty() {
            (0..versions.len()).collect()
        } else {
            open
        };
        let sizes = open
            .iter()
            .map(|at| (largest(&versions[*at]), gated(&versions[*at])));
        let best = open[self.room.best(sizes)?];
        let picked = largest(&versions[best]);
        for (at, v) in versions.iter_mut().enumerate() {
            v.why = match at == best {
                true => self.room.why(picked, open.len() > 1),
                false if v.by_hand => String::new(),
                false => self.room.instead(picked, largest(v)),
            };
        }
        Some(best)
    }

    fn gated(&self, m: &CardModel) -> bool {
        let key = (m.plugin.clone(), m.model.clone());
        self.declared.get(&key).is_some_and(|d| d.model.gated)
    }

    fn model(&self, key: &Key) -> Option<CardModel> {
        let d = self.declared.get(key)?;
        let here = d.installed.is_some();
        Some(CardModel {
            plugin: d.plugin.clone(),
            model: d.model.id.clone(),
            title: d.model.title.clone(),
            bytes: d.model.total_bytes(),
            left_bytes: if here { 0 } else { d.plan.download_bytes },
            installed: d.installed.clone(),
            downloading: d.downloading,
            needs_token: d.model.gated && !self.room.token && !here,
            license: d.model.license.clone(),
            page: d.plan.page.clone(),
        })
    }

    /// What `graph` needs besides `own`, the versions of the card.
    /// Whatever could fill one of its inputs is `placed`.
    fn needs(&self, graph: &GraphDoc, own: &BTreeSet<Key>, placed: &mut BTreeSet<Key>) -> Needs {
        let models = &self.engine.models;
        let (Draft { plan, .. }, _) = self.engine.models_of(graph, &Changes::default());
        // What each open input would be offered on a PC without models, in every size.
        let mut offered: HashMap<(Scope, InPortRef), Vec<Key>> = HashMap::new();
        for slot in models.fill_with_offers(&mut graph.clone(), &[]) {
            if let Fill::Declared { models, .. } = slot.fill {
                let keys = models
                    .iter()
                    .map(|d| (d.plugin.to_string(), d.model.id.clone()));
                offered.insert((slot.scope, slot.to), keys.collect());
            }
        }
        let mut parts: Vec<CardModel> = Vec::new();
        for row in plan.downloads.iter().filter(|r| !r.optional) {
            let mut fitting = row
                .others
                .iter()
                .map(|o| (o.plugin.clone(), o.model.clone()));
            let key = (row.plugin.clone(), row.model.clone());
            if !own.contains(&key) && !fitting.any(|key| own.contains(&key)) {
                add(&mut parts, self.model(&key));
            }
        }
        for found in &plan.found {
            let at = InPortRef {
                node: found.input.node.clone(),
                port: found.input.port.clone(),
            };
            let fitting = offered.get(&(found.input.scope.clone(), at));
            let fitting = fitting.map(Vec::as_slice).unwrap_or_default();
            // The file here is a declared one, or another that does the job of those the input would be offered.
            let here = self.installed.get(&found.name);
            if here.into_iter().chain(fitting).any(|key| own.contains(key)) {
                continue;
            }
            let part = here.or(fitting.first()).and_then(|key| self.model(key));
            add(
                &mut parts,
                part.map(|p| CardModel {
                    left_bytes: 0,
                    installed: Some(found.name.clone()),
                    needs_token: false,
                    ..p
                }),
            );
        }
        let offered: BTreeSet<Key> = offered.into_values().flatten().collect();
        placed.extend(offered.iter().cloned());
        let inputs = plan.unknown.iter().flat_map(|u| &u.inputs);
        Needs {
            missing: inputs.map(|i| i.title.clone()).collect(),
            ready: plan.downloads.iter().all(|d| d.optional) && plan.unknown.is_empty(),
            parts,
            offered,
        }
    }

    /// The models `key` does not run without.
    fn add_companions(&self, key: &Key, own: &BTreeSet<Key>, parts: &mut Vec<CardModel>) {
        for id in &self.declared[key].model.needs {
            let needed = (key.0.clone(), id.clone());
            if !own.contains(&needed) && add(parts, self.model(&needed)) {
                self.add_companions(&needed, own, parts);
            }
        }
    }
}

/// Adds a part that is not in the list yet; whether it did.
fn add(parts: &mut Vec<CardModel>, part: Option<CardModel>) -> bool {
    let Some(part) = part else { return false };
    let same = |p: &CardModel| (&p.plugin, &p.model) == (&part.plugin, &part.model);
    let new = !parts.iter().any(same);
    if new {
        parts.push(part);
    }
    new
}
