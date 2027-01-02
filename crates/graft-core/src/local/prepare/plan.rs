//! What a workflow still needs: the models of every input, the Python parts of its nodes, packs that are not there, and
//! what else a first run would stop at.

use super::{Choice, GATED_HELP, Given};
use crate::{
    GraphSource, PrepareDownload, PrepareFound, PrepareHelp, PrepareInput, PrepareOther,
    PreparePlan, PreparePlugin, PrepareProblem, PreparePython, PrepareUnknown, Result,
    local::{LocalEngine, requires::used_plugins, run::Source},
    sources::origins,
    util::other,
};
use graft_graph::{Diagnostic, GraphDoc, Input, Node, NodeMap, Scope, Severity, for_each_node_mut};
use graft_registry::{DeclaredEntry, Fill, ModelEntry, ModelQuery, OpenSlot, Room, download};
use graft_types::{
    InPortRef, ModelCard, ModelKind, ModelRef, NodeId, NodeSpec, NodeTypeRef, PluginName, PortName,
    SubgraphId, WorkerKind, card_model, fs_util::size_label,
};
use graft_workers::{EnvId, EnvState};
use serde_json::json;
use std::{
    collections::{BTreeSet, HashMap},
    path::{Path, PathBuf},
    sync::Arc,
};

/// A plan, and which file goes into which input once it is here.
pub(super) struct Draft {
    pub plan: PreparePlan,
    pub choices: Vec<Choice>,
    pub given: Vec<Given>,
    /// The workflow's graph id.
    pub graph: String,
}

/// What the user changed in the list: rows left out, and other files in place of the chosen ones.
#[derive(Clone, Debug, Default)]
pub(super) struct Changes {
    pub skip: Vec<(String, String)>,
    pub instead: Vec<(String, String)>,
}

/// The rows of the plan while it is made.
struct Rows<'a> {
    engine: &'a LocalEngine,
    changes: &'a Changes,
    room: Room,
    folder: PathBuf,
    list: Vec<PrepareDownload>,
    choices: Vec<Choice>,
}

fn key(d: &DeclaredEntry) -> (String, String) {
    (d.plugin.to_string(), d.model.id.clone())
}

/// The row of a declared model that is not here. `token`: one for Hugging Face is stored.
pub(super) fn row_of(d: &DeclaredEntry, folder: &Path, token: bool) -> PrepareDownload {
    let plan = download::plan_missing(d, folder);
    let (plugin, model) = key(d);
    // A plain link to a repository says more than its host.
    let page = plan
        .page
        .as_deref()
        .and_then(|p| p.strip_prefix("https://"));
    let source = page.unwrap_or(&plan.source).split('@').next();
    PrepareDownload {
        file: d.name.rsplit('/').next().unwrap_or(&d.name).to_owned(),
        title: d.model.title.clone(),
        bytes: plan.total_bytes,
        left_bytes: plan.download_bytes,
        source: source.unwrap_or_default().to_owned(),
        page: plan.page.or_else(|| plan.license.as_ref()?.url.clone()),
        license: plan.license,
        gated: plan.gated,
        needs_token: plan.gated && !token,
        why: String::new(),
        inputs: Vec::new(),
        // Until an input that is in use asks for it.
        optional: true,
        chosen: false,
        others: Vec::new(),
        plugin,
        model,
    }
}

impl Rows<'_> {
    /// One more input for a file that is not here. `models`: the picked one, then those that would do as well.
    fn add(&mut self, models: &[DeclaredEntry], why: &str, input: &PrepareInput, used: bool) {
        let wanted = |d: &&DeclaredEntry| self.changes.instead.contains(&key(d));
        let picked = models.iter().find(wanted).unwrap_or(&models[0]);
        let (plugin, model) = key(picked);
        let row = match self
            .list
            .iter()
            .position(|r| r.plugin == plugin && r.model == model)
        {
            Some(at) => at,
            None => {
                let mut row = self.row(picked, models);
                if picked.model.id == models[0].model.id {
                    row.why = why.to_owned();
                }
                self.list.push(row);
                self.list.len() - 1
            }
        };
        let row = &mut self.list[row];
        if row.inputs.contains(input) {
            return;
        }
        row.inputs.push(input.clone());
        row.optional &= !used;
        for d in self.companions(picked) {
            let why = format!("{} does not run without it", picked.model.title);
            self.add(&[d], &why, input, used);
        }
    }

    fn row(&self, d: &DeclaredEntry, models: &[DeclaredEntry]) -> PrepareDownload {
        let others = models.iter().filter(|o| o.model.id != d.model.id);
        PrepareDownload {
            others: others
                .map(|o| PrepareOther {
                    plugin: o.plugin.to_string(),
                    model: o.model.id.clone(),
                    title: o.model.title.clone(),
                    bytes: o.model.total_bytes(),
                    why: self
                        .room
                        .instead(d.model.total_bytes(), o.model.total_bytes()),
                })
                .collect(),
            ..row_of(d, &self.folder, self.room.token)
        }
    }

    /// The models `d` does not run without that are not here.
    fn companions(&self, d: &DeclaredEntry) -> Vec<DeclaredEntry> {
        let models = &self.engine.models;
        let of = |id: &String| {
            let mut all = models.declared().into_iter();
            all.find(|o| o.plugin == d.plugin && &o.model.id == id)
        };
        let needed = d.model.needs.iter().filter_map(of);
        needed.filter(|o| models.installed(o).is_none()).collect()
    }

    /// What a file that is here does not run without.
    fn add_companions(&mut self, m: &ModelRef, input: &PrepareInput, used: bool) {
        let Some(d) = self.engine.models.declared_for(m) else {
            return;
        };
        for needed in self.companions(&d) {
            let why = format!("{} does not run without it", d.model.title);
            self.add(&[needed], &why, input, used);
        }
    }

    fn choose(
        &mut self,
        input: &PrepareInput,
        name: Option<&str>,
        kind: &ModelKind,
        models: &[DeclaredEntry],
    ) {
        let wanted = |d: &&DeclaredEntry| self.changes.instead.contains(&key(d));
        let (plugin, model) = key(models.iter().find(wanted).unwrap_or(&models[0]));
        self.choices.push(Choice {
            scope: input.scope.clone(),
            node: input.node.clone(),
            port: input.port.clone(),
            name: name.map(str::to_owned),
            kind: kind.clone(),
            plugin,
            model,
        });
    }
}

/// The nodes of one scope.
pub(super) fn nodes_of<'a>(graph: &'a GraphDoc, scope: &Scope) -> Option<&'a NodeMap> {
    match scope {
        Scope::Root => Some(&graph.nodes),
        Scope::Subgraph(id) => graph.subgraphs.get(id).map(|s| &s.nodes),
    }
}

fn scopes(graph: &GraphDoc) -> impl Iterator<Item = (Scope, &NodeMap)> {
    let subs = graph.subgraphs.iter();
    std::iter::once((Scope::Root, &graph.nodes))
        .chain(subs.map(|(id, s)| (Scope::Subgraph(id.clone()), &s.nodes)))
}

/// The subgraphs a run gets to: those of nodes that are not muted or bypassed, and the bodies of flow nodes.
fn reached(graph: &GraphDoc) -> BTreeSet<SubgraphId> {
    let mut seen = BTreeSet::new();
    let mut next = vec![&graph.nodes];
    while let Some(nodes) = next.pop() {
        for node in nodes.values().filter(|n| n.mode.is_active()) {
            let own = match &node.ty {
                NodeTypeRef::Subgraph(id) => Some(id.to_string()),
                NodeTypeRef::Plugin { .. } => None,
            };
            let bodies = node
                .props
                .values()
                .filter_map(|v| v.as_str().map(str::to_owned));
            for name in own.into_iter().chain(bodies) {
                let found = graph
                    .subgraphs
                    .iter()
                    .find(|(id, _)| id.to_string() == name);
                if let Some((id, sub)) = found
                    && seen.insert(id.clone())
                {
                    next.push(&sub.nodes);
                }
            }
        }
    }
    seen
}

fn words(id: &str) -> String {
    id.replace('_', " ")
}

impl LocalEngine {
    /// What `src` needs now, with the user's changes to the list.
    pub(super) async fn draft(&self, src: &GraphSource, changes: &Changes) -> Result<Draft> {
        self.know_room().await;
        let source = self.source_graph(src)?;
        let (graph, dir) = (source.graph, source.dir);
        let me = self
            .me
            .upgrade()
            .ok_or_else(|| other("the engine is shutting down"))?;
        let mut wanted = graph.clone();
        if let GraphSource::Graph { graph, .. } = src
            && !changes.instead.is_empty()
        {
            // Not with the files that are here in its inputs: another size was asked for.
            wanted = graph.clone();
            graft_graph::migrate_document(&mut wanted, &*self.nodes);
        }
        let change = changes.clone();
        let (mut draft, filled) =
            tokio::task::spawn_blocking(move || me.models_of(&wanted, &change))
                .await
                .map_err(|e| other(e.to_string()))?;
        let mut plan = std::mem::take(&mut draft.plan);
        // Without a token a gated file comes last; whether there is one is only asked when it matters.
        let gated = plan.downloads.iter().any(|d| d.gated);
        if gated && !self.models.room().token && self.hf_token().await.is_some() {
            let room = Room {
                token: true,
                ..self.models.room()
            };
            self.set_room(room);
            return Box::pin(self.draft(src, changes)).await;
        }
        plan.title = self.title_of(src, &graph);
        plan.plugins = self.missing_packs(&graph);
        plan.python = self.python_of(&graph).await;
        plan.problems = self
            .problems_of(&graph, filled, dir.as_deref(), &plan, &draft.choices)
            .await?;
        plan.download_bytes = (plan
            .downloads
            .iter()
            .filter(|d| d.chosen)
            .map(|d| d.left_bytes))
        .sum::<u64>()
            + plan.python.as_ref().map_or(0, |p| p.bytes);
        self.measure(&mut plan);
        plan.blocked = self.blocked(&plan);
        plan.ready = plan.python.is_none()
            && plan.downloads.iter().all(|d| d.optional)
            && plan.unknown.is_empty()
            && plan.plugins.is_empty()
            && plan.problems.is_empty();
        plan.running = self.preparation_of(&graph.id);
        draft.plan = plan;
        Ok(draft)
    }

    /// The node type as installed, also for a workflow of another minor version.
    fn spec_of(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        graft_graph::resolve_spec(&*self.nodes, &*self.models, ty)
    }

    fn title_of(&self, src: &GraphSource, graph: &GraphDoc) -> String {
        if let GraphSource::Doc { doc } = src
            && let Some(entry) = crate::util::lock(&self.docs).docs.get(doc)
        {
            return entry.title();
        }
        graph.meta.title.clone()
    }

    fn input_at(
        &self,
        graph: &GraphDoc,
        scope: &Scope,
        node: &NodeId,
        port: &PortName,
    ) -> PrepareInput {
        let of = |n: &Node| {
            let spec = self.spec_of(&n.ty).map(|s| s.title.clone());
            n.title.clone().or(spec).unwrap_or_else(|| node.to_string())
        };
        let title = nodes_of(graph, scope)
            .and_then(|nodes| nodes.get(node))
            .map(of);
        PrepareInput {
            scope: scope.clone(),
            node: node.clone(),
            port: port.clone(),
            title: title.unwrap_or_else(|| node.to_string()),
        }
    }

    /// The models: every slot and every named file, also in subgraphs, in the rows of lists and in inputs nobody set.
    /// Also gives the graph back with everything filled in.
    pub(super) fn models_of(&self, graph: &GraphDoc, changes: &Changes) -> (Draft, GraphDoc) {
        let installed = self.models.list(&ModelQuery::default());
        let mut plan = PreparePlan::default();
        let mut rows = Rows {
            engine: self,
            changes,
            room: self.models.room(),
            folder: self.download_folder(),
            list: Vec::new(),
            choices: Vec::new(),
        };
        let reached = reached(graph);
        let used = |scope: &Scope, id: &NodeId| {
            let node = nodes_of(graph, scope).and_then(|nodes| nodes.get(id));
            let inside = match scope {
                Scope::Root => true,
                Scope::Subgraph(sub) => reached.contains(sub),
            };
            inside && node.is_some_and(|n| n.mode.is_active())
        };
        let mut filled = graph.clone();
        let unset = self.open_unset(&mut filled);
        let asked = filled.clone();
        let mut given = Vec::new();

        let cards = self.nodes.get().model_cards();
        let mut asked_for = self.asked_for(&asked, changes, &cards);
        for slot in self.models.fill_with_offers(&mut filled, &installed) {
            let OpenSlot {
                scope,
                to,
                want,
                fill,
            } = slot;
            let input = self.input_at(graph, &scope, &to.node, &to.port);
            let in_use = used(&scope, &to.node);
            // The user chose another size than the one that is here.
            let place = (scope.clone(), to.clone());
            let asked = asked_for.remove(&place);
            let chosen = asked.as_ref().map(|models| models[0].clone());
            let fill = match (fill, asked) {
                (Fill::Installed(_), Some(models)) => Fill::Declared {
                    models,
                    why: String::new(),
                },
                (fill, _) => fill,
            };
            match fill {
                Fill::Installed(m) => {
                    if unset.contains(&(scope, to.node, to.port)) {
                        given.push(give(&input, &m));
                    }
                    rows.add_companions(&m, &input, in_use);
                    plan.found.push(PrepareFound {
                        input,
                        name: m.name,
                    });
                }
                Fill::Declared { mut models, why } => {
                    self.add_sizes(&cards, &mut models);
                    let set = !unset.contains(&(scope, to.node, to.port));
                    rows.choose(
                        &input,
                        set.then_some(want.name.as_str()),
                        &want.kind,
                        &models,
                    );
                    // Installed already, though its own header did not say what it is.
                    let here = match &chosen {
                        Some(d) => self.models.installed(d),
                        None => models.iter().find_map(|d| self.models.installed(d)),
                    };
                    match here {
                        Some(e) => plan.found.push(PrepareFound {
                            input,
                            name: e.name,
                        }),
                        None => rows.add(&models, &why, &input, in_use),
                    }
                }
                Fill::Nothing if in_use => add_unknown(
                    &mut plan.unknown,
                    &want,
                    input,
                    |t| {
                        format!(
                            "{t}: choose {} yourself: no pack names a file for it.",
                            the_model(&want)
                        )
                    },
                    || names_here(&installed, &want),
                ),
                Fill::Nothing => {}
            }
        }

        // The files the workflow names.
        for (scope, nodes) in scopes(&asked) {
            for (id, node) in nodes {
                for (port, value) in &node.inputs {
                    let Input::Const { value } = value else {
                        continue;
                    };
                    let mut named = Vec::new();
                    graft_registry::for_each_ref(&mut value.clone(), &mut |_, m| {
                        if !origins::is_open(&m) {
                            named.push(m);
                        }
                    });
                    for m in named {
                        let input = self.input_at(graph, &scope, id, port);
                        let in_use = used(&scope, id);
                        if origins::state(&self.models, &m) != Some(origins::NeedState::Missing) {
                            rows.add_companions(&m, &input, in_use);
                        } else if let Some(e) = origins::find_renamed(&self.models, &m) {
                            plan.found.push(PrepareFound {
                                input,
                                name: e.name,
                            });
                        } else if let Some(d) = self.models.declared_for(&m) {
                            rows.choose(&input, Some(&m.name), &m.kind, std::slice::from_ref(&d));
                            match self.models.installed(&d) {
                                Some(e) => plan.found.push(PrepareFound {
                                    input,
                                    name: e.name,
                                }),
                                None => rows.add(&[d], "", &input, in_use),
                            }
                        } else if in_use {
                            add_unknown(
                                &mut plan.unknown,
                                &m,
                                input,
                                |t| unknown_file(t, &m),
                                || names_here(&installed, &m),
                            );
                        }
                    }
                }
            }
        }
        for row in &mut rows.list {
            let key = (row.plugin.clone(), row.model.clone());
            row.chosen = !row.optional && !changes.skip.contains(&key);
        }
        plan.downloads = rows.list;
        let draft = Draft {
            plan,
            choices: rows.choices,
            given,
            graph: graph.id.clone(),
        };
        (draft, filled)
    }

    /// The open inputs a model of `changes.instead` goes into, with what could fill them, that model first.
    fn asked_for(
        &self,
        graph: &GraphDoc,
        changes: &Changes,
        cards: &[(PluginName, ModelCard)],
    ) -> HashMap<(Scope, InPortRef), Vec<DeclaredEntry>> {
        let mut out = HashMap::new();
        if changes.instead.is_empty() {
            return out;
        }
        for slot in self.models.fill_with_offers(&mut graph.clone(), &[]) {
            let Fill::Declared { mut models, .. } = slot.fill else {
                continue;
            };
            self.add_sizes(cards, &mut models);
            let wanted = models
                .iter()
                .position(|d| changes.instead.contains(&key(d)));
            if let Some(at) = wanted {
                models[..=at].rotate_right(1);
                out.insert((slot.scope, slot.to), models);
            }
        }
        out
    }

    /// The other sizes of the first model by its card, when the input's own pattern names only one of them.
    fn add_sizes(&self, cards: &[(PluginName, ModelCard)], models: &mut Vec<DeclaredEntry>) {
        let picked = (models[0].plugin.to_string(), models[0].model.id.clone());
        let mut others = Vec::new();
        for (plugin, card) in cards {
            let is = |name: &String| card_model(plugin.as_str(), name) == (&picked.0, &picked.1);
            let mut versions = card.versions.iter();
            // A pair of files is in the same order in every size.
            let Some((of, at)) = versions.find_map(|v| Some((v, v.models.iter().position(is)?)))
            else {
                continue;
            };
            let sizes = card.versions.iter();
            let sizes = sizes.filter(|v| !v.by_hand && v.models.len() == of.models.len());
            others.extend(sizes.map(|v| card_model(plugin.as_str(), &v.models[at])));
        }
        if others.is_empty() {
            return;
        }
        for d in self.models.declared() {
            let key = (d.plugin.as_str(), d.model.id.as_str());
            if others.contains(&key) && !models.iter().any(|m| m.name == d.name) {
                models.push(d);
            }
        }
    }

    /// Gives model inputs a node cannot run without, and that hold nothing, an open reference of their kind; names them.
    fn open_unset(&self, graph: &mut GraphDoc) -> BTreeSet<(Scope, NodeId, PortName)> {
        let mut opened = BTreeSet::new();
        let mut open = |scope: Scope, nodes: &mut NodeMap| {
            for_each_node_mut(nodes, |id, node| {
                let Some(spec) = self.spec_of(&node.ty) else {
                    return;
                };
                for p in &spec.inputs {
                    let empty = match node.inputs.get(&p.name) {
                        None => true,
                        Some(Input::Const { value }) => value.is_null(),
                        Some(Input::Link { .. }) => false,
                    };
                    let kind = p.ty.concrete().and_then(|t| t.model_kind());
                    let (true, Some((kind, folder))) = (
                        empty && !p.optional && p.default.is_none() && !p.link_only,
                        kind,
                    ) else {
                        continue;
                    };
                    let text = |port: &PortName| match node.inputs.get(port) {
                        Some(Input::Const { value }) => value.as_str().map(str::to_owned),
                        _ => None,
                    };
                    let archs = p
                        .widget
                        .as_ref()
                        .map(|w| w.model_archs(text))
                        .unwrap_or_default();
                    let mut value = json!({"name": "*", "kind": kind, "folder": folder});
                    if let [arch] = &archs[..] {
                        value["arch"] = json!(arch);
                    }
                    node.inputs.insert(p.name.clone(), Input::Const { value });
                    opened.insert((scope.clone(), id.clone(), p.name.clone()));
                }
            });
        };
        open(Scope::Root, &mut graph.nodes);
        for (id, sub) in &mut graph.subgraphs {
            open(Scope::Subgraph(id.clone()), &mut sub.nodes);
        }
        opened
    }

    fn missing_packs(&self, graph: &GraphDoc) -> Vec<PreparePlugin> {
        let reg = self.nodes.get();
        let off = self.runtime.workers.envs.turned_off();
        let mut out = Vec::new();
        for name in used_plugins(graph) {
            let here = reg.plugins().any(|p| p.manifest.name.as_str() == name);
            let disabled = reg.disabled().iter().find(|d| d.name.as_str() == name);
            let off = off.iter().find(|(n, _)| *n == name).map(|(_, why)| why);
            let message = match (disabled, off, here) {
                (_, Some(why), _) => format!("The pack {name} is turned off: {why}."),
                (Some(d), _, false) => format!("The pack {name} is turned off: {}.", d.reason),
                (_, None, true) => continue,
                // Nobody can install it: its nodes say which Graft has them.
                (None, None, false) if graph.requires.part_of_graft(&name) => {
                    format!("{name} is a part of Graft that this one does not have.")
                }
                (None, None, false) => {
                    format!("The pack {name} is not installed. Plugins > Install adds it.")
                }
            };
            let message = message.replace("..", ".");
            out.push(PreparePlugin { name, message });
        }
        out
    }

    /// The Python environments of the graph's nodes that are not set up.
    async fn python_of(&self, graph: &GraphDoc) -> Option<PreparePython> {
        let envs = self.runtime.workers.envs.clone();
        let mut ids: Vec<EnvId> = Vec::new();
        for plugin in used_plugins(graph) {
            let Some(env) = envs.env_of(&plugin).and_then(|id| envs.info(&id)) else {
                continue;
            };
            let there = matches!(
                env.state,
                EnvState::Ready | EnvState::Syncing | EnvState::Disabled
            );
            if env.kind == WorkerKind::Python && !there && !ids.contains(&env.id) {
                ids.push(env.id);
            }
        }
        if ids.is_empty() {
            return None;
        }
        let (only, probe) = (ids.clone(), !self.network().offline);
        let notices = ids
            .iter()
            .filter_map(|id| envs.on_demand_question(id))
            .collect();
        let plan = self
            .handle
            .spawn(async move { envs.setup_plan(probe, Some(&only)).await });
        let plan = plan.await.unwrap_or_default();
        Some(PreparePython {
            envs: ids.into_iter().map(|id| id.0).collect(),
            bytes: plan.download_bytes,
            disk_bytes: plan.disk_needed,
            folder: plan.disk_path,
            free_bytes: plan.disk_free,
            notices,
        })
    }

    /// What is wrong besides the files that are listed: the checks of a run, with every file filled in.
    async fn problems_of(
        &self,
        graph: &GraphDoc,
        filled: GraphDoc,
        dir: Option<&Path>,
        plan: &PreparePlan,
        choices: &[Choice],
    ) -> Result<Vec<String>> {
        let session = self.new_session(filled.clone()).1.diagnostics;
        let source = Source {
            reads: self.reach(&filled.id, dir),
            graph: filled,
            dir: dir.map(PathBuf::from),
            migrated: Vec::new(),
        };
        let found = self.problems(source, session).await?;
        let listed = |d: &Diagnostic| {
            let at = |scope: &Scope, node: &NodeId, port: &PortName| {
                *scope == d.scope && Some(node) == d.node.as_ref() && Some(port) == d.port.as_ref()
            };
            let mut unknown = plan.unknown.iter().flat_map(|u| &u.inputs);
            choices.iter().any(|c| at(&c.scope, &c.node, &c.port))
                || unknown.any(|i| at(&i.scope, &i.node, &i.port))
        };
        let mut out: Vec<String> = Vec::new();
        for d in &found.0 {
            let stops = d.severity == Severity::Error || d.code == "file.missing";
            let said = d.code == "model.missing"
                || (d.code == "node.unknown" && !plan.plugins.is_empty())
                || listed(d);
            if !stops || said {
                continue;
            }
            let title = d.node.as_ref().map(|node| {
                let port = PortName::new("");
                self.input_at(graph, &d.scope, node, &port).title
            });
            let text = match title {
                // "choose a picture", for an input that is empty.
                Some(t) if d.code == "input.required" && d.port.is_some() => {
                    let port = d
                        .port_label
                        .clone()
                        .or(d.port.as_ref().map(ToString::to_string));
                    format!(
                        "{t}: nothing is chosen for {} yet.",
                        port.unwrap_or_default()
                    )
                }
                Some(t) if !d.message.contains(&t) => format!("{t}: {}", d.message),
                _ => d.message.clone(),
            };
            if !out.contains(&text) {
                out.push(text);
            }
        }
        Ok(out)
    }

    /// The disk the files go to, with what is spoken for already.
    pub(super) fn measure(&self, plan: &mut PreparePlan) {
        let room = self.download_room();
        let own = plan.downloads.iter().filter(|d| d.chosen);
        let own: Vec<(String, String)> = own.map(|d| (d.plugin.clone(), d.model.clone())).collect();
        plan.promised_bytes = self.promised(&own);
        plan.free_bytes = room.free;
        plan.keep_free = room.keep_free;
        plan.folder = room.folder;
    }

    /// Why nothing can be downloaded now.
    pub(super) fn blocked(&self, plan: &PreparePlan) -> Option<PrepareProblem> {
        if !plan.has_work() {
            return None;
        }
        let problem = |help, message| Some(PrepareProblem { help, message });
        if self.network().offline {
            return problem(
                PrepareHelp::Network,
                "Graft is set to work offline, so nothing can be downloaded. Preferences > Network turns that off.".into(),
            );
        }
        let chosen: Vec<&PrepareDownload> = plan.downloads.iter().filter(|d| d.chosen).collect();
        let left: u64 = chosen.iter().map(|d| d.left_bytes).sum();
        let python = plan.python.as_ref();
        // On one drive, as far as its free space tells.
        let shared = python.filter(|p| p.free_bytes.is_some() && p.free_bytes == plan.free_bytes);
        let take = left + plan.promised_bytes + shared.map_or(0, |p| p.disk_bytes);
        let need = take.saturating_add(plan.keep_free);
        if let Some(free) = plan.free_bytes
            && left > 0
            && free < need
        {
            return problem(
                PrepareHelp::DownloadFolder,
                format!(
                    "Not enough space: {}{} are needed in {}, Graft leaves {} free, and {} are free. Free some space, or choose another download folder in Preferences > Models.",
                    size_label(take),
                    match plan.promised_bytes {
                        0 => "",
                        _ => " (with the downloads that run now)",
                    },
                    plan.folder.display(),
                    size_label(plan.keep_free),
                    size_label(free)
                ),
            );
        }
        if let Some(p) = python
            && let Some(free) = p.free_bytes
            && free < p.disk_bytes
        {
            return problem(
                PrepareHelp::Setup,
                format!(
                    "Not enough space for Graft's Python parts: {} are needed in {}, and {} are free.",
                    size_label(p.disk_bytes),
                    p.folder.display(),
                    size_label(free)
                ),
            );
        }
        if python.is_none()
            && let Some(first) = chosen.first()
            && chosen.iter().all(|d| d.needs_token)
        {
            return Some(needs_token(&first.title, first.page.as_deref()));
        }
        None
    }
}

pub(super) fn needs_token(title: &str, page: Option<&str>) -> PrepareProblem {
    let page = page.unwrap_or("https://huggingface.co").to_owned();
    PrepareProblem {
        message: format!(
            "{title} needs a Hugging Face account: accept its terms at {page}, {GATED_HELP}"
        ),
        help: PrepareHelp::Token { page },
    }
}

/// "the sdxl lora", "the checkpoint (*vpred*)".
fn the_model(m: &ModelRef) -> String {
    let kind = words(m.kind.as_str());
    let arch = m
        .arch
        .as_ref()
        .map(|a| format!("{} ", words(a.as_str())))
        .unwrap_or_default();
    let name = if m.name == "*" {
        String::new()
    } else {
        format!(" ({})", m.name)
    };
    format!("the {arch}{kind}{name}")
}

fn give(input: &PrepareInput, m: &ModelRef) -> Given {
    Given {
        scope: input.scope.clone(),
        node: input.node.clone(),
        port: input.port.clone(),
        model: m.clone(),
    }
}

fn unknown_file(title: &str, m: &ModelRef) -> String {
    let from: Vec<String> = m.sources.iter().map(origins::label).collect();
    let from = match from.is_empty() {
        true => String::new(),
        false => format!(" The workflow says it comes from {}.", from.join(", ")),
    };
    format!(
        "{title}: {} is not on this PC, and no pack names a download for it.{from} Put it in a model folder, or choose another file on the node.",
        m.name
    )
}

/// Files on this PC that would fit, by name.
fn names_here(installed: &[ModelEntry], want: &ModelRef) -> Vec<String> {
    let fits = |e: &&ModelEntry| {
        e.detected.unsupported.is_none()
            && e.is_folder() == want.folder
            && e.roles().any(|r| {
                r.detected.kind == want.kind
                    && want.arch.as_ref().is_none_or(|a| r.fits(a) == Some(true))
            })
    };
    installed
        .iter()
        .filter(fits)
        .take(3)
        .map(|e| e.name.clone())
        .collect()
}

fn add_unknown(
    list: &mut Vec<PrepareUnknown>,
    m: &ModelRef,
    input: PrepareInput,
    message: impl Fn(&str) -> String,
    here: impl Fn() -> Vec<String>,
) {
    let same = |u: &&mut PrepareUnknown| {
        let (a, b) = (&u.model, m);
        (&a.name, &a.kind, &a.arch, &a.sha256) == (&b.name, &b.kind, &b.arch, &b.sha256)
            // A choice is made per input.
            && !origins::is_open(m)
    };
    if let Some(u) = list.iter_mut().find(same) {
        return u.inputs.push(input);
    }
    list.push(PrepareUnknown {
        message: message(&input.title),
        model: m.clone(),
        inputs: vec![input],
        here: here(),
    });
}
