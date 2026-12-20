//! The node catalog the editor types against: the built-in Rust plugins (`graft.std`,
//! `graft.flow`), the plugin folders, and extra manifests (development catalogs, the canvas
//! fixture) for node types that no folder declares. A node type the registry knows always wins
//! over the same type in an extra manifest.

use graft_graph::{GraphDoc, ModelStatus, ModelTypes, SpecSource};
use graft_registry::NodeRegistry;
use graft_types::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// One addable node type: the newest version of each.
#[derive(Clone, Debug)]
pub struct Entry {
    pub ty: NodeTypeRef,
    pub spec: Arc<NodeSpec>,
}

pub struct Catalog {
    registry: Arc<NodeRegistry>,
    /// The plugins' subgraph nodes (FaceDetailer), typed from their documents' interfaces.
    subgraphs: Vec<(PluginName, Arc<NodeSpec>)>,
    /// Node types from extra manifests that the registry does not have.
    extra: Vec<(PluginName, Arc<NodeSpec>)>,
    /// Architecture parents declared by extra manifests.
    extra_archs: BTreeMap<ArchId, ArchId>,
    /// The Sampler settings extra manifests declare for their architectures (`ArchSpec::sampling`).
    extra_sampling: BTreeMap<ArchId, ArchSampling>,
    entries: Vec<Entry>,
}

/// Manifests are small; anything larger is refused rather than read.
const MAX_MANIFEST_BYTES: u64 = 16 << 20;

impl Catalog {
    /// Reads one plugin manifest (`graft-plugin.json` or a development catalog).
    pub fn read_manifest(path: &Path) -> Result<PluginManifest, String> {
        let text = read_bounded(path, MAX_MANIFEST_BYTES, "a manifest")?;
        serde_json::from_str(&text)
            .map_err(|e| format!("{}: not a plugin manifest: {e}", path.display()))
    }

    /// The built-in plugins and every plugin under `plugins`, then `extra` for what they lack.
    pub fn load(extra: Vec<PluginManifest>, plugins: &[PathBuf]) -> Result<Self, String> {
        let builtin = vec![graft_std::std_manifest(), graft_std::flow_manifest()];
        let registry =
            NodeRegistry::load(builtin, plugins).map_err(|e| format!("node catalog: {e}"))?;
        Ok(Self::over(Arc::new(registry), extra))
    }

    /// The catalog of an editor: with an engine, the engine's own registry (what it can run; a plugin
    /// change replaces it through [`Catalog::with_registry`]), else the built-in plugins and the plugin
    /// folders. A folder that cannot be read leaves the built-in catalog and a problem to report.
    pub fn open(
        extra: Vec<PluginManifest>,
        plugins: &[PathBuf],
        engine: Option<&Arc<graft_core::LocalEngine>>,
    ) -> (Self, Option<String>) {
        if let Some(engine) = engine {
            return (Self::over(engine.registry(), extra), None);
        }
        match Self::load(extra, plugins) {
            Ok(catalog) => (catalog, None),
            Err(e) => (
                Self::load(Vec::new(), &[]).expect("the built-in catalog loads"),
                Some(e),
            ),
        }
    }

    /// The catalog over a registry that exists already (the engine's, so the editor offers what the
    /// engine can run) and `extra` for the node types it lacks.
    pub fn over(registry: Arc<NodeRegistry>, extra: Vec<PluginManifest>) -> Self {
        let mut specs: Vec<(PluginName, Arc<NodeSpec>)> = Vec::new();
        let mut extra_archs = BTreeMap::new();
        let mut extra_sampling = BTreeMap::new();
        for m in extra {
            for a in &m.archs {
                if let Some(p) = &a.parent {
                    extra_archs.insert(a.id.clone(), p.clone());
                }
                if let Some(s) = &a.sampling {
                    extra_sampling.insert(a.id.clone(), s.clone());
                }
            }
            for spec in m.nodes {
                let known = !registry.versions(&m.name, &spec.id).is_empty()
                    || specs
                        .iter()
                        .any(|(p, s)| *p == m.name && s.id == spec.id && s.version == spec.version);
                if !known {
                    specs.push((m.name.clone(), Arc::new(ordered_bounds(spec))));
                }
            }
        }
        Self::build(registry, specs, extra_archs, extra_sampling)
    }

    fn build(
        registry: Arc<NodeRegistry>,
        extra: Vec<(PluginName, Arc<NodeSpec>)>,
        extra_archs: BTreeMap<ArchId, ArchId>,
        extra_sampling: BTreeMap<ArchId, ArchSampling>,
    ) -> Self {
        let subgraphs = registry.subgraph_specs(&NoModels);
        let mut catalog = Self {
            registry,
            subgraphs,
            extra,
            extra_archs,
            extra_sampling,
            entries: Vec::new(),
        };
        catalog.entries = catalog.collect_entries();
        catalog
    }

    /// The same catalog over `registry` (the engine's, after plugins were installed, updated or
    /// removed); the extra manifests still stand in for what it lacks.
    pub fn with_registry(&self, registry: Arc<NodeRegistry>) -> Self {
        let extra = self
            .extra
            .iter()
            .filter(|(p, s)| registry.versions(p, &s.id).is_empty())
            .cloned()
            .collect();
        Self::build(
            registry,
            extra,
            self.extra_archs.clone(),
            self.extra_sampling.clone(),
        )
    }

    fn collect_entries(&self) -> Vec<Entry> {
        let entry = |plugin: &PluginName, spec: &Arc<NodeSpec>| Entry {
            ty: NodeTypeRef::Plugin {
                plugin: plugin.clone(),
                version: spec.version,
                name: spec.id.clone(),
            },
            spec: spec.clone(),
        };
        let mut newest: BTreeMap<(PluginName, String), Entry> = BTreeMap::new();
        // A plugin's subgraph nodes (FaceDetailer) sit in the tree beside the nodes of its manifest.
        let all = self
            .registry
            .latest_nodes()
            .map(|(p, s)| (p.clone(), s.clone()))
            .chain(self.subgraphs.iter().cloned())
            .chain(self.extra.iter().cloned());
        for (plugin, spec) in all {
            if spec.deprecated.is_some() {
                continue;
            }
            let key = (plugin.clone(), spec.id.clone());
            if newest
                .get(&key)
                .is_none_or(|e| e.spec.version < spec.version)
            {
                newest.insert(key, entry(&plugin, &spec));
            }
        }
        let mut out: Vec<Entry> = newest.into_values().collect();
        out.sort_by(|a, b| a.spec.title.cmp(&b.spec.title));
        out
    }

    /// Every addable node type (newest version), by title.
    /// The registry the catalog types against (plugin folders, for help pages).
    pub fn registry(&self) -> &Arc<NodeRegistry> {
        &self.registry
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Same major, the highest installed minor at or above the requested one; a plugin's subgraph node
    /// (FaceDetailer) resolves to the spec its document's interface implies, as in the catalog.
    pub fn resolve(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        let NodeTypeRef::Plugin {
            plugin,
            version,
            name,
        } = ty
        else {
            return None;
        };
        let fits = |s: &Arc<NodeSpec>| {
            s.version.major == version.major && s.version.minor >= version.minor
        };
        let subgraphs = self
            .subgraphs
            .iter()
            .filter(|(p, s)| p == plugin && s.id == *name)
            .map(|(_, s)| s.clone());
        SpecSource::versions(self, plugin, name)
            .into_iter()
            .filter(fits)
            .max_by_key(|s| s.version.minor)
            .or_else(|| subgraphs.filter(fits).max_by_key(|s| s.version.minor))
    }
}

/// Subgraph node specs are typed from their document's interface; none of their ports reads a model file.
struct NoModels;

impl ModelTypes for NoModels {
    fn arch_of(&self, _: &ModelRef) -> Option<ArchId> {
        None
    }
}

impl SpecSource for Catalog {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        self.registry.spec(ty).or_else(|| {
            let NodeTypeRef::Plugin {
                plugin,
                version,
                name,
            } = ty
            else {
                return None;
            };
            self.extra
                .iter()
                .find(|(p, s)| p == plugin && s.id == *name && s.version == *version)
                .map(|(_, s)| s.clone())
        })
    }

    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId> {
        self.registry
            .arch_parent(arch)
            .or_else(|| self.extra_archs.get(arch).cloned())
            .or_else(|| arch.parent())
    }

    fn latent(&self, arch: &ArchId) -> Option<LatentSpec> {
        self.registry.latent(arch)
    }

    fn sampling(&self, arch: &ArchId) -> Option<ArchSampling> {
        self.registry.sampling(arch).or_else(|| {
            // An id has at most a few dotted parts, so the chain of parents is short.
            let mut at = Some(arch.clone());
            for _ in 0..8 {
                let id = at?;
                if let Some(s) = self.extra_sampling.get(&id) {
                    return Some(s.clone());
                }
                at = self.arch_parent(&id);
            }
            None
        })
    }

    fn versions(&self, plugin: &PluginName, name: &str) -> Vec<Arc<NodeSpec>> {
        let real = SpecSource::versions(&*self.registry, plugin, name);
        if !real.is_empty() {
            return real;
        }
        let mut found: Vec<Arc<NodeSpec>> = self
            .extra
            .iter()
            .filter(|(p, s)| p == plugin && s.id == name)
            .map(|(_, s)| s.clone())
            .collect();
        found.sort_by_key(|s| s.version);
        found
    }

    fn subgraph_versions(&self, plugin: &PluginName, name: &str) -> Vec<SubgraphNodeSpec> {
        self.registry.subgraph_versions(plugin, name)
    }
    fn renamed(&self, plugin: &PluginName, name: &str) -> Option<String> {
        self.registry.renamed(plugin, name)
    }
    fn loaders(&self, kind: &ModelKind) -> Vec<(PluginName, Arc<NodeSpec>)> {
        self.registry.loaders(kind)
    }
    fn subgraph_node(&self, ty: &NodeTypeRef) -> Option<Arc<GraphDoc>> {
        self.registry.subgraph_node(ty)
    }
}

/// Reads a text file of at most `max` bytes; a larger one is refused rather than read.
pub fn read_bounded(path: &Path, max: u64, what: &str) -> Result<String, String> {
    let shown = path.display();
    let len = std::fs::metadata(path)
        .map_err(|e| format!("{shown}: {e}"))?
        .len();
    if len > max {
        return Err(format!("{shown}: {len} bytes is more than {what} may be"));
    }
    std::fs::read_to_string(path).map_err(|e| format!("{shown}: {e}"))
}

/// A port whose maximum is below its minimum is pinned to its minimum (the canvas's bounds rule),
/// so the validator never sees an unordered range from a development manifest.
fn ordered_bounds(mut spec: NodeSpec) -> NodeSpec {
    for c in spec.inputs.iter_mut().map(|p| &mut p.constraints) {
        if let (Some(lo), Some(hi)) = (c.min, c.max)
            && hi < lo
        {
            c.max = Some(lo);
        }
    }
    spec
}

/// The model view of a document's own session: a model reference types by the architecture the
/// document caches in it.
pub struct DocModels;

impl ModelTypes for DocModels {
    fn arch_of(&self, model: &ModelRef) -> Option<ArchId> {
        model.arch.clone()
    }

    fn status(&self, _: &ModelRef) -> ModelStatus {
        ModelStatus::Present
    }
}
