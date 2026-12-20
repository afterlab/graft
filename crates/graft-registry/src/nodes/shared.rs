//! A registry that can be replaced while the engine runs ("Reload Plugins"). Everything long-lived
//! (the runtime, open documents) holds this handle; each call reads the current registry.

use super::NodeRegistry;
use graft_types::{
    ArchId, ArchSampling, LatentSpec, ModelKind, NodeSpec, NodeTypeRef, PluginName,
    SubgraphNodeSpec,
};
use std::sync::{Arc, RwLock};

#[derive(Debug)]
pub struct SharedRegistry {
    current: RwLock<Arc<NodeRegistry>>,
}

impl SharedRegistry {
    pub fn new(registry: NodeRegistry) -> Self {
        Self {
            current: RwLock::new(Arc::new(registry)),
        }
    }

    /// The registry as it is now. A caller that needs a consistent view across several lookups
    /// keeps this snapshot instead of asking again.
    pub fn get(&self) -> Arc<NodeRegistry> {
        self.current
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Installs a new registry and returns the one it replaced.
    pub fn replace(&self, registry: NodeRegistry) -> Arc<NodeRegistry> {
        std::mem::replace(
            &mut *self.current.write().unwrap_or_else(|e| e.into_inner()),
            Arc::new(registry),
        )
    }

    /// Replaces the registry by what `change` makes of it, in one step.
    pub fn update(&self, change: impl FnOnce(&NodeRegistry) -> NodeRegistry) {
        let mut current = self.current.write().unwrap_or_else(|e| e.into_inner());
        *current = Arc::new(change(&current));
    }
}

impl graft_graph::SpecSource for SharedRegistry {
    fn spec(&self, ty: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        graft_graph::SpecSource::spec(&*self.get(), ty)
    }
    fn arch_parent(&self, arch: &ArchId) -> Option<ArchId> {
        graft_graph::SpecSource::arch_parent(&*self.get(), arch)
    }
    fn latent(&self, arch: &ArchId) -> Option<LatentSpec> {
        graft_graph::SpecSource::latent(&*self.get(), arch)
    }
    fn sampling(&self, arch: &ArchId) -> Option<ArchSampling> {
        graft_graph::SpecSource::sampling(&*self.get(), arch)
    }
    fn versions(&self, plugin: &PluginName, name: &str) -> Vec<Arc<NodeSpec>> {
        graft_graph::SpecSource::versions(&*self.get(), plugin, name)
    }
    fn subgraph_versions(&self, plugin: &PluginName, name: &str) -> Vec<SubgraphNodeSpec> {
        graft_graph::SpecSource::subgraph_versions(&*self.get(), plugin, name)
    }
    fn renamed(&self, plugin: &PluginName, name: &str) -> Option<String> {
        graft_graph::SpecSource::renamed(&*self.get(), plugin, name)
    }
    fn loaders(&self, kind: &ModelKind) -> Vec<(PluginName, Arc<NodeSpec>)> {
        graft_graph::SpecSource::loaders(&*self.get(), kind)
    }
    fn subgraph_node(&self, ty: &NodeTypeRef) -> Option<Arc<graft_graph::GraphDoc>> {
        graft_graph::SpecSource::subgraph_node(&*self.get(), ty)
    }
}
