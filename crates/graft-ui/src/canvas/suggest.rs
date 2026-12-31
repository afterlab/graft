//! What Add Node offers before anything is typed: the nodes the shipped templates wire to the socket a wire was
//! dragged from, and without a wire or a history of one's own, the nodes most workflows are made of.

use std::collections::HashMap;
use std::sync::OnceLock;

use graft_graph::Scope;

use crate::editor::Entry;

/// How many are suggested.
const MOST: usize = 6;
/// The nodes most workflows are made of, by id; "TextEncode" stands for the text encoder templates use most.
const COMMON: [&str; 6] = ["LoadCheckpoint", "TextEncode", "Sampler", "VAEDecode", "SaveImage", "LoadImage"];

/// (node type, port) to the node types at the other end of its links, and how often.
type Ends = HashMap<(String, String), HashMap<String, usize>>;

/// A node type without its version: a template made with an older one still tells what a node is wired to.
fn plain(ty: &str) -> String {
    match (ty.split_once('@'), ty.split_once('/')) {
        (Some((pack, _)), Some((_, id))) => format!("{pack}/{id}"),
        _ => ty.to_owned(),
    }
}

/// What the shipped templates do.
#[derive(Default)]
pub struct Habits {
    /// From an output to what reads it.
    out: Ends,
    /// From an input to what feeds it.
    into: Ends,
    /// How often a node type is used.
    pub uses: HashMap<String, usize>,
}

impl Habits {
    pub fn of_templates() -> &'static Habits {
        static HABITS: OnceLock<Habits> = OnceLock::new();
        HABITS.get_or_init(|| {
            let mut habits = Habits::default();
            for template in graft_core::templates::templates() {
                habits.learn(&template.graph);
            }
            habits
        })
    }

    fn learn(&mut self, doc: &graft_graph::GraphDoc) {
        let scopes = std::iter::once(Scope::Root).chain(doc.subgraphs.keys().map(|s| Scope::Subgraph(s.clone())));
        for scope in scopes {
            let Some(nodes) = doc.scope_nodes(&scope) else { continue };
            for node in nodes.values() {
                *self.uses.entry(plain(&node.ty.to_string())).or_default() += 1;
            }
            for (to, from) in doc.links(&scope) {
                let (Some(a), Some(b)) = (nodes.get(&from.node), nodes.get(&to.node)) else { continue };
                let (a, b) = (plain(&a.ty.to_string()), plain(&b.ty.to_string()));
                *self.out.entry((a.clone(), from.port.as_str().to_owned())).or_default().entry(b.clone()).or_default() += 1;
                *self.into.entry((b, to.port.base().to_owned())).or_default().entry(a).or_default() += 1;
            }
        }
    }

    /// Up to six of `fits` (catalog indices) for a wire from port `port` of a node of type `from` (`backwards`:
    /// from an input): those templates connect there most, then those used lately, then those used most at all.
    pub fn suggested(&self, at: Option<(&str, &str)>, backwards: bool, fits: &[usize], entries: &[Entry], recents: &[String]) -> Vec<usize> {
        let ends = if backwards { &self.into } else { &self.out };
        let linked = at.and_then(|(ty, port)| ends.get(&(plain(ty), port.to_owned())));
        let mut ranked: Vec<((usize, usize, usize), usize)> = fits
            .iter()
            .map(|&i| {
                let ty = entries[i].ty.to_string();
                let lately = recents.iter().position(|r| *r == ty).map_or(0, |at| recents.len() - at);
                let name = plain(&ty);
                let links = linked.and_then(|l| l.get(&name)).copied().unwrap_or(0);
                ((links, lately, self.uses.get(&name).copied().unwrap_or(0)), i)
            })
            .filter(|(score, _)| *score != (0, 0, 0))
            .collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| entries[a.1].spec.title.cmp(&entries[b.1].spec.title)));
        ranked.into_iter().take(MOST).map(|(_, i)| i).collect()
    }

    /// The common nodes that are installed, in the order a picture is made.
    pub fn common(&self, entries: &[Entry]) -> Vec<usize> {
        let used = |i: &usize| self.uses.get(&plain(&entries[*i].ty.to_string())).copied().unwrap_or(0);
        COMMON
            .iter()
            .filter_map(|&want| match want {
                "TextEncode" => (0..entries.len()).filter(|&i| entries[i].spec.id.starts_with(want)).max_by_key(used),
                _ => (0..entries.len()).find(|&i| entries[i].spec.id == want),
            })
            .collect()
    }
}
