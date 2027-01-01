//! A Run refused because a node the outputs need lacks an input (or has another error): one concise
//! line for the status bar ("Sampler: Latent is not connected"), a click on it pans to the node, the
//! offending socket pulses briefly, every diagnostic goes to the Log. Nodes that feed no output are
//! pruned by the compiler and never reach this.

use gpui_kit::*;
use graft_graph::{Diagnostic, Diagnostics, Scope, Severity};
use graft_types::{NodeId, PortName};
use std::collections::HashMap;
use std::time::Instant;

use super::model::{Side, Socket};
use super::project;
use super::runpaths;
use super::view::CanvasView;

/// The socket a refused Run points at: its node and input in a scope, and when it started pulsing.
#[derive(Clone, Debug)]
pub struct Pulse {
    scope: Scope,
    node: String,
    port: String,
    since: Instant,
}

/// What the status bar shows for a refused Run.
#[derive(Clone, Debug)]
pub struct RunBlock {
    /// "Sampler: Latent is not connected" (plus "(+2 more)" when there are more errors).
    pub text: SharedString,
    /// The engine path of the node (a click pans to it).
    pub path: String,
    /// Every error, one line each, for the Log.
    pub details: Vec<String>,
    /// What the status line offers beside the message: Download or Locate for a model that is not installed,
    /// Install for a node of a plugin that is not installed.
    pub action: Option<BlockAction>,
    /// The workflow and its revision when Run was refused: the line goes once either changes.
    pub stamp: (u64, graft_graph::Revision),
}

#[derive(Clone, Debug)]
pub enum BlockAction {
    /// The input holds a model that is not installed (the node path and the input).
    Model { node: String, port: String, download: Option<(String, String)> },
    Install,
    /// Graft's own nodes are missing.
    Repair,
}

type Place = (Scope, Option<NodeId>, Option<PortName>);

/// The models that are missing as the canvas says it, looked up once for all the lines that need them.
#[derive(Default)]
pub struct Here(std::cell::OnceCell<HashMap<Place, Diagnostic>>);

impl Here {
    /// From a validation that was made elsewhere.
    pub fn of(found: Diagnostics) -> Self {
        let missing = found.0.into_iter().filter(|d| d.code == "model.missing").rev();
        Self(std::cell::OnceCell::from(missing.map(|d| (place(&d), d)).collect::<HashMap<_, _>>()))
    }
}

fn place(d: &Diagnostic) -> Place {
    (d.scope.clone(), d.node.clone(), d.port.clone())
}

impl CanvasView {
    /// The engine refused a Run with these diagnostics: the status line for the first error that names
    /// a node, and the socket pulse when it names an input.
    pub fn run_blocked(&mut self, diagnostics: &Diagnostics, cx: &mut Context<Self>) -> Option<RunBlock> {
        let (block, socket) = self.block_of(diagnostics, &Here::default())?;
        if let Some((scope, node, port)) = socket {
            self.pulse = Some(Pulse { scope, node, port, since: Instant::now() });
            cx.notify();
        }
        Some(block)
    }

    /// What keeps the workflow on screen from running, and the socket it is about.
    pub fn block_of(&self, diagnostics: &Diagnostics, here: &Here) -> Option<(RunBlock, Option<(Scope, String, String)>)> {
        let errors: Vec<&Diagnostic> = diagnostics.0.iter().filter(|d| d.severity == Severity::Error).collect();
        let details: Vec<String> = errors.iter().map(|d| self.line_of(d, here).1).collect();
        // The first error that names a node leads (a click pans to it); else the first error of the graph.
        let first = *errors.iter().find(|d| d.node.is_some()).or(errors.first())?;
        let first = self.missing_here(first, here).unwrap_or(first);
        let (path, text) = self.line_of(first, here);
        let more = errors.len() - 1;
        let gone = first.code == "node.unknown" && self.parts_missing();
        let text = if gone { crate::repair::PARTS_MISSING.to_owned() } else if more > 0 { format!("{text} (+{more} more)") } else { text };
        let socket = first.node.as_ref().zip(first.port.as_ref()).map(|(node, port)| (first.scope.clone(), node.to_string(), port.to_string()));
        let action = self.block_action(first);
        Some((RunBlock { text: text.into(), path, details, action, stamp: (self.editor.uid(), self.editor.revision()) }, socket))
    }

    /// Graft's own nodes are not here: every node of them is unknown, and that is one fault.
    fn parts_missing(&self) -> bool {
        self.engine.as_ref().is_some_and(|e| crate::bridge::missing_packs(e).is_some())
    }

    /// The canvas's own validation of the workflow on screen, to be made off the UI thread for [`Here::of`].
    pub fn validation(&self) -> impl FnOnce() -> Diagnostics + Send + use<> {
        self.editor.with(|s| s.validation())
    }

    /// A Run refused for the workflow as a whole, before the engine was asked.
    pub fn block_whole(&self, title: &str, what: &str) -> RunBlock {
        RunBlock { text: format!("{title}: {what}").into(), path: String::new(), details: Vec::new(), action: None, stamp: (self.editor.uid(), self.editor.revision()) }
    }

    /// A missing model as the canvas says it: the engine's own line has no model to download and names the
    /// command line.
    fn missing_here<'a>(&self, d: &Diagnostic, here: &'a Here) -> Option<&'a Diagnostic> {
        if d.code != "model.missing" {
            return None;
        }
        let look = || Here::of(self.editor.with(|s| s.validate())).0.into_inner().unwrap_or_default();
        here.0.get_or_init(look).get(&place(d))
    }

    /// One diagnostic as the user reads it: "Sampler: Latent is not connected", with node titles and port
    /// labels in place of ids (in the message too), and the engine path of its node (empty for the graph).
    pub fn diagnostic_line(&self, d: &Diagnostic) -> (String, String) {
        self.line_of(d, &Here::default())
    }

    fn line_of(&self, d: &Diagnostic, here: &Here) -> (String, String) {
        let doc = self.editor.doc();
        let titles = |w: &str| project::node_title(&self.editor, &doc, &d.scope, w);
        let Some(node) = d.node.as_ref() else { return (String::new(), crate::display::message(&d.message, &[], &titles)) };
        let prefix = runpaths::scope_prefixes(&doc, &d.scope).into_iter().next().unwrap_or_default();
        let path = if prefix.is_empty() { node.to_string() } else { format!("{prefix}/{node}") };
        let title = runpaths::title_of(&doc, self.editor.catalog(), &path).unwrap_or_else(|| node.to_string());
        if d.code == "node.unknown" && project::of_graft(&doc, d) {
            // "graft.utils@1.0/TextWeaver"
            let (plugin, name) = title.split_once('/').unwrap_or(("", &title));
            let plugin = plugin.split('@').next().unwrap_or_default();
            let text = match doc.requires.other_graft(plugin) {
                Some(version) => format!("{name}: Needs Graft {version}"),
                None => format!("{name}: Not in this Graft"),
            };
            return (path, text);
        }
        let missing = (d.code == project::MISSING_CODE).then(|| d.port.as_ref().and_then(|p| project::missing_message(&self.editor, &doc, &d.scope, node, p.as_str()))).flatten();
        let ports = self.port_names(&d.scope, node);
        let model = (d.code == "model.missing").then(|| crate::display::missing_model(&self.missing_here(d, here).unwrap_or(d).message));
        let message = missing.or(model).unwrap_or_else(|| crate::display::message(&d.message, &ports, &titles));
        // A node whose type is unknown goes by its type, which the message names already.
        let named = message.starts_with(&title) || (d.code == "node.unknown" && message.contains(&title));
        let text = if named { message } else { format!("{title}: {message}") };
        (path, text)
    }

    /// The refused Run still describes the workflow on screen: same tab, no edit since.
    pub fn block_current(&self, block: &RunBlock) -> bool {
        block.stamp == (self.editor.uid(), self.editor.revision())
    }

    /// The action that fixes the first error, when it is a missing model or a missing plugin's node.
    fn block_action(&self, first: &Diagnostic) -> Option<BlockAction> {
        match first.code.as_str() {
            "node.unknown" if self.parts_missing() => Some(BlockAction::Repair),
            // A node of Graft that this one does not have: nothing installs it.
            "node.unknown" if project::of_graft(&self.editor.doc(), first) => None,
            "node.unknown" => Some(BlockAction::Install),
            "model.missing" => {
                let node = first.node.as_ref()?.to_string();
                let port = first.port.as_ref()?.to_string();
                let download = first.download.as_ref().map(|d| (d.plugin.to_string(), d.model.to_string()));
                Some(BlockAction::Model { node, port, download })
            }
            _ => None,
        }
    }

    /// Locate from the status line: the model picker for the input of the blocked node.
    pub fn locate_blocked(&mut self, node: &str, port: &str, cx: &mut Context<Self>) {
        let target = super::events::InputTarget { node: node.to_owned().into(), port: port.to_owned().into() };
        if let Some(key) = self.key_of(&target) {
            self.request_model(key, cx);
        }
    }

    /// The status line was clicked: pan to the node and pulse its socket again.
    pub fn show_blocked(&mut self, path: &str, cx: &mut Context<Self>) {
        self.reveal_node(path, cx);
        if let Some(p) = self.pulse.as_mut() {
            p.since = Instant::now();
        }
        cx.notify();
    }

    /// The socket pulsing now and how far its pulse has gone (0 to 1), when it is in the scope on screen.
    pub(super) fn socket_pulse(&self) -> Option<(Socket, f32)> {
        let p = self.pulse.as_ref().filter(|p| &p.scope == self.editor.scope())?;
        let t = p.since.elapsed().as_secs_f32() / graft_tokens::activity::MISSING_PULSE.as_secs_f32();
        if t >= 1.0 {
            return None;
        }
        let graph = self.shared.graph.borrow();
        let ix = graph.find(&p.node)?;
        let index = graph.nodes[ix as usize].inputs.iter().position(|r| r.port.name.as_ref() == p.port)?;
        Some((Socket { node: ix, side: Side::Input, index: index as u16 }, t))
    }

    /// Port ids and labels of a node, for messages that name a port.
    fn port_names(&self, scope: &Scope, id: &graft_types::NodeId) -> Vec<(String, Option<String>)> {
        let doc = self.editor.doc();
        let spec = doc.scope_nodes(scope).and_then(|nodes| nodes.get(id)).and_then(|n| self.editor.instance_spec(&doc, n));
        spec.map(|s| s.inputs.iter().map(|p| (p.name.to_string(), p.label.clone())).chain(s.outputs.iter().map(|p| (p.name.to_string(), p.label.clone()))).collect()).unwrap_or_default()
    }
}
