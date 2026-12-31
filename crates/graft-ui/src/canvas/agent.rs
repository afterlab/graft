//! The agent-edit highlight: nodes an agent (an MCP client or the CLI) just added or changed in
//! this workflow glow in the agent colour for a moment and then fade, so the person sees what the
//! agent touched. Edits arrive as `DocChanged` events of the engine document the tab is.

use graft_graph::{ChangeSet, Origin, Scope};
use graft_tokens::activity as act;
use graft_types::NodeId;
use std::collections::HashMap;
use std::time::Instant;

/// Whether an edit came from outside the app's own window: an MCP client or the command line.
pub fn is_agent(origin: &Origin) -> bool {
    matches!(origin, Origin::Mcp { .. } | Origin::Cli)
}

/// Graft's own assistant, in its panel.
pub fn is_the_assistant(origin: &Origin) -> bool {
    matches!(origin, Origin::Mcp { client } if client == graft_core::ASSISTANT)
}

/// The nodes an edit added, changed an input of, or (re)linked.
pub fn touched(changes: &ChangeSet) -> impl Iterator<Item = (Scope, NodeId)> + '_ {
    let added = changes.nodes_added.iter().cloned();
    let inputs = changes.inputs_changed.iter().map(|(s, p)| (s.clone(), p.node.clone()));
    let links = changes.links_added.iter().chain(&changes.links_removed).map(|(s, to, _)| (s.clone(), to.node.clone()));
    added.chain(inputs).chain(links)
}

#[derive(Default)]
pub struct AgentMarks {
    marks: HashMap<(Scope, NodeId), Instant>,
}

impl AgentMarks {
    /// Marks the nodes an edit added, changed an input of, or (re)linked.
    pub fn mark(&mut self, changes: &ChangeSet) {
        let now = Instant::now();
        for key in touched(changes) {
            self.marks.insert(key, now);
        }
        self.marks.retain(|_, at| at.elapsed() < act::AGENT_HOLD + act::AGENT_FADE);
    }

    /// 1 while a mark is fresh, then fading to 0; none once it is gone. `still`: it stays fresh until it goes.
    pub fn strength(&self, scope: &Scope, id: &str, still: bool) -> Option<f32> {
        let at = self.marks.get(&(scope.clone(), NodeId::new(id)))?;
        let age = at.elapsed();
        if still {
            (age < act::AGENT_HOLD + act::AGENT_FADE).then_some(1.0)
        } else if age < act::AGENT_HOLD {
            Some(1.0)
        } else {
            let fade = (age - act::AGENT_HOLD).as_secs_f32() / act::AGENT_FADE.as_secs_f32();
            (fade < 1.0).then_some(1.0 - fade)
        }
    }

    /// When a mark looks different next (past: it is fading now).
    pub fn changes_at(&self, scope: &Scope, id: &str, still: bool) -> Option<Instant> {
        let at = self.marks.get(&(scope.clone(), NodeId::new(id)))?;
        Some(*at + act::AGENT_HOLD + if still { act::AGENT_FADE } else { std::time::Duration::ZERO })
    }
}
