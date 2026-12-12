//! What the canvas remembers of runs, per node: the last state, how often the node ran or came
//! from the cache, and its timings. The hover card reads it; the engine events feed it.

use leaxer_engine::{NodeRunState, RunEvent};
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct NodeRun {
    pub state: Option<NodeRunState>,
    /// Times the node executed (a finished run) and times it was served from the cache.
    pub runs: u32,
    pub cache_hits: u32,
    pub last_ms: Option<u64>,
    pub total_ms: u64,
}

#[derive(Debug, Default)]
pub struct RunLog {
    nodes: HashMap<String, NodeRun>,
}

impl RunLog {
    pub fn get(&self, node: &str) -> Option<&NodeRun> {
        self.nodes.get(node)
    }

    pub fn apply(&mut self, event: &RunEvent) {
        match event {
            RunEvent::NodeState { node, state, .. } => {
                let run = self.nodes.entry(node.clone()).or_default();
                match state {
                    NodeRunState::Cached => run.cache_hits += 1,
                    NodeRunState::Done { ms } => {
                        run.runs += 1;
                        run.last_ms = Some(*ms);
                        run.total_ms += ms;
                    }
                    _ => {}
                }
                run.state = Some(state.clone());
            }
            RunEvent::NodeProgress { node, step, total, activity, .. } => {
                self.nodes.entry(node.clone()).or_default().state = Some(NodeRunState::Running { step: *step, total: *total, activity: activity.clone() });
            }
            _ => {}
        }
    }
}

/// A duration as short text ("84 ms", "1.4 s", "2 min 5 s").
pub fn duration_text(ms: u64) -> String {
    match ms {
        0..=999 => format!("{ms} ms"),
        1000..=59_999 => format!("{:.1} s", ms as f64 / 1000.0),
        _ => format!("{} min {} s", ms / 60_000, ms % 60_000 / 1000),
    }
}
