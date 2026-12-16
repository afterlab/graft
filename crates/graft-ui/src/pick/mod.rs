//! Pick (lane WFL, package PK): the UI side of the `graft.std` Pick node. The engine stops the run at Pick and
//! writes its candidates as preview files, which its card shows like any output node's. The node's context
//! menu then lists the candidates under "Pick and Run": choosing one sets the node's `pick` input to its number
//! and runs the graph again, so everything before Pick comes from the run cache. Several candidates are typed
//! into the `pick` input (`2, 5`); "Clear Pick" empties it so the next run stops at Pick again.

use gpui_kit::*;
use graft_engine::OutputRecord;
use graft_graph::{EditOp, Scope, Transaction};
use graft_types::{InPortRef, NodeId, NodeTypeRef, PortName};

use crate::mounts::Section;

/// The input that holds the picked candidate numbers.
pub const INPUT: &str = "pick";
/// The output whose files are the candidates.
const CANDIDATES: &str = "candidates";

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

/// Whether a node type is the Pick node.
pub fn is_pick(ty: &NodeTypeRef) -> bool {
    matches!(ty, NodeTypeRef::Plugin { plugin, name, .. } if plugin.as_str() == "graft.std" && name == "Pick")
}

/// How many candidates a Pick node's last run showed (its `candidates` files).
pub fn candidates(records: &[OutputRecord]) -> u32 {
    records.iter().filter(|r| r.port == CANDIDATES).count() as u32
}

/// The place (0 = the first) of the candidate a Pick node's card shows large: the first number of its `pick` value
/// (`3`, `2, 5`, `1-3`) when there is such a candidate. `None`: nothing picked.
pub fn shown(pick: &str, count: usize) -> Option<usize> {
    let digits = pick
        .trim_start()
        .split(|c: char| !c.is_ascii_digit())
        .next()?;
    let n: usize = digits.parse().ok()?;
    (1..=count).contains(&n).then(|| n - 1)
}

/// The menu label of candidate `n` (1 = the first); 0 is "Clear Pick".
pub fn label(n: u32) -> String {
    if n == 0 {
        "Clear Pick".to_owned()
    } else {
        format!("Candidate {n}")
    }
}

/// The edit that sets node `node`'s pick to candidate `n` (0: no pick, the next run stops at Pick).
pub fn set(scope: Scope, node: &str, n: u32) -> Transaction {
    let value = if n == 0 { String::new() } else { n.to_string() };
    Transaction {
        ops: vec![EditOp::SetInput {
            scope,
            to: InPortRef {
                node: NodeId::new(node),
                port: PortName::new(INPUT),
            },
            value: serde_json::json!(value),
        }],
        label: Some(if n == 0 {
            "Clear Pick".to_owned()
        } else {
            format!("Pick candidate {n}")
        }),
        coalesce: None,
    }
}

#[cfg(test)]
mod tests {
    // By name: gpui's own `test` attribute comes with a glob import.
    use super::shown;

    #[test]
    fn the_first_picked_candidate_is_shown() {
        assert_eq!(shown("2", 4), Some(1));
        assert_eq!(shown(" 3, 1", 4), Some(2));
        assert_eq!(shown("2-4", 4), Some(1));
        assert_eq!(shown("", 4), None);
        assert_eq!(shown("5", 4), None);
        assert_eq!(shown("0", 4), None);
    }
}
