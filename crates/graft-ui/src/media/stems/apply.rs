//! "Apply" of a stems view: the mix written into the graph as one transaction. Each heard stem whose
//! gain is not 0 dB goes through a `Gain` node; the stems (or their gains) are collected by a
//! `MakeList` into the `audios` input of a new `MixList`. Muted stems are simply not wired.

use std::collections::BTreeMap;

use graft_graph::{EditOp, GraphDoc, Input, Scope};
use graft_types::{InPortRef, NodeId, NodeTypeRef, OutPortRef, PortName};

use super::{StemMix, UNITY_DB};

/// The node types the applied graph is made of.
pub struct MixTypes {
    pub gain: NodeTypeRef,
    pub list: NodeTypeRef,
    pub mix: NodeTypeRef,
}

/// The types of Gain and MixList (graft.media) and MakeList (graft.std).
pub fn mix_types() -> Option<MixTypes> {
    Some(MixTypes {
        gain: "graft.media@1.0/Gain".parse().ok()?,
        list: "graft.std@1.0/MakeList".parse().ok()?,
        mix: "graft.media@1.0/MixList".parse().ok()?,
    })
}

fn free_id(doc: &GraphDoc, scope: &Scope, taken: &mut Vec<NodeId>, base: &str) -> NodeId {
    let base: String = base
        .chars()
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == '_')
        .take(24)
        .collect();
    for n in 0.. {
        let text = if n == 0 {
            base.clone()
        } else {
            format!("{base}_{n}")
        };
        let id = NodeId::new(text);
        if doc.node(scope, &id).is_none() && !taken.contains(&id) {
            taken.push(id.clone());
            return id;
        }
    }
    unreachable!("an unbounded range always yields a free id")
}

/// Vertical room for one Gain node and the gap under it.
const GAIN_PITCH: f32 = 250.0;
/// Vertical room for the list and mix nodes (the mix node is the taller).
const MIX_ROOM: f32 = 450.0;

/// The top-left where the applied nodes fit without lying on `existing` (x, y, width, height of
/// each node on the canvas): `at` when that is clear, else the nearest place under it that is.
/// `step` is the column step and `width` a node's width.
pub fn clear_origin(existing: &[[f32; 4]], at: [f32; 2], mix: &[StemMix], step: f32, width: f32) -> [f32; 2] {
    let changed = mix.iter().filter(|m| m.gain_db.abs() > UNITY_DB).count();
    let columns = if changed == 0 { 2.0 } else { 3.0 };
    let (w, h) = (step * (columns - 1.0) + width, (changed as f32 * GAIN_PITCH).max(MIX_ROOM));
    let gap = step - width;
    let hits = |y: f32| {
        existing
            .iter()
            .filter(|r| r[0] < at[0] + w + gap && at[0] - gap < r[0] + r[2] && r[1] < y + h && y < r[1] + r[3] + gap)
            .map(|r| r[1] + r[3] + gap)
            .fold(None, |acc: Option<f32>, bottom| Some(acc.map_or(bottom, |a| a.max(bottom))))
    };
    let mut y = at[1];
    // Each hit moves the block under the lowest node it lies on; the loop ends when none is left.
    while let Some(bottom) = hits(y) {
        y = bottom;
    }
    [at[0], y]
}

/// The ops that apply `mix` for the stems node `from`: the new nodes start at `at` and run to the right,
/// `step` apart. `Err` says why nothing can be applied.
pub fn apply_ops(
    doc: &GraphDoc,
    scope: &Scope,
    from: &NodeId,
    mix: &[StemMix],
    at: [f32; 2],
    step: f32,
    types: &MixTypes,
) -> Result<Vec<EditOp>, String> {
    if mix.is_empty() {
        return Err("Nothing is audible: unmute or solo a stem first".into());
    }
    let mut taken = Vec::new();
    let mut ops = Vec::new();
    let mut heard: Vec<OutPortRef> = Vec::new();
    let changed: Vec<&StemMix> = mix.iter().filter(|m| m.gain_db.abs() > UNITY_DB).collect();
    let (gain_x, list_x) = if changed.is_empty() {
        (at[0], at[0])
    } else {
        (at[0], at[0] + step)
    };
    let mut row = 0;
    for m in mix {
        let source = OutPortRef {
            node: from.clone(),
            port: PortName::new(m.port.as_str()),
        };
        if m.gain_db.abs() <= UNITY_DB {
            heard.push(source);
            continue;
        }
        let id = free_id(doc, scope, &mut taken, &format!("gain_{}", m.port));
        let db = (m.gain_db * 10.0).round() / 10.0;
        ops.push(EditOp::AddNode {
            scope: scope.clone(),
            id: Some(id.clone()),
            ty: types.gain.clone(),
            inputs: BTreeMap::from([
                (PortName::new("audio"), Input::Link { from: source }),
                (
                    PortName::new("gain_db"),
                    Input::Const {
                        value: serde_json::json!(db),
                    },
                ),
            ]),
            pos: Some([gain_x, at[1] + row as f32 * GAIN_PITCH]),
            title: None,
            props: BTreeMap::new(),
        });
        row += 1;
        heard.push(OutPortRef {
            node: id,
            port: PortName::new("audio"),
        });
    }
    let list = free_id(doc, scope, &mut taken, "stems_list");
    let mix_id = free_id(doc, scope, &mut taken, "stems_mix");
    ops.push(EditOp::AddNode {
        scope: scope.clone(),
        id: Some(list.clone()),
        ty: types.list.clone(),
        inputs: BTreeMap::new(),
        pos: Some([list_x, at[1]]),
        title: None,
        props: BTreeMap::new(),
    });
    for (i, out) in heard.into_iter().enumerate() {
        ops.push(EditOp::AddVariadicPort {
            scope: scope.clone(),
            id: list.clone(),
            port: PortName::new("items"),
        });
        ops.push(EditOp::Connect {
            scope: scope.clone(),
            from: out,
            to: InPortRef {
                node: list.clone(),
                port: PortName::new(format!("items.{i}")),
            },
        });
    }
    ops.push(EditOp::AddNode {
        scope: scope.clone(),
        id: Some(mix_id),
        ty: types.mix.clone(),
        inputs: BTreeMap::from([(
            PortName::new("audios"),
            Input::Link {
                from: OutPortRef {
                    node: list,
                    port: PortName::new("list"),
                },
            },
        )]),
        pos: Some([list_x + step, at[1]]),
        title: Some("Stem mix".into()),
        props: BTreeMap::new(),
    });
    Ok(ops)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unity_stems_go_straight_to_the_list_and_others_through_a_gain() {
        let types = mix_types().expect("types parse");
        let mix = [
            StemMix {
                port: "drums".into(),
                gain_db: 0.0,
            },
            StemMix {
                port: "bass".into(),
                gain_db: -6.0,
            },
            StemMix {
                port: "vocals".into(),
                gain_db: 3.0,
            },
        ];
        let ops = apply_ops(
            &GraphDoc::new("t"),
            &Scope::Root,
            &NodeId::new("sep"),
            &mix,
            [0.0, 0.0],
            100.0,
            &types,
        )
        .expect("ops");
        let added: Vec<&NodeTypeRef> = ops
            .iter()
            .filter_map(|o| {
                if let EditOp::AddNode { ty, .. } = o {
                    Some(ty)
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(added, [&types.gain, &types.gain, &types.list, &types.mix]);
        let links: Vec<String> = ops
            .iter()
            .filter_map(|o| {
                if let EditOp::Connect { from, to, .. } = o {
                    Some(format!("{}:{} -> {to}", from.node, from.port))
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(
            links,
            [
                "sep:drums -> stems_list:items.0",
                "gain_bass:audio -> stems_list:items.1",
                "gain_vocals:audio -> stems_list:items.2"
            ]
        );
        assert!(
            apply_ops(
                &GraphDoc::new("t"),
                &Scope::Root,
                &NodeId::new("sep"),
                &[],
                [0.0, 0.0],
                100.0,
                &types
            )
            .is_err()
        );
    }

    /// The stems view's Apply puts its new nodes where no node of the graph lies, at the sizes the
    /// canvas shows them: the example's own nodes sit right of the stems node, where Apply used to land.
    #[test]
    fn apply_places_its_nodes_clear_of_existing_ones() {
        use crate::canvas::{geometry, project::project};
        use crate::editor::{Catalog, Editor};
        use graft_graph::Transaction;
        use std::collections::{HashMap, HashSet};

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let packs: Vec<_> = std::fs::read_dir(root.join("python/plugins")).unwrap().flatten().map(|p| p.path()).collect();
        let (catalog, problem) = Catalog::open(Vec::new(), &packs, None);
        assert!(problem.is_none(), "{problem:?}");
        let doc = serde_json::from_str(&std::fs::read_to_string(root.join("python/plugins/graft-stems/examples/stems-vocals.graft")).unwrap()).unwrap();
        let mut editor = Editor::new(doc, std::sync::Arc::new(catalog));
        let shown = |editor: &Editor| project(editor, &HashSet::new(), &HashMap::new(), &[]);
        let graph = shown(&editor);
        let sep = graph.nodes.iter().find(|n| n.id.as_ref() == "n_sep").unwrap();
        let ports: Vec<String> = sep.outputs.iter().map(|p| p.name.to_string()).take(3).collect();
        assert!(ports.len() >= 2, "{ports:?}");
        let mix: Vec<StemMix> = ports.iter().enumerate().map(|(i, p)| StemMix { port: p.as_str().into(), gain_db: if i == 0 { 0.0 } else { -3.0 * i as f64 } }).collect();
        let (step, width) = (sep.width + 48.0, sep.width);
        let existing: Vec<[f32; 4]> = graph.nodes.iter().map(geometry::node_bounds).map(|b| [b.origin.x, b.origin.y, b.size.width, b.size.height]).collect();
        let at = clear_origin(&existing, [sep.pos.x + step, sep.pos.y], &mix, step, width);
        assert!(at[1] > sep.pos.y, "the example has nodes right of the stems node, so the block must drop: {at:?}");
        let ops = apply_ops(&editor.doc(), &Scope::Root, &NodeId::new("n_sep"), &mix, at, step, &mix_types().unwrap()).unwrap();
        editor.apply(Transaction { ops, label: None, coalesce: None }).unwrap();
        let graph = shown(&editor);
        let gains = mix.iter().filter(|m| m.gain_db != 0.0).count();
        assert_eq!(graph.nodes.len(), existing.len() + gains + 2, "the gains, a list and a mix were added");
        for (i, a) in graph.nodes.iter().enumerate() {
            for b in &graph.nodes[i + 1..] {
                assert!(!geometry::node_bounds(a).intersects(&geometry::node_bounds(b)), "{} lies on {}", a.id, b.id);
            }
        }
    }
}
