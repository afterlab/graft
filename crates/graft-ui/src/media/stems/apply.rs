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
    for (row, m) in mix.iter().enumerate() {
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
            pos: Some([gain_x, at[1] + row as f32 * step * 0.6]),
            title: None,
            props: BTreeMap::new(),
        });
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
}
