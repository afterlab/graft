//! The control of a String input of a subgraph: a line of text, several lines, or a dropdown with named
//! options, and what a change of the options does to the values that the subgraph's calls hold.

use crate::sockets::{SocketEdit, SubgraphUser, socket_edit, subgraph_users, twins};
use crate::{EditOp, GraphDoc, Input, InterfaceInput, Scope};
use graft_types::*;
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// The control a String input of a subgraph shows on the cards that run it.
#[derive(Clone, Debug, PartialEq)]
pub enum TextControl {
    /// One line of text.
    Line,
    /// Several lines of text.
    Lines,
    /// One of these options, in this order.
    Dropdown(Vec<ChoiceOption>),
}

/// One option of a dropdown.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChoiceOption {
    pub name: String,
    /// The option it was before, for one that existed: what had it selected follows its new name.
    pub was: Option<String>,
}

/// What a change of a dropdown does to the value one node holds.
#[derive(Clone, Debug, PartialEq)]
pub struct ValueChange {
    pub scope: Scope,
    pub node: NodeId,
    pub from: String,
    pub to: Becomes,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Becomes {
    /// Its option was renamed.
    Renamed(String),
    /// Its option is gone: the default takes over (`None`: there is none, the input is empty).
    Default(Option<String>),
    /// It shows the default, and the default is another one now.
    NewDefault(Option<String>),
    /// It is none of the options. It stays until another one is picked.
    Stays,
}

/// The ops of a changed control, and the values that change with it.
#[derive(Clone, Debug)]
pub struct ControlPlan {
    pub ops: Vec<EditOp>,
    pub name: PortName,
    pub changes: Vec<ValueChange>,
}

/// What is wrong with a list of options, in one sentence.
pub fn check_options(options: &[ChoiceOption]) -> Result<(), String> {
    if options.is_empty() {
        return Err("A dropdown needs at least one option.".to_owned());
    }
    for (i, o) in options.iter().enumerate() {
        if o.name.trim().is_empty() {
            return Err(format!("Option {} has no name.", i + 1));
        }
        if options[..i].iter().any(|p| p.name.trim() == o.name.trim()) {
            return Err(format!("There are two options called “{}”.", o.name.trim()));
        }
    }
    Ok(())
}

/// The edit that gives the String input `name` of subgraph `id` a label, a control and a default. The value
/// a node has selected follows its option when that is renamed and falls back to the default when it is
/// removed; every such change is in the plan, so it can be shown before it is made. `Err` is one sentence
/// for the user.
pub fn socket_control(
    doc: &GraphDoc,
    id: &SubgraphId,
    name: &PortName,
    label: Option<&str>,
    control: &TextControl,
    default: Option<&str>,
) -> Result<ControlPlan, String> {
    let missing = || "that input no longer exists".to_owned();
    let before = doc
        .subgraphs
        .get(id)
        .and_then(|s| s.inputs.iter().find(|p| &p.name == name));
    let before = before.ok_or_else(missing)?.clone();
    if before.ty != TypeExpr::Concrete(Type::String) {
        return Err(format!(
            "{name} does not hold text, so it cannot have a list of options"
        ));
    }
    let options: &[ChoiceOption] = match control {
        TextControl::Dropdown(options) => {
            check_options(options)?;
            if let Some(d) = default.filter(|d| !options.iter().any(|o| o.name == *d)) {
                return Err(format!("The default “{d}” is not one of the options."));
            }
            options
        }
        _ => &[],
    };
    let mut doc2 = doc.clone();
    let all = twins(doc, id);
    for sg in &all {
        let inputs = doc2
            .subgraphs
            .get_mut(sg)
            .into_iter()
            .flat_map(|s| s.inputs.iter_mut());
        for p in inputs.filter(|p| &p.name == name) {
            p.constraints.choices = options.iter().map(|o| o.name.clone()).collect();
            p.constraints.multiline = *control == TextControl::Lines;
            p.widget = match control {
                TextControl::Line => None,
                TextControl::Lines => Some(WidgetHint::Text {}),
                TextControl::Dropdown(_) => Some(WidgetHint::Select {}),
            };
            p.default = default.map(|d| json!(d));
        }
    }
    let shown = before.label.clone().unwrap_or_default();
    let relabel = label.map(str::trim).filter(|l| *l != shown);
    let (mut ops, new) = match relabel {
        Some(to) => {
            let edit = SocketEdit::Rename {
                input: true,
                name: name.clone(),
                to: to.to_owned(),
            };
            let plan = socket_edit(&doc2, id, edit)?;
            (plan.ops, plan.name)
        }
        None => {
            let face = |sg: &SubgraphId| {
                let s = doc2.subgraphs.get(sg)?;
                Some(EditOp::SetSubgraphInterface {
                    id: sg.clone(),
                    inputs: s.inputs.clone(),
                    outputs: s.outputs.clone(),
                    renamed_inputs: BTreeMap::new(),
                    renamed_outputs: BTreeMap::new(),
                })
            };
            (all.iter().filter_map(face).collect(), name.clone())
        }
    };

    // What every node that runs the subgraph has there.
    let follows = |v: &str| options.iter().find(|o| o.was.as_deref() == Some(v));
    let was_option = |v: &str| before.constraints.choices.iter().any(|c| c == v);
    let old_default = before.default.as_ref().and_then(Value::as_str);
    let new_default = default.map(str::to_owned);
    // A renamed default is the same choice.
    let same_default = match old_default {
        Some(d) => {
            follows(d).map_or(d, |o| o.name.as_str()) == default.unwrap_or_default()
                && default.is_some()
        }
        None => default.is_none(),
    };
    let mut changes = Vec::new();
    let mut users: Vec<SubgraphUser> = Vec::new();
    for user in all.iter().flat_map(|s| subgraph_users(doc, s)) {
        if user.shows(true, name.as_str()) && !users.contains(&user) {
            users.push(user);
        }
    }
    for user in &users {
        let to = InPortRef {
            node: user.node.clone(),
            port: new.clone(),
        };
        let change = |from: &str, to: Becomes| ValueChange {
            scope: user.scope.clone(),
            node: user.node.clone(),
            from: from.to_owned(),
            to,
        };
        let stored = doc
            .node(&user.scope, &user.node)
            .and_then(|n| n.inputs.get(name));
        match stored {
            Some(Input::Link { .. }) => {}
            Some(Input::Const {
                value: Value::String(v),
            }) => {
                let op = |value: Value| EditOp::SetInput {
                    scope: user.scope.clone(),
                    to: to.clone(),
                    value,
                };
                match follows(v) {
                    Some(o) if &o.name == v => {}
                    Some(o) => {
                        ops.push(op(json!(o.name)));
                        changes.push(change(v, Becomes::Renamed(o.name.clone())));
                    }
                    // Text typed before, or a name that is an option now.
                    None if options.is_empty() || options.iter().any(|o| &o.name == v) => {}
                    None if was_option(v) => {
                        ops.push(EditOp::ResetInput {
                            scope: user.scope.clone(),
                            to,
                        });
                        changes.push(change(v, Becomes::Default(new_default.clone())));
                    }
                    None => changes.push(change(v, Becomes::Stays)),
                }
            }
            // A Map over the input holds a list: renamed options are renamed in it.
            Some(Input::Const {
                value: Value::Array(items),
            }) => {
                let renamed: Vec<Value> = items
                    .iter()
                    .map(|v| {
                        v.as_str()
                            .and_then(follows)
                            .map_or_else(|| v.clone(), |o| json!(o.name))
                    })
                    .collect();
                if &renamed != items {
                    ops.push(EditOp::SetInput {
                        scope: user.scope.clone(),
                        to,
                        value: renamed.into(),
                    });
                }
            }
            Some(Input::Const { .. }) => {}
            None if same_default => {}
            None => changes.push(change(
                old_default.unwrap_or_default(),
                Becomes::NewDefault(new_default.clone()),
            )),
        }
    }

    // An input of the workflow itself (a recipe's) that offers the same list offers the new one. An input is
    // changed by exposing it again, so the ones after it are too: they keep their order.
    let bound = |i: &InterfaceInput| {
        let runs = |b: &InPortRef| {
            &b.port == name && users.iter().any(|u| u.scope.is_root() && u.node == b.node)
        };
        i.bind.iter().any(runs)
    };
    let offered = &before.constraints.choices;
    let same = |i: &InterfaceInput| {
        !offered.is_empty() && &i.port.constraints.choices == offered && bound(i)
    };
    let face = &doc.interface.inputs;
    let again = &face[face.iter().position(same).unwrap_or(face.len())..];
    ops.extend(again.iter().map(|i| EditOp::UnexposeInput {
        name: i.port.name.clone(),
    }));
    for old in again {
        let mut input = old.clone();
        for b in &mut input.bind {
            if &b.port == name && users.iter().any(|u| u.scope.is_root() && u.node == b.node) {
                b.port = new.clone();
            }
        }
        if same(old) {
            input.port.constraints.choices = options.iter().map(|o| o.name.clone()).collect();
            if options.is_empty() {
                input.port.widget = None;
            } else if let Some(d) = old.port.default.as_ref().and_then(Value::as_str) {
                let kept = follows(d)
                    .map(|o| o.name.as_str())
                    .or(options.iter().any(|o| o.name == d).then_some(d));
                input.port.default = kept.or(default).map(|d| json!(d));
            }
        }
        ops.push(EditOp::ExposeInput { input });
    }
    Ok(ControlPlan {
        ops,
        name: new,
        changes,
    })
}
