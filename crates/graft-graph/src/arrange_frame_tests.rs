//! Frames, notes and reroutes when a workflow is arranged: what belongs together stays together, and nothing is left behind.

use crate::arrange::look::{Arrangement, IssueKind, look};
use crate::arrange::*;
use crate::*;
use graft_types::*;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::sync::Arc;

struct NoSpecs;

impl SpecSource for NoSpecs {
    fn spec(&self, _: &NodeTypeRef) -> Option<Arc<NodeSpec>> {
        None
    }
    fn arch_parent(&self, _: &ArchId) -> Option<ArchId> {
        None
    }
}

/// Cards of different heights, the prompt the tallest.
fn size(id: &NodeId) -> [f32; 2] {
    let tall = match id.as_str() {
        "edit" => 800.0,
        "sampler" => 600.0,
        "save" => 450.0,
        s => 150.0 + 25.0 * (s.len() % 7) as f32,
    };
    [275.0, tall]
}

/// Loaders, a prompt, a sampler, a decoder and a save, as in an editing workflow, with this layout.
fn edit_graph(layout: Value) -> GraphDoc {
    let n = |inputs: Value| json!({"type": "acme.demo@1.0/Blur", "inputs": inputs});
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d", "meta": {"title": "T"},
        "nodes": {
            "model": n(json!({})), "te": n(json!({})), "vae": n(json!({})), "size": n(json!({})), "seed": n(json!({})),
            "edit": n(json!({"clip": {"from": "te:clip"}, "vae": {"from": "vae:vae"}})),
            "sampler": n(json!({"model": {"from": "model:model"}, "positive": {"from": "edit:c"}, "latent": {"from": "size:latent"}, "seed": {"from": "seed:seed"}})),
            "decode": n(json!({"latent": {"from": "sampler:latent"}, "vae": {"from": "vae:vae"}})),
            "save": n(json!({"images": {"from": "decode:image"}})),
        },
        "layout": {"root": layout}});
    GraphDoc::load(&doc.to_string()).expect("opens")
}

/// Left to right, with the frames a workflow may come with.
fn framed() -> GraphDoc {
    let f = |rect: [i32; 4], title: &str, color: &str| json!({"rect": rect, "title": title, "color": color});
    edit_graph(json!({
        "nodes": {
            "model": {"pos": [0, 0]}, "te": {"pos": [0, 300]}, "vae": {"pos": [0, 600]},
            "edit": {"pos": [450, 50]}, "size": {"pos": [450, 950]}, "seed": {"pos": [450, 1250]},
            "sampler": {"pos": [900, 50]}, "decode": {"pos": [1350, 50]}, "save": {"pos": [1750, 50]}
        },
        "frames": {
            "f_models": f([-25, -50, 325, 900], "Models", "label1"),
            "f_scene": f([425, 0, 325, 875], "Character and scene", "label2"),
            "f_save": f([1325, 0, 725, 525], "Save", "label4")
        }
    }))
}

fn session(doc: &GraphDoc) -> Session {
    Session::new(doc.clone(), Arc::new(NoSpecs), Arc::new(sources::NoModels)).0
}

/// The document after the edit. One undo gives the one before back to the letter.
fn done(d: &GraphDoc, t: &Tidied) -> GraphDoc {
    let mut s = session(d);
    if t.ops.is_empty() {
        return d.clone();
    }
    let tx = Transaction {
        ops: t.ops.clone(),
        label: Some(LABEL.into()),
        coalesce: None,
    };
    s.apply(tx, Origin::System, None).expect("applied");
    let after = (*s.snapshot()).clone();
    assert_eq!(s.history().undo.len(), 1, "one step");
    s.undo(Origin::System).expect("undone");
    assert_eq!(*s.snapshot(), *d, "one undo takes all back");
    assert_eq!(after.nodes, d.nodes, "only the arrangement changed");
    assert_eq!(after.frame_modes(&Scope::Root), d.frame_modes(&Scope::Root));
    after
}

fn tidied(d: &GraphDoc, ask: &Tidy) -> (GraphDoc, Tidied) {
    let t = tidy(d, &Scope::Root, ask, &size).unwrap();
    (done(d, &t), t)
}

fn seen(d: &GraphDoc) -> Arrangement {
    look(d, &Scope::Root, &size)
}

fn stages(all: &[(&str, &[&str])]) -> Tidy {
    let stage = |(name, nodes): &(&str, &[&str])| Stage {
        name: (*name).into(),
        nodes: nodes.iter().map(|n| NodeId::new(*n)).collect(),
    };
    Tidy {
        layout: Some(Arrange {
            stages: all.iter().map(stage).collect(),
            ..Arrange::default()
        }),
        ..Tidy::default()
    }
}

fn whole() -> Tidy {
    Tidy {
        layout: Some(Arrange::default()),
        ..Tidy::default()
    }
}

fn act(v: Value) -> Tidy {
    Tidy {
        frames: vec![serde_json::from_value(v).unwrap()],
        ..Tidy::default()
    }
}

/// Each frame by its id: its title and its nodes.
fn frames(d: &GraphDoc) -> Vec<(String, String, String)> {
    let all = seen(d).frames.into_iter();
    all.map(|f| {
        let nodes: Vec<&str> = f.nodes.iter().map(NodeId::as_str).collect();
        (f.id.to_string(), f.title, nodes.join(" "))
    })
    .collect()
}

fn row(id: &str, title: &str, nodes: &str) -> (String, String, String) {
    (id.into(), title.into(), nodes.into())
}

const ALL: [&str; 9] = [
    "te", "vae", "edit", "model", "size", "seed", "sampler", "decode", "save",
];

#[test]
fn a_stage_takes_over_the_frame_that_held_most_of_it_and_no_old_frame_is_left() {
    let d = framed();
    let ask = stages(&[
        ("Qwen models", &["model", "te", "vae"]),
        ("Prompt, size and seed", &["edit", "size", "seed"]),
        ("Sampling", &["sampler"]),
        ("Decode and save", &["decode", "save"]),
    ]);
    let (after, t) = tidied(&d, &ask);
    assert_eq!(seen(&after).issues, []);
    assert_eq!(
        frames(&after),
        [
            row("f_models", "Qwen models", "model te vae"),
            row("f_sampling", "Sampling", "sampler"),
            row("f_save", "Decode and save", "decode save"),
            row("f_scene", "Prompt, size and seed", "edit seed size"),
        ]
    );
    let l = after.scope_layout(&Scope::Root).unwrap();
    assert_eq!(l.frames[&FrameId::new("f_scene")].color.as_str(), "label2");
    let scene = t
        .frames
        .iter()
        .find(|f| f.id.as_str() == "f_scene")
        .unwrap();
    assert_eq!(
        (scene.what, scene.was.as_deref()),
        (FrameWhat::Fitted, Some("Character and scene"))
    );
    // Once it is tidy the same request changes nothing.
    let again = tidy(&after, &Scope::Root, &ask, &size).unwrap();
    assert_eq!(again.ops, []);
}

#[test]
fn one_stage_without_a_name_takes_the_frames_along() {
    for ask in [stages(&[("", &ALL)]), whole()] {
        let d = framed();
        let (after, _) = tidied(&d, &ask);
        assert_eq!(seen(&after).issues, []);
        assert_eq!(frames(&after), frames(&d), "each frame holds what it held");
        assert_eq!(tidy(&after, &Scope::Root, &ask, &size).unwrap().ops, []);
    }
}

#[test]
fn single_moves_take_a_frame_along_fit_it_or_take_it_away() {
    let to = |id: &str, x: f32, y: f32| Move {
        ids: vec![NodeId::new(id)],
        to: Some([x, y]),
        by: None,
    };
    // Every node to a place of its own, in new columns.
    let ask = Tidy {
        moves: vec![
            to("te", 0.0, 300.0),
            to("vae", 0.0, 625.0),
            to("edit", 425.0, 250.0),
            to("model", 850.0, 0.0),
            to("size", 850.0, 400.0),
            to("seed", 850.0, 825.0),
            to("sampler", 1275.0, 225.0),
            to("decode", 1700.0, 225.0),
            to("save", 2100.0, 225.0),
        ],
        ..Tidy::default()
    };
    let (after, t) = tidied(&framed(), &ask);
    assert_eq!(seen(&after).issues, []);
    assert_eq!(
        frames(&after),
        [
            row("f_save", "Save", "decode save"),
            row("f_scene", "Character and scene", "edit"),
        ]
    );
    let gone: Vec<_> = (t.frames.iter())
        .filter(|f| f.what == FrameWhat::Removed)
        .collect();
    assert_eq!(gone.len(), 1);
    assert_eq!(gone[0].title, "Models");
    assert!(gone[0].why.as_ref().unwrap().contains("moved apart"));

    // All by one step: the frame keeps its size.
    let ask = Tidy {
        moves: vec![Move {
            ids: ["decode", "save"].map(NodeId::new).to_vec(),
            by: Some([200.0, 75.0]),
            to: None,
        }],
        ..Tidy::default()
    };
    let (after, t) = tidied(&framed(), &ask);
    let l = after.scope_layout(&Scope::Root).unwrap();
    let rect = l.frames[&FrameId::new("f_save")].rect;
    assert_eq!(rect, [1525.0, 75.0, 725.0, 525.0]);
    assert_eq!(t.frames[0].what, FrameWhat::Moved);

    // One of two, lower in its frame: the frame gets room for it.
    let ask = Tidy {
        moves: vec![to("save", 1750.0, 400.0)],
        ..Tidy::default()
    };
    let (after, _) = tidied(&framed(), &ask);
    assert_eq!(seen(&after).issues, []);
    assert_eq!(frames(&after), frames(&framed()));
}

#[test]
fn a_selection_stays_in_its_frame_and_clear_of_the_rest() {
    let mut d = framed();
    // The two cards of a frame on each other, and a neighbour close under it.
    let l = d.scope_layout_mut(&Scope::Root);
    let at = |l: &mut ScopeLayout, id: &str, p| l.nodes.get_mut(&NodeId::new(id)).unwrap().pos = p;
    at(l, "save", [1400.0, 100.0]);
    at(l, "seed", [1500.0, 575.0]);
    let ask = Tidy {
        layout: Some(Arrange {
            nodes: ["decode", "save"].map(NodeId::new).to_vec(),
            ..Arrange::default()
        }),
        ..Tidy::default()
    };
    assert!(!seen(&d).issues.is_empty());
    let (after, _) = tidied(&d, &ask);
    assert_eq!(seen(&after).issues, []);
    assert!(frames(&after).contains(&row("f_save", "Save", "decode save")));
    let l = after.scope_layout(&Scope::Root).unwrap();
    assert_eq!(l.nodes[&NodeId::new("seed")].pos, [1500.0, 575.0]);
    // A selection that would land on a card that stays goes round it.
    let d = edit_graph(json!({"nodes": {
        "te": {"pos": [0, 0]}, "vae": {"pos": [50, 20]}, "edit": {"pos": [20, 10]}, "model": {"pos": [100, 100]},
        "size": {"pos": [5000, 0]}, "seed": {"pos": [5000, 2000]}, "sampler": {"pos": [6000, 0]}, "decode": {"pos": [7000, 0]}, "save": {"pos": [8000, 0]}
    }}));
    let ask = Tidy {
        layout: Some(Arrange {
            nodes: ["te", "vae", "edit"].map(NodeId::new).to_vec(),
            ..Arrange::default()
        }),
        ..Tidy::default()
    };
    let (after, _) = tidied(&d, &ask);
    assert_eq!(seen(&after).issues, []);
}

#[test]
fn what_is_locked_stays_and_the_rest_keeps_clear_of_it() {
    let mut d = framed();
    let l = d.scope_layout_mut(&Scope::Root);
    l.frames.get_mut(&FrameId::new("f_scene")).unwrap().locked = true;
    l.nodes.get_mut(&NodeId::new("seed")).unwrap().locked = true;
    for ask in [
        whole(),
        stages(&[("", &ALL)]),
        stages(&[
            ("Load", &["model", "te", "vae", "size", "seed"]),
            ("Work", &["edit", "sampler", "decode", "save"]),
        ]),
    ] {
        let (after, t) = tidied(&d, &ask);
        assert_eq!(seen(&after).issues, []);
        let (was, is) = (
            d.scope_layout(&Scope::Root).unwrap(),
            after.scope_layout(&Scope::Root).unwrap(),
        );
        for id in ["edit", "seed"].map(NodeId::new) {
            assert_eq!(was.nodes[&id].pos, is.nodes[&id].pos, "{id}");
        }
        let scene = FrameId::new("f_scene");
        assert_eq!(was.frames[&scene], is.frames[&scene]);
        assert_eq!(t.locked, [NodeId::new("seed")]);
        assert_eq!(t.locked_frames, std::slice::from_ref(&scene));
        let said = t.frames.iter().find(|f| f.id == scene).unwrap();
        assert_eq!(said.what, FrameWhat::Kept);
        assert!(said.why.as_ref().unwrap().contains("locked"));
    }
}

#[test]
fn a_bypassed_frame_keeps_its_nodes_and_is_named() {
    let mut d = framed();
    let l = d.scope_layout_mut(&Scope::Root);
    l.frames.get_mut(&FrameId::new("f_save")).unwrap().mode = FrameMode::Mute;
    for ask in [
        whole(),
        stages(&[
            (
                "All but the end",
                &["model", "te", "vae", "edit", "size", "seed", "sampler"],
            ),
            ("End", &["decode", "save"]),
        ]),
    ] {
        let (after, t) = tidied(&d, &ask);
        assert_eq!(seen(&after).issues, []);
        let said = t.frames.iter().find(|f| f.id.as_str() == "f_save").unwrap();
        assert_eq!(
            said.why.as_deref(),
            Some("it is still muted, with the same nodes")
        );
    }
    let apart = stages(&[("A", &["decode"]), ("B", &["save"])]);
    let e = tidy(&d, &Scope::Root, &apart, &size).unwrap_err();
    assert!(e.contains("a bypassed or muted frame"), "{e}");
    let e = tidy(
        &d,
        &Scope::Root,
        &act(json!({"do": "remove", "id": "f_save"})),
        &size,
    );
    assert!(e.unwrap_err().contains("a bypassed or muted frame"));
}

#[test]
fn notes_frames_in_frames_and_reroutes_go_along() {
    let mut d = framed();
    let l = d.scope_layout_mut(&Scope::Root);
    let frame = |rect, title: &str| Frame {
        rect,
        title: title.into(),
        color: TokenName::new("label3"),
        locked: false,
        mode: FrameMode::Active,
        extra: Default::default(),
    };
    l.frames.insert(
        FrameId::new("f_outer"),
        frame([1300.0, -100.0, 800.0, 700.0], "End"),
    );
    let inner = frame([1725.0, 0.0, 325.0, 525.0], "Files");
    l.frames.insert(FrameId::new("f_inner"), inner);
    // Nothing in it, where the cards will be.
    let nothing = frame([500.0, 3000.0, 400.0, 400.0], "Left over");
    l.frames.insert(FrameId::new("f_nothing"), nothing);
    let note = |x: f32, y: f32| Note {
        rect: [x, y, 240.0, 160.0],
        text: "Mind the seed".into(),
        color: TokenName::new("label3"),
        extra: Default::default(),
    };
    l.notes.insert(NoteId::new("t_in"), note(1350.0, 300.0));
    l.notes.insert(NoteId::new("t_out"), note(300.0, 100.0));
    l.reroutes.insert(RerouteId::new("r_a"), [700.0, -90.0]);
    let via = vec![RerouteId::new("r_a")];
    l.routes.insert("sampler:model".into(), via);

    let (after, t) = tidied(&d, &whole());
    assert_eq!(seen(&after).issues, []);
    assert_eq!(
        frames(&after),
        [
            row("f_inner", "Files", "save"),
            row("f_models", "Models", "model te vae"),
            row("f_outer", "End", "decode save"),
            row("f_save", "Save", "decode save"),
            row("f_scene", "Character and scene", "edit"),
        ]
    );
    let gone = t.frames.iter().find(|f| f.what == FrameWhat::Removed);
    assert_eq!(gone.unwrap().why.as_deref(), Some("it held nothing"));
    let l = after.scope_layout(&Scope::Root).unwrap();
    let note = l.notes[&NoteId::new("t_in")].rect;
    assert!(
        l.frames[&FrameId::new("f_save")].holds([note[0], note[1]]),
        "the note is in its frame"
    );
    let dot = l.reroutes[&RerouteId::new("r_a")];
    let (from, to) = (
        l.nodes[&NodeId::new("model")].pos,
        l.nodes[&NodeId::new("sampler")].pos,
    );
    assert!(from[0] + 275.0 < dot[0] && dot[0] < to[0], "{dot:?}");
}

#[test]
fn a_frame_is_added_renamed_coloured_fitted_moved_and_removed() {
    let d = framed();
    let add =
        act(json!({"do": "add", "title": "Seeds", "nodes": ["size", "seed"], "color": "Teal"}));
    let (d, t) = tidied(&d, &add);
    assert_eq!(t.frames[0].what, FrameWhat::Added);
    assert!(frames(&d).contains(&row("f_group_seeds", "Seeds", "seed size")));
    assert_eq!(seen(&d).issues, []);
    let frame = |d: &GraphDoc| {
        let l = d.scope_layout(&Scope::Root).unwrap();
        l.frames[&FrameId::new("f_group_seeds")].clone()
    };
    assert_eq!(frame(&d).color.as_str(), "label5");
    let (d, _) = tidied(
        &d,
        &act(json!({"do": "rename", "id": "seeds", "title": "Numbers"})),
    );
    let (d, _) = tidied(
        &d,
        &act(json!({"do": "colour", "id": "Numbers", "color": "label2"})),
    );
    assert_eq!(
        (frame(&d).title.as_str(), frame(&d).color.as_str()),
        ("Numbers", "label2")
    );
    // Moved, with its nodes.
    let (d, t) = tidied(
        &d,
        &act(json!({"do": "move", "id": "f_group_seeds", "by": [0, 500]})),
    );
    assert_eq!(t.moved.len(), 2);
    assert!(frames(&d).contains(&row("f_group_seeds", "Numbers", "seed size")));
    let mut wide = d.clone();
    let l = wide.scope_layout_mut(&Scope::Root);
    l.frames
        .get_mut(&FrameId::new("f_group_seeds"))
        .unwrap()
        .rect[3] += 400.0;
    let (fit, _) = tidied(&wide, &act(json!({"do": "fit", "id": "f_group_seeds"})));
    assert_eq!(frame(&fit).rect, frame(&d).rect);
    let (d, t) = tidied(&d, &act(json!({"do": "remove", "id": "f_group_seeds"})));
    assert_eq!((t.moved.len(), frames(&d).len()), (0, 3));

    let no = |v: Value| tidy(&d, &Scope::Root, &act(v), &size).unwrap_err();
    assert!(
        no(json!({"do": "fit", "id": "f_x"}))
            .contains("there is no frame \"f_x\"; there are f_models")
    );
    assert!(no(json!({"do": "add", "title": "New"})).contains("names the nodes"));
    assert!(no(json!({"do": "add", "nodes": ["save"]})).contains("needs a title"));
    assert!(no(json!({"do": "color", "id": "Save", "color": "brown"})).contains("no color"));
    let mut locked = d.clone();
    let l = locked.scope_layout_mut(&Scope::Root);
    l.frames.get_mut(&FrameId::new("f_save")).unwrap().locked = true;
    for v in [
        json!({"do": "fit", "id": "Save"}),
        json!({"do": "move", "id": "Save", "by": [1, 1]}),
    ] {
        let e = tidy(&locked, &Scope::Root, &act(v), &size).unwrap_err();
        assert!(e.contains("is locked"), "{e}");
    }
}

#[test]
fn what_is_wrong_is_said_with_the_ids() {
    let mut d = framed();
    let l = d.scope_layout_mut(&Scope::Root);
    l.nodes.get_mut(&NodeId::new("seed")).unwrap().pos = [450.0, 1000.0];
    l.nodes.get_mut(&NodeId::new("save")).unwrap().pos = [1950.0, 50.0];
    let mut f = l.frames[&FrameId::new("f_save")].clone();
    f.rect = [-500.0, 0.0, 600.0, 200.0];
    l.frames.insert(FrameId::new("f_x"), f.clone());
    f.rect = [0.0, 5000.0, 600.0, 200.0];
    l.frames.insert(FrameId::new("f_y"), f);
    let all = seen(&d);
    let kinds: BTreeSet<IssueKind> = all.issues.iter().map(|i| i.kind).collect();
    use IssueKind::*;
    assert_eq!(
        kinds.into_iter().collect::<Vec<_>>(),
        [NodesOverlap, FramesOverlap, HalfInFrame, EmptyFrame]
    );
    let words: Vec<&str> = all.issues.iter().map(|i| i.what.as_str()).collect();
    assert!(words.contains(&"seed and size overlap"), "{words:?}");
    assert!(words.contains(&"the frame f_y \"Save\" is empty"));
    assert!(words.contains(&"save lies half in the frame f_save \"Save\""));
    assert_eq!(all.nodes[&NodeId::new("edit")], [450.0, 50.0, 275.0, 800.0]);
}

/// A chain strewn so that its links run to and fro: the long ones are named, and gone once it is tidy.
#[test]
fn links_that_run_to_and_fro_are_named_until_it_is_tidy() {
    let (mut nodes, mut places) = (json!({}), json!({}));
    for i in 0..16 {
        let inputs = match i {
            0 => json!({}),
            i => json!({"p": {"from": format!("n{}:out", i - 1)}}),
        };
        nodes[format!("n{i}")] = json!({"type": "acme.demo@1.0/Blur", "inputs": inputs});
        places[format!("n{i}")] =
            json!({"pos": [(i % 2) * 3000 + (i / 2) * 400, (i * 7 % 16) * 200]});
    }
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": nodes, "layout": {"root": {"nodes": places}}});
    let d = GraphDoc::load(&doc.to_string()).unwrap();
    let long = |d: &GraphDoc| {
        let all = seen(d).issues.into_iter();
        all.filter(|i| i.kind == IssueKind::LongWire).count()
    };
    assert!(long(&d) > 0);
    let (after, _) = tidied(&d, &whole());
    assert_eq!(long(&after), 0);
}

/// A small generator, the same on every machine.
struct Dice(u64);

impl Dice {
    fn roll(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as usize
    }
}

/// `n` nodes that read earlier ones, strewn about, under frames that cross, notes and reroutes.
fn clutter(n: usize, seed: u64) -> GraphDoc {
    let mut dice = Dice(seed * 7919 + 1);
    let (mut nodes, mut places, mut routes) = (json!({}), json!({}), json!({}));
    let mut reroutes = json!({});
    for i in 0..n {
        let mut inputs = json!({});
        for p in 0..dice.roll(4).min(i) {
            let from = i - 1 - dice.roll(i.min(12));
            inputs[format!("p{p}")] = json!({"from": format!("n{from}:out")});
            if dice.roll(6) == 0 {
                let r = format!("r_{i}_{p}");
                reroutes[&r] = json!([dice.roll(4000), dice.roll(3000)]);
                routes[format!("n{i}:p{p}")] = json!([r]);
            }
        }
        nodes[format!("n{i}")] = json!({"type": "acme.demo@1.0/Blur", "inputs": inputs});
        places[format!("n{i}")] = json!({"pos": [dice.roll(n * 60), dice.roll(n * 40)]});
    }
    let (mut frames, mut notes) = (json!({}), json!({}));
    for i in 0..n / 4 {
        let rect = [
            dice.roll(n * 60),
            dice.roll(n * 40),
            300 + dice.roll(n * 20),
            300 + dice.roll(n * 15),
        ];
        frames[format!("f_{i}")] =
            json!({"rect": rect, "title": format!("Part {i}"), "color": "label2"});
    }
    for i in 0..n / 10 {
        let rect = [dice.roll(n * 60), dice.roll(n * 40), 240, 160];
        notes[format!("t_{i}")] = json!({"rect": rect, "text": "x", "color": "label3"});
    }
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": nodes, "layout": {"root": {
        "nodes": places, "frames": frames, "notes": notes, "reroutes": reroutes, "routes": routes}}});
    GraphDoc::load(&doc.to_string()).unwrap()
}

#[test]
fn thirty_and_three_hundred_strewn_nodes_come_out_tidy() {
    for (n, seed) in (0..40).map(|s| (30, s)).chain((0..4).map(|s| (300, s))) {
        let d = clutter(n, seed);
        let ids: Vec<NodeId> = (0..n).map(|i| NodeId::new(format!("n{i}"))).collect();
        let parts: Vec<Stage> = (ids.chunks(n / 5).enumerate())
            .map(|(i, nodes)| Stage {
                name: if i == 2 {
                    String::new()
                } else {
                    format!("Stage {i}")
                },
                nodes: nodes.to_vec(),
            })
            .collect();
        let by = |stages_as| Arrange {
            stages: parts.clone(),
            stages_as,
            ..Arrange::default()
        };
        for a in [
            Arrange::default(),
            by(StagesAs::Rows),
            by(StagesAs::Columns),
        ] {
            let ask = Tidy {
                layout: Some(a),
                ..Tidy::default()
            };
            let (after, _) = tidied(&d, &ask);
            let wrong = seen(&after).issues.into_iter();
            let wrong: Vec<_> = wrong.filter(|i| i.kind != IssueKind::LongWire).collect();
            assert_eq!(wrong, [], "{n} nodes, seed {seed}, {ask:?}");
            // Again: among nodes that are equal by their links the order may still change, the place does not creep.
            let (again, _) = tidied(&after, &ask);
            let corner = |d: &GraphDoc| {
                let all = seen(d).nodes.into_values();
                all.reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), 0.0, 0.0])
            };
            assert_eq!(corner(&again), corner(&after), "{n} nodes, seed {seed}");
        }
        // A part of it: what is laid out is clear of the rest.
        let some: BTreeSet<&NodeId> = ids.iter().step_by(3).collect();
        let ask = Tidy {
            layout: Some(Arrange {
                nodes: some.iter().map(|n| (*n).clone()).collect(),
                ..Arrange::default()
            }),
            ..Tidy::default()
        };
        let t = tidy(&d, &Scope::Root, &ask, &size).unwrap();
        done(&d, &t);
    }
}

/// Every shipped workflow, by its links and in stages that cut across whatever frames it has.
#[test]
fn every_shipped_workflow_comes_out_tidy() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut count = 0;
    for dir in ["assets/templates", "examples"] {
        for file in std::fs::read_dir(root.join(dir)).unwrap() {
            let path = file.unwrap().path();
            if path.extension().is_none_or(|e| e != "graft") {
                continue;
            }
            let d = GraphDoc::load(&std::fs::read_to_string(&path).unwrap()).unwrap();
            let ids: Vec<NodeId> = d.nodes.keys().cloned().collect();
            let parts = (ids.chunks(5).enumerate()).map(|(i, nodes)| Stage {
                name: format!("Stage {i}"),
                nodes: nodes.to_vec(),
            });
            let asks = [Vec::new(), parts.collect()].map(|stages| Tidy {
                layout: Some(Arrange {
                    stages,
                    ..Arrange::default()
                }),
                ..Tidy::default()
            });
            for (i, ask) in asks.iter().enumerate() {
                let Ok(t) = tidy(&d, &Scope::Root, ask, &size) else {
                    assert_eq!(
                        i,
                        1,
                        "{}: only stages can split a bypassed frame",
                        path.display()
                    );
                    continue;
                };
                let after = done(&d, &t);
                // Stages cut at random may leave long links: that is the request's fault.
                let wrong = seen(&after).issues.into_iter();
                let wrong: Vec<_> = wrong
                    .filter(|w| i == 0 || w.kind != IssueKind::LongWire)
                    .collect();
                assert_eq!(wrong, [], "{} {i}", path.display());
                count += 1;
            }
        }
    }
    assert!(count > 200, "only {count}");
}

/// The frames of stages lie empty beside their nodes, as Graft left them before; a new stage has the title of one of them.
#[test]
fn a_stage_named_like_an_empty_frame_gets_it() {
    let mut d = framed();
    let l = d.scope_layout_mut(&Scope::Root);
    l.frames.retain(|id, _| id.as_str() == "f_scene");
    let old = l.frames.values_mut().next().unwrap();
    old.rect = [9_000.0, 9_000.0, 400.0, 400.0];
    let id = FrameId::new("f_character_and_scene");
    let old = l.frames.remove(&FrameId::new("f_scene")).unwrap();
    l.frames.insert(id, old);
    let ask = stages(&[
        ("Character and scene", &["edit", "size", "seed"]),
        ("Rest", &["model", "te", "vae", "sampler", "decode", "save"]),
    ]);
    let (after, _) = tidied(&d, &ask);
    let scene = row(
        "f_character_and_scene",
        "Character and scene",
        "edit seed size",
    );
    assert!(frames(&after).contains(&scene), "{:?}", frames(&after));
    assert_eq!(frames(&after).len(), 2);
    let l = after.scope_layout(&Scope::Root).unwrap();
    let color = |id: &str| l.frames[&FrameId::new(id)].color.as_str().to_owned();
    assert_eq!(color("f_character_and_scene"), "label2");
}

/// A node without a place is drawn right of the others: the frame goes round it there, not round what stands at the origin.
#[test]
fn a_frame_goes_round_a_node_that_has_no_place() {
    let mut d = framed();
    let l = d.scope_layout_mut(&Scope::Root);
    l.nodes.remove(&NodeId::new("save"));
    l.nodes.remove(&NodeId::new("seed"));
    l.frames.clear();
    let (after, t) = tidied(
        &d,
        &act(json!({"do": "add", "title": "Mine", "nodes": ["save"]})),
    );
    assert_eq!(frames(&after), [row("f_group_mine", "Mine", "save")]);
    assert_eq!(seen(&after).issues, []);
    assert_eq!(t.moved, [], "it stays where it was drawn");
    let l = after.scope_layout(&Scope::Root).unwrap();
    let at = |id: &str| l.nodes[&NodeId::new(id)].pos;
    // The column of the canvas: right of the last card (decode, 275 wide, at 1350), from the top.
    assert!(at("save")[0] > 1350.0 + 275.0 && at("save")[1] == 0.0);
    assert!(
        !l.nodes.contains_key(&NodeId::new("seed")),
        "nobody asked about it"
    );
}
