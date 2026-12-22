//! Tidying: moves, the layout by stage, frames, one undo step, and nothing but the arrangement changed.

use crate::arrange::*;
use crate::*;
use graft_types::*;
use serde_json::json;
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

const SIZE: [f32; 2] = [272.0, 150.0];

fn size(_: &NodeId) -> [f32; 2] {
    SIZE
}

fn id(s: &str) -> NodeId {
    NodeId::new(s)
}

/// a → b → c, d → c, with places and one frame per test as needed.
fn doc(extra_layout: serde_json::Value) -> GraphDoc {
    let n = |inputs: serde_json::Value| json!({"type": "acme.demo@1.0/Blur", "inputs": inputs});
    let mut layout = json!({"nodes": {
        "a": {"pos": [100, 100]}, "b": {"pos": [900, 40]}, "c": {"pos": [300, 700]}, "d": {"pos": [500, 500]}
    }});
    if let (Some(l), Some(e)) = (layout.as_object_mut(), extra_layout.as_object()) {
        for (k, v) in e {
            if k == "nodes" {
                for (nk, nv) in v.as_object().unwrap() {
                    l["nodes"][nk] = nv.clone();
                }
            } else {
                l.insert(k.clone(), v.clone());
            }
        }
    }
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d", "meta": {"title": "T"},
        "nodes": {
            "a": n(json!({})),
            "b": n(json!({"image": {"from": "a:image"}})),
            "c": n(json!({"image": {"from": "b:image"}, "mask": {"from": "d:image"}})),
            "d": n(json!({})),
        },
        "layout": {"root": layout}});
    GraphDoc::load(&doc.to_string()).expect("opens")
}

fn session(doc: GraphDoc) -> Session {
    Session::new(doc, Arc::new(NoSpecs), Arc::new(sources::NoModels)).0
}

fn apply(s: &mut Session, t: &Tidied) {
    let tx = Transaction {
        ops: t.ops.clone(),
        label: Some(LABEL.into()),
        coalesce: None,
    };
    s.apply(tx, Origin::System, None).expect("applied");
}

fn at(doc: &GraphDoc, node: &str) -> [f32; 2] {
    doc.scope_layout(&Scope::Root).unwrap().nodes[&id(node)].pos
}

fn layout(t: Arrange) -> Tidy {
    Tidy {
        layout: Some(t),
        ..Tidy::default()
    }
}

fn stage(name: &str, nodes: &[&str]) -> Stage {
    Stage {
        name: name.into(),
        nodes: nodes.iter().map(|n| id(n)).collect(),
    }
}

#[test]
fn without_stages_the_links_decide_them_left_to_right() {
    let d = doc(json!({}));
    let t = tidy(&d, &Scope::Root, &layout(Arrange::default()), &size).unwrap();
    let names: Vec<Vec<&str>> = t
        .stages
        .iter()
        .map(|s| s.nodes.iter().map(NodeId::as_str).collect())
        .collect();
    // d only feeds c: it stands just before it, beside b.
    assert_eq!(names, [vec!["a"], vec!["b", "d"], vec!["c"]]);
    assert!(
        t.stages.iter().all(|s| s.frame.is_none()),
        "unnamed stages have no frame"
    );
    let mut s = session(d);
    apply(&mut s, &t);
    let after = s.snapshot();
    let (a, b, dd, c) = (
        at(&after, "a"),
        at(&after, "b"),
        at(&after, "d"),
        at(&after, "c"),
    );
    assert!(
        a[0] < b[0] && b[0] == dd[0] && dd[0] < c[0],
        "columns: {a:?} {b:?} {dd:?} {c:?}"
    );
    assert!(
        b[1] + SIZE[1] <= dd[1],
        "rows of a stage do not overlap: {b:?} {dd:?}"
    );
    // Laid out where it was: from the old top-left corner.
    assert_eq!([a[0], a[1].min(b[1])], [100.0, 50.0]);
    for p in [a, b, c, dd] {
        assert_eq!([p[0] % 25.0, p[1] % 25.0], [0.0, 0.0], "on the grid: {p:?}");
    }
}

#[test]
fn rows_are_ordered_to_keep_links_short() {
    // Two chains crossed by the order given: x1 → y2, x2 → y1.
    let n = |inputs: serde_json::Value| json!({"type": "acme.demo@1.0/Blur", "inputs": inputs});
    let doc = json!({"format": "graft.graph", "version": 1, "id": "d",
        "nodes": {"x1": n(json!({})), "x2": n(json!({})),
                  "y1": n(json!({"image": {"from": "x2:image"}})), "y2": n(json!({"image": {"from": "x1:image"}}))}});
    let d = GraphDoc::load(&doc.to_string()).unwrap();
    let ask = layout(Arrange {
        stages: vec![stage("In", &["x1", "x2"]), stage("Out", &["y1", "y2"])],
        ..Arrange::default()
    });
    let t = tidy(&d, &Scope::Root, &ask, &size).unwrap();
    assert_eq!(
        t.stages[0].nodes,
        [id("x1"), id("x2")],
        "the order given breaks ties"
    );
    assert_eq!(
        t.stages[1].nodes,
        [id("y2"), id("y1")],
        "each beside what feeds it"
    );
}

#[test]
fn named_stages_get_frames_titled_with_their_names_and_one_undo_takes_all_back() {
    let d = doc(json!({}));
    let ask = Tidy {
        layout: Some(Arrange {
            stages: vec![
                stage("Load", &["a", "d"]),
                stage("Make", &["b"]),
                stage("Save", &["c"]),
            ],
            ..Arrange::default()
        }),
        title: Some("Tidy poster".into()),
        ..Tidy::default()
    };
    let t = tidy(&d, &Scope::Root, &ask, &size).unwrap();
    assert_eq!(t.title.as_deref(), Some("Tidy poster"));
    let mut s = session(d.clone());
    apply(&mut s, &t);
    let after = s.snapshot();
    let l = after.scope_layout(&Scope::Root).unwrap();
    let titles: Vec<&str> = t
        .stages
        .iter()
        .map(|st| l.frames[st.frame.as_ref().unwrap()].title.as_str())
        .collect();
    assert_eq!(titles, ["Load", "Make", "Save"]);
    for st in &t.stages {
        let f = &l.frames[st.frame.as_ref().unwrap()];
        let held: Vec<&NodeId> = after
            .nodes
            .keys()
            .filter(|n| f.holds(l.nodes[*n].pos))
            .collect();
        assert_eq!(
            held,
            st.nodes.iter().collect::<Vec<_>>(),
            "frame {} holds its stage",
            f.title
        );
    }
    assert_eq!(after.meta.title, "Tidy poster");
    assert_eq!(s.history().undo.len(), 1, "one step");
    s.undo(Origin::System).expect("undone");
    assert_eq!(*s.snapshot(), d, "every place, frame and the title back");
}

#[test]
fn a_frame_that_holds_exactly_a_stage_is_moved_and_resized_not_added_again() {
    let frames = json!({"frames": {
        "f_mine": {"rect": [50, 50, 400, 600], "title": "Old", "color": "label6"},
        "f_kept": {"rect": [850, 0, 400, 200], "title": "Pinned", "color": "label2", "locked": true}
    }});
    // f_mine holds a and d; f_kept (locked) holds b.
    let d = doc(json!({"nodes": {"d": {"pos": [100, 400]}}, "frames": frames["frames"]}));
    let ask = layout(Arrange {
        stages: vec![
            stage("Load", &["a", "d"]),
            stage("Make", &["b"]),
            stage("Save", &["c"]),
        ],
        ..Arrange::default()
    });
    let t = tidy(&d, &Scope::Root, &ask, &size).unwrap();
    assert_eq!(t.stages[0].frame, Some(FrameId::new("f_mine")));
    assert_eq!(t.stages[1].frame, Some(FrameId::new("f_kept")));
    assert_eq!(t.locked_frames, [FrameId::new("f_kept")]);
    let adds = t
        .ops
        .iter()
        .filter(|o| matches!(o, EditOp::AddFrame { .. }))
        .count();
    assert_eq!(adds, 1, "only Save gets a new frame");
    let mut s = session(d);
    apply(&mut s, &t);
    let after = s.snapshot();
    let l = after.scope_layout(&Scope::Root).unwrap();
    let mine = &l.frames[&FrameId::new("f_mine")];
    assert_eq!(
        (mine.title.as_str(), mine.color.as_str()),
        ("Load", "label6")
    );
    assert!(mine.holds(at(&after, "a")) && mine.holds(at(&after, "d")));
    assert_eq!(
        l.frames[&FrameId::new("f_kept")].rect,
        [850.0, 0.0, 400.0, 200.0],
        "a locked frame stays"
    );
}

#[test]
fn locked_nodes_stay_and_are_named() {
    let d = doc(json!({"nodes": {"b": {"pos": [900, 40], "locked": true}}}));
    let t = tidy(&d, &Scope::Root, &layout(Arrange::default()), &size).unwrap();
    assert_eq!(t.locked, [id("b")]);
    assert!(!t.moved.contains(&id("b")));
    let moves = Tidy {
        moves: vec![Move {
            ids: vec![id("b"), id("c")],
            by: Some([10.0, 0.0]),
            to: None,
        }],
        ..Tidy::default()
    };
    let t = tidy(&d, &Scope::Root, &moves, &size).unwrap();
    assert_eq!(
        (t.locked.as_slice(), t.moved.as_slice()),
        (&[id("b")][..], &[id("c")][..])
    );
    let mut s = session(d);
    apply(&mut s, &t);
    assert_eq!(at(&s.snapshot(), "b"), [900.0, 40.0]);
}

#[test]
fn a_selection_is_laid_out_where_it_was_and_the_rest_stays() {
    let d = doc(json!({}));
    let ask = layout(Arrange {
        nodes: vec![id("b"), id("c")],
        ..Arrange::default()
    });
    let t = tidy(&d, &Scope::Root, &ask, &size).unwrap();
    let mut s = session(d);
    apply(&mut s, &t);
    let after = s.snapshot();
    assert_eq!(
        (at(&after, "a"), at(&after, "d")),
        ([100.0, 100.0], [500.0, 500.0])
    );
    let (b, c) = (at(&after, "b"), at(&after, "c"));
    assert_eq!(
        [b[0].min(c[0]), b[1].min(c[1])],
        [300.0, 50.0],
        "from the selection's top-left (snapped)"
    );
    assert!(b[0] < c[0]);
}

#[test]
fn nodes_move_to_a_place_or_by_a_step_one_or_many() {
    let d = doc(json!({}));
    let ask = Tidy {
        moves: vec![
            Move {
                ids: vec![id("a")],
                to: Some([0.0, 0.0]),
                by: None,
            },
            Move {
                ids: vec![id("b"), id("c")],
                to: Some([1000.0, 1000.0]),
                by: None,
            },
            Move {
                ids: vec![id("d")],
                to: None,
                by: Some([-100.0, 25.0]),
            },
        ],
        ..Tidy::default()
    };
    let t = tidy(&d, &Scope::Root, &ask, &size).unwrap();
    let mut s = session(d);
    apply(&mut s, &t);
    let after = s.snapshot();
    assert_eq!(at(&after, "a"), [0.0, 0.0]);
    // The group's top-left corner (300, 40) lands at the place; they keep their places to each other.
    assert_eq!(
        (at(&after, "b"), at(&after, "c")),
        ([1600.0, 1000.0], [1000.0, 1660.0])
    );
    assert_eq!(at(&after, "d"), [400.0, 525.0]);
    let both = Tidy {
        moves: vec![Move {
            ids: vec![id("a")],
            to: Some([0.0, 0.0]),
            by: Some([1.0, 1.0]),
        }],
        ..Tidy::default()
    };
    assert!(tidy(&s.snapshot(), &Scope::Root, &both, &size).is_err());
    let twice = Tidy {
        moves: vec![Move {
            ids: vec![id("a")],
            by: Some([1.0, 1.0]),
            to: None,
        }],
        layout: Some(Arrange::default()),
        ..Tidy::default()
    };
    let e = tidy(&s.snapshot(), &Scope::Root, &twice, &size).unwrap_err();
    assert!(e.contains("both moved and laid out"), "{e}");
    let unknown = Tidy {
        moves: vec![Move {
            ids: vec![id("zz")],
            by: Some([1.0, 1.0]),
            to: None,
        }],
        ..Tidy::default()
    };
    assert_eq!(
        tidy(&d_clone(), &Scope::Root, &unknown, &size).unwrap_err(),
        "there is no node zz in root"
    );
}

fn d_clone() -> GraphDoc {
    doc(json!({}))
}

#[test]
fn what_a_bypassed_frame_does_to_its_nodes_never_changes() {
    let d = doc(
        json!({"frames": {"f_off": {"rect": [850, 0, 400, 200], "title": "Off", "color": "label2", "mode": "bypass"}}}),
    );
    // b sits in the bypassed frame; laid out with the others it would leave it.
    let e = tidy(&d, &Scope::Root, &layout(Arrange::default()), &size).unwrap_err();
    assert!(
        e.starts_with("this would move b")
            && e.contains("into or out of a bypassed or muted frame"),
        "{e}"
    );
    // Its own stage keeps it: the frame goes round it again.
    let ask = layout(Arrange {
        stages: vec![
            stage("", &["a", "d"]),
            stage("Off", &["b"]),
            stage("", &["c"]),
        ],
        ..Arrange::default()
    });
    let t = tidy(&d, &Scope::Root, &ask, &size).unwrap();
    assert_eq!(t.stages[1].frame, Some(FrameId::new("f_off")));
}

#[test]
fn a_title_must_be_a_name_a_file_can_have() {
    let ask = Tidy {
        title: Some("a/b".into()),
        ..Tidy::default()
    };
    assert!(tidy(&doc(json!({})), &Scope::Root, &ask, &size).is_err());
}

#[test]
fn over_a_template_only_the_arrangement_changes() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../examples/flux3-upsampler.graft"
    );
    let d = GraphDoc::load(&std::fs::read_to_string(path).unwrap()).unwrap();
    let all: Vec<&str> = d.nodes.keys().map(NodeId::as_str).collect();
    let (first, rest) = all.split_at(8);
    let (second, third) = rest.split_at(6);
    let ask = Tidy {
        layout: Some(Arrange {
            stages: vec![
                stage("Load", first),
                stage("Make", second),
                stage("Refine", third),
            ],
            ..Arrange::default()
        }),
        title: Some("Upsampled".into()),
        ..Tidy::default()
    };
    let est = |n: &NodeId| {
        estimate_size(
            d.node(&Scope::Root, n),
            d.scope_layout(&Scope::Root).and_then(|l| l.nodes.get(n)),
            None,
        )
    };
    let t = tidy(&d, &Scope::Root, &ask, &est).unwrap();
    assert!(t.ops.iter().all(|o| matches!(
        o,
        EditOp::MoveNodes { .. }
            | EditOp::AddFrame { .. }
            | EditOp::UpdateFrame { .. }
            | EditOp::SetMeta { .. }
    )));
    let mut s = session(d.clone());
    apply(&mut s, &t);
    let after = s.snapshot();
    assert_eq!(
        after.nodes, d.nodes,
        "links, inputs, modes, titles and types"
    );
    assert_eq!(
        (&after.interface, &after.subgraphs, &after.banks),
        (&d.interface, &d.subgraphs, &d.banks)
    );
    let links = |g: &GraphDoc| {
        g.links(&Scope::Root)
            .map(|(to, from)| (to, from.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(links(&after), links(&d));
    assert_eq!(after.frame_modes(&Scope::Root), d.frame_modes(&Scope::Root));
    assert_eq!(t.stages.iter().map(|s| s.nodes.len()).sum::<usize>(), 22);
    s.undo(Origin::System).unwrap();
    assert_eq!(*s.snapshot(), d);
}

#[test]
fn a_size_is_estimated_from_the_rows_without_the_canvas() {
    let l = NodeLayout {
        width: Some(400.0),
        ..NodeLayout::default()
    };
    assert_eq!(estimate_size(None, Some(&l), None)[0], 400.0);
    let collapsed = NodeLayout {
        collapsed: true,
        ..NodeLayout::default()
    };
    assert_eq!(
        estimate_size(None, Some(&collapsed), None)[1],
        graft_tokens::size(graft_tokens::Size::NodeTitleBand)
    );
    let tall = NodeLayout {
        height: Some(512.0),
        ..NodeLayout::default()
    };
    // The canvas rounds a card up to the grid (25): 272 wide, 512 tall.
    assert_eq!(estimate_size(None, Some(&tall), None), [275.0, 525.0]);
}
