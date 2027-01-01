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
fn without_stages_the_links_decide_the_columns_left_to_right() {
    let d = doc(json!({}));
    let t = tidy(&d, &Scope::Root, &layout(Arrange::default()), &size).unwrap();
    let names: Vec<Vec<&str>> = t
        .stages
        .iter()
        .map(|s| s.nodes.iter().map(NodeId::as_str).collect())
        .collect();
    // One stage, in columns by link depth: a, then b and d (d only feeds c: it stands just before it), then c.
    assert_eq!(names, [vec!["a", "b", "d", "c"]]);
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
        "the nodes of a column do not overlap: {b:?} {dd:?}"
    );
    assert!(
        a[0] + SIZE[0] < b[0] && b[0] + SIZE[0] < c[0],
        "each column right of the one it reads from"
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
    // a ends left of where the selection begins: nothing is in its way.
    let d = doc(json!({"nodes": {"a": {"pos": [0, 100]}}}));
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
        ([0.0, 100.0], [500.0, 500.0])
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
    // Laid out with the others b keeps its frame, and the answer says what it still does.
    let t = tidy(&d, &Scope::Root, &layout(Arrange::default()), &size).unwrap();
    let mut s = session(d.clone());
    apply(&mut s, &t);
    assert_eq!(
        s.snapshot().frame_modes(&Scope::Root),
        d.frame_modes(&Scope::Root)
    );
    assert_eq!(
        t.frames[0].why.as_deref(),
        Some("it is still bypassed, with the same nodes")
    );
    // Moved out of it alone it would run.
    let out = Tidy {
        moves: vec![Move {
            ids: vec![id("b")],
            to: Some([3000.0, 0.0]),
            by: None,
        }],
        ..Tidy::default()
    };
    let d = doc(
        json!({"nodes": {"d": {"pos": [860, 10]}}, "frames": {"f_off": {"rect": [850, 0, 400, 200], "title": "Off", "color": "label2", "mode": "bypass"}}}),
    );
    let e = tidy(&d, &Scope::Root, &out, &size).unwrap_err();
    assert!(
        e.starts_with("this would move b")
            && e.contains("into or out of a bypassed or muted frame"),
        "{e}"
    );
    // So would one of the two in another stage.
    let ask = layout(Arrange {
        stages: vec![stage("One", &["a", "b"]), stage("Two", &["c", "d"])],
        ..Arrange::default()
    });
    assert!(tidy(&d, &Scope::Root, &ask, &size).is_err());
    let d = doc(
        json!({"frames": {"f_off": {"rect": [850, 0, 400, 200], "title": "Off", "color": "label2", "mode": "bypass"}}}),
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

/// What is wrong with a layout once applied: a link inside a stage that does not run left to right (from the right
/// edge of its source to a column further right), a card on another, a frame that does not wrap exactly its stage, or
/// frames on each other.
fn problems(
    before: &GraphDoc,
    scope: &Scope,
    t: &Tidied,
    size: &dyn Fn(&NodeId) -> [f32; 2],
) -> (Vec<String>, [f32; 4]) {
    let mut s = session(before.clone());
    if !t.ops.is_empty() {
        apply(&mut s, t);
    }
    let after = s.snapshot();
    let l = after.scope_layout(scope).cloned().unwrap_or_default();
    let ids: Vec<&NodeId> = after.scope_nodes(scope).unwrap().keys().collect();
    let rect = |id: &NodeId| {
        let p = l.nodes.get(id).map_or([0.0, 0.0], |n| n.pos);
        let s = size(id);
        [p[0], p[1], s[0], s[1]]
    };
    let on = |a: [f32; 4], b: [f32; 4]| {
        a[0] < b[0] + b[2] && b[0] < a[0] + a[2] && a[1] < b[1] + b[3] && b[1] < a[1] + a[3]
    };
    let mut bad = Vec::new();
    for st in &t.stages {
        for (to, from) in after.links(scope) {
            if st.nodes.contains(&to.node) && st.nodes.contains(&from.node) && to.node != from.node
            {
                let (f, g) = (rect(&from.node), rect(&to.node));
                if f[0] + f[2] >= g[0] {
                    bad.push(format!(
                        "stage {:?}: {} -> {} runs right to left or in one column",
                        st.name, from.node, to.node
                    ));
                }
            }
        }
    }
    for (i, a) in ids.iter().enumerate() {
        for b in &ids[i + 1..] {
            if on(rect(a), rect(b)) {
                bad.push(format!("{a} on {b}"));
            }
        }
    }
    let framed: Vec<(&Laid, &Frame)> = t
        .stages
        .iter()
        .filter_map(|st| Some((st, &l.frames[st.frame.as_ref()?])))
        .collect();
    for (st, f) in &framed {
        let r = f.rect;
        for id in &ids {
            let n = rect(id);
            let inside = n[0] >= r[0]
                && n[1] >= r[1]
                && n[0] + n[2] <= r[0] + r[2]
                && n[1] + n[3] <= r[1] + r[3];
            match (st.nodes.contains(id), inside, on(n, r)) {
                (true, false, _) => bad.push(format!("{id} sticks out of frame {:?}", f.title)),
                (false, _, true) => bad.push(format!("{id} lies on frame {:?}", f.title)),
                _ => {}
            }
        }
    }
    for (i, (_, a)) in framed.iter().enumerate() {
        for (_, b) in &framed[i + 1..] {
            if on(a.rect, b.rect) {
                bad.push(format!("frame {:?} on frame {:?}", a.title, b.title));
            }
        }
    }
    let laid: Vec<[f32; 4]> = t
        .stages
        .iter()
        .flat_map(|s| &s.nodes)
        .map(|id| rect(id))
        .collect();
    let bounds = laid
        .into_iter()
        .chain(framed.iter().map(|(_, f)| f.rect))
        .reduce(|a, b| {
            let (x, y) = (a[0].min(b[0]), a[1].min(b[1]));
            [
                x,
                y,
                (a[0] + a[2]).max(b[0] + b[2]) - x,
                (a[1] + a[3]).max(b[1] + b[3]) - y,
            ]
        })
        .unwrap_or_default();
    (bad, bounds)
}

fn arranged(stages: Vec<Stage>, stages_as: StagesAs) -> Tidy {
    layout(Arrange {
        stages,
        stages_as,
        ..Arrange::default()
    })
}

#[test]
fn inside_a_stage_the_data_flows_left_to_right_and_stages_are_rows_or_columns() {
    // In: x → y → z and w → z; Out: z → v.
    let n = |inputs: serde_json::Value| json!({"type": "acme.demo@1.0/Blur", "inputs": inputs});
    let d = GraphDoc::load(
        &json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": {
            "x": n(json!({})), "w": n(json!({})),
            "y": n(json!({"image": {"from": "x:image"}})),
            "z": n(json!({"image": {"from": "y:image"}, "mask": {"from": "w:image"}})),
            "v": n(json!({"image": {"from": "z:image"}})),
            "u": n(json!({})),
        }, "layout": {"root": {"nodes": {"x": {"pos": [0, 900]}, "y": {"pos": [0, 600]}, "z": {"pos": [0, 300]},
            "w": {"pos": [0, 0]}, "v": {"pos": [0, 1200]}, "u": {"pos": [0, 1500]}}}}})
        .to_string(),
    )
    .unwrap();
    for how in [StagesAs::Rows, StagesAs::Columns] {
        let ask = arranged(
            vec![
                stage("In", &["z", "y", "x", "w"]),
                stage("Out", &["u", "v"]),
            ],
            how,
        );
        let t = tidy(&d, &Scope::Root, &ask, &size).unwrap();
        let (bad, _) = problems(&d, &Scope::Root, &t, &size);
        assert!(bad.is_empty(), "{how:?}: {bad:?}");
        let mut s = session(d.clone());
        apply(&mut s, &t);
        let after = s.snapshot();
        let p = |n: &str| at(&after, n);
        // x reads nothing, y reads x, z reads y: three columns. w only feeds z: just before it, beside y.
        assert!(p("x")[0] < p("y")[0] && p("y")[0] < p("z")[0], "{how:?}");
        assert_eq!(
            p("w")[0],
            p("y")[0],
            "{how:?}: an input stands next to what reads it"
        );
        // u has no link in its stage: the first column, beside v's.
        assert_eq!(p("u")[0], p("v")[0], "{how:?}");
        let l = after.scope_layout(&Scope::Root).unwrap();
        let rect = |k: usize| l.frames[t.stages[k].frame.as_ref().unwrap()].rect;
        let (a, b) = (rect(0), rect(1));
        match how {
            StagesAs::Rows => {
                assert!(a[1] + a[3] < b[1], "Out below In: {a:?} {b:?}");
                assert_eq!(a[0], b[0], "the bands start at one edge");
            }
            StagesAs::Columns => {
                assert!(a[0] + a[2] < b[0], "Out right of In: {a:?} {b:?}");
                assert_eq!(a[1], b[1], "the bands start at one top");
            }
        }
        assert_eq!(
            t.stages[0].nodes,
            [id("x"), id("y"), id("w"), id("z")],
            "{how:?}: reading order, column by column"
        );
    }
    let parsed: Arrange = serde_json::from_value(json!({"stages_as": "columns"})).unwrap();
    assert_eq!(parsed.stages_as, StagesAs::Columns);
    let plain: Arrange = serde_json::from_value(json!({})).unwrap();
    assert_eq!(plain.stages_as, StagesAs::Columns, "columns unless asked");
    let rows: Arrange = serde_json::from_value(json!({"stages_as": "rows"})).unwrap();
    assert_eq!(rows.stages_as, StagesAs::Rows, "rows when asked");
}

#[test]
fn a_column_is_ordered_to_keep_its_inputs_near_and_wires_uncrossed() {
    // Two chains given crossed: a1 → b1, a2 → b2, in one stage with b2 listed first.
    let n = |inputs: serde_json::Value| json!({"type": "acme.demo@1.0/Blur", "inputs": inputs});
    let d = GraphDoc::load(
        &json!({"format": "graft.graph", "version": 1, "id": "d", "nodes": {
            "a1": n(json!({})), "a2": n(json!({})),
            "b1": n(json!({"image": {"from": "a1:image"}})), "b2": n(json!({"image": {"from": "a2:image"}})),
        }})
        .to_string(),
    )
    .unwrap();
    let t = tidy(
        &d,
        &Scope::Root,
        &arranged(vec![stage("", &["b2", "a1", "b1", "a2"])], StagesAs::Rows),
        &size,
    )
    .unwrap();
    assert_eq!(t.stages[0].nodes, [id("a1"), id("a2"), id("b1"), id("b2")]);
}

/// Spaces past the end of a line take no line and no more: they once made the length of an empty word less than nothing.
#[test]
fn spaces_at_the_end_of_a_line_take_no_line() {
    use crate::arrange::wrapped_lines;
    assert_eq!(wrapped_lines("abcde   ", 5), 1);
    assert_eq!(wrapped_lines("abcde    fgh", 5), 2);
    assert_eq!(wrapped_lines("abcdefghijk ", 5), 3);
    assert_eq!(wrapped_lines("    ", 1), 1);
    assert_eq!(wrapped_lines("ab cd\n\nabcde f", 5), 4);
}

/// The 23 nodes of the template h3-regenerate-2k in three named stages.
fn template_in_stages() -> (GraphDoc, Vec<Stage>) {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/templates/h3-regenerate-2k.graft"
    );
    let d = GraphDoc::load(&std::fs::read_to_string(path).unwrap()).unwrap();
    let stages = vec![
        stage(
            "First pass",
            &[
                "n_model", "n_te", "n_seed", "n_latent", "n_pos", "n_lora", "n_keep", "n_shift",
                "n_sample",
            ],
        ),
        stage(
            "Upscale",
            &[
                "n_vae", "n_split1", "n_clip1", "n_up", "n_upclip", "n_encode", "n_join",
            ],
        ),
        stage(
            "Refine and save",
            &[
                "n_avae",
                "n_refine",
                "n_split",
                "n_decode",
                "n_adecode",
                "n_clip",
                "n_save",
            ],
        ),
    ];
    assert_eq!(d.nodes.len(), 23);
    (d, stages)
}

fn estimated(d: &GraphDoc, scope: &Scope) -> impl Fn(&NodeId) -> [f32; 2] {
    move |n: &NodeId| {
        estimate_size(
            d.node(scope, n),
            d.scope_layout(scope).and_then(|l| l.nodes.get(n)),
            None,
        )
    }
}

#[test]
fn a_template_reads_left_to_right_in_rows_and_in_columns() {
    let (d, stages) = template_in_stages();
    let est = estimated(&d, &Scope::Root);
    for how in [StagesAs::Rows, StagesAs::Columns] {
        let t = tidy(&d, &Scope::Root, &arranged(stages.clone(), how), &est).unwrap();
        assert_eq!(t.stages.iter().map(|s| s.nodes.len()).sum::<usize>(), 23);
        let (bad, bounds) = problems(&d, &Scope::Root, &t, &est);
        assert!(bad.is_empty(), "{how:?}: {bad:#?}");
        if how == StagesAs::Rows {
            assert!(bounds[2] > bounds[3], "rows: wider than tall: {bounds:?}");
        }
    }
}

/// Every workflow Graft ships, each scope, laid out by its links and in three named stages (the nodes in turn), as
/// rows and as columns: links inside a stage run left to right, no card on another, frames wrap their stage.
#[test]
fn every_shipped_workflow_reads_left_to_right_in_its_stages() {
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|e| e == "graft") {
                out.push(p);
            }
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut files = Vec::new();
    walk(&root.join("examples"), &mut files);
    walk(&root.join("assets/templates"), &mut files);
    for p in std::fs::read_dir(root.join("python/plugins"))
        .unwrap()
        .flatten()
    {
        walk(&p.path().join("examples"), &mut files);
    }
    assert!(
        files.len() > 200,
        "found only {} shipped graphs",
        files.len()
    );
    let (mut laid, mut bad) = (0, Vec::new());
    for file in &files {
        let d = GraphDoc::load(&std::fs::read_to_string(file).unwrap()).unwrap();
        let mut scopes = vec![Scope::Root];
        scopes.extend(d.subgraphs.keys().map(|s| Scope::Subgraph(s.clone())));
        for scope in scopes {
            let est = estimated(&d, &scope);
            let ids: Vec<&str> = d
                .scope_nodes(&scope)
                .unwrap()
                .keys()
                .map(NodeId::as_str)
                .collect();
            let third = ids.len().div_ceil(3).max(1);
            let named: Vec<Stage> = ids
                .chunks(third)
                .zip(["One", "Two", "Three"])
                .map(|(nodes, name)| stage(name, nodes))
                .collect();
            for how in [StagesAs::Rows, StagesAs::Columns] {
                let by_links = layout(Arrange {
                    stages_as: how,
                    ..Arrange::default()
                });
                for ask in [by_links, arranged(named.clone(), how)] {
                    // A layout that would change what a bypassed or muted frame holds is refused.
                    let Ok(t) = tidy(&d, &scope, &ask, &est) else {
                        continue;
                    };
                    laid += 1;
                    let (problems, _) = problems(&d, &scope, &t, &est);
                    bad.extend(
                        problems
                            .into_iter()
                            .map(|p| format!("{} {scope} {how:?}: {p}", file.display())),
                    );
                }
            }
        }
    }
    assert!(laid > 800, "laid out only {laid} graphs");
    assert!(
        bad.is_empty(),
        "{} problems:\n{}",
        bad.len(),
        bad.join("\n")
    );
}
