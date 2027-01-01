use crate::*;
use graft_types::{NodeId, PortName, SubgraphId};
use serde_json::{Value, json};

fn doc() -> GraphDoc {
    let load = |file: &str| json!({"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"value": {"path": file}}}});
    let call = json!({"type": "@sub/sg_a", "inputs": {}});
    let nested = json!({"type": "@sub/sg_b", "inputs": {}});
    let doc = json!({
        "format": "graft.graph", "version": 1, "id": "d", "meta": {"title": "One"},
        "nodes": {"n_a": call, "n_b": call, "n_c": load("in/x.png"), "n_d": load("in/x.png"), "n_e": load("y.png"),
            "n_map": {"type": "graft.flow@1.0/Map", "inputs": {}, "props": {"body": "sg_b", "over": ["x"]}}},
        "subgraphs": {
            "sg_a": {"title": "A", "inputs": [], "nodes": {"n_in": nested, "n_x": load("z.png")}, "outputs": []},
            "sg_b": {"title": "B", "inputs": [], "nodes": {"n_y": load("z.png")}, "outputs": []}
        }
    });
    GraphDoc::load(&doc.to_string()).unwrap()
}

fn problem(severity: Severity, code: &str, scope: &str, node: &str) -> Diagnostic {
    let scope: Scope = scope.parse().unwrap();
    let port = (!node.is_empty()).then(|| PortName::new("file"));
    serde_json::from_value(
        json!({"severity": severity, "code": code, "message": format!("{code} there"),
        "scope": scope, "node": (!node.is_empty()).then(|| NodeId::new(node)), "port": port}),
    )
    .unwrap()
}

fn named(doc: &GraphDoc, all: Vec<Diagnostic>) -> Vec<Diagnostic> {
    let mut all = Diagnostics(all);
    all.give_ids(doc);
    all.0
}

fn ids(all: &[Diagnostic]) -> Vec<&str> {
    all.iter().map(|d| d.id.as_deref().unwrap()).collect()
}

fn all() -> Vec<Diagnostic> {
    use Severity::*;
    vec![
        problem(Error, "file.missing", "root", "n_c"),
        problem(Error, "file.missing", "root", "n_d"),
        problem(Error, "file.missing", "root", "n_e"),
        problem(Error, "file.missing", "sg_a", "n_x"),
        problem(Error, "file.missing", "sg_b", "n_y"),
        problem(Error, "input.required", "root", "n_a"),
        problem(Warning, "port.unknown", "root", "n_b"),
        problem(Info, "migration.applied", "root", ""),
    ]
}

#[test]
fn an_id_lives_as_long_as_its_problem() {
    let mut doc = doc();
    let first = named(&doc, all());
    for id in ids(&first) {
        let tail = id.strip_prefix("p_").unwrap();
        assert!(
            tail.len() == 8 && tail.chars().all(|c| c.is_ascii_alphanumeric()),
            "{id}"
        );
    }
    // Another title, a changed value elsewhere, a reopen, another order of severity and words.
    doc.meta.title = "Two".into();
    doc.nodes.remove(&NodeId::new("n_map"));
    let doc = GraphDoc::load(&doc.to_json_pretty()).unwrap();
    let mut again = all();
    for d in &mut again {
        if d.node.is_some() {
            d.not_now("n_sw takes values.0");
            d.message = format!("said otherwise: {}", d.message);
        }
    }
    assert_eq!(ids(&named(&doc, again)), ids(&first));
    // Saving writes a shorter place for the same file; another file is another problem.
    let put = |file: &str| {
        let mut doc = doc.clone();
        let node = doc.node_mut(&Scope::Root, &NodeId::new("n_c")).unwrap();
        let value: Value = json!({"path": file});
        node.inputs
            .insert(PortName::new("file"), Input::Const { value });
        ids(&named(&doc, all()))[0].to_owned()
    };
    assert_eq!(put("/srv/pictures/x.png"), ids(&first)[0]);
    assert_eq!(put(r"C:\pictures\x.png"), ids(&first)[0]);
    assert_ne!(put("in/other.png"), ids(&first)[0]);
}

#[test]
fn equal_problems_are_counted() {
    let one = || problem(Severity::Error, "input.required", "root", "n_a");
    let all = named(&doc(), vec![one(), one()]);
    let [a, b] = ids(&all)[..] else { panic!() };
    assert_eq!(format!("{a}_2"), b);
}

#[test]
fn problems_with_one_cause_are_one_group() {
    let doc = doc();
    let all = named(&doc, all());
    let told = summarize(&doc, &all, Grouping::default());
    assert_eq!(
        (told.errors, told.warnings, told.infos, told.more_groups),
        (6, 1, 1, 0)
    );
    let of = |g: &ProblemGroup| (g.code.clone(), g.cause.clone(), g.count, g.calls);
    let file = |name: &str, n, calls| ("file.missing".to_owned(), Some(name.to_owned()), n, calls);
    let alone = |code: &str| (code.to_owned(), None, 1, 0);
    let groups: Vec<_> = told.groups.iter().map(of).collect();
    assert_eq!(
        groups[..2],
        [file("in/x.png", 2, 0), file("z.png", 2, 5)],
        "A twice; B in each A and in the Map"
    );
    assert_eq!(
        groups[2..],
        [
            file("y.png", 1, 0),
            alone("input.required"),
            alone("port.unknown"),
            alone("migration.applied")
        ]
    );
    let sub = |id: &str| Scope::Subgraph(SubgraphId::new(id));
    assert_eq!(told.groups[1].scopes, [sub("sg_a"), sub("sg_b")]);
    assert_eq!(told.groups[0].examples[0].id, all[0].id.clone().unwrap());
}

#[test]
fn what_somebody_looks_at_comes_first_and_a_limit_is_kept() {
    let doc = doc();
    let all = named(&doc, all());
    let near = [(Scope::Root, NodeId::new("n_b"))];
    let fresh = [all[5].id.clone().unwrap()];
    let how = Grouping {
        near: &near,
        fresh: &fresh,
        bytes: None,
    };
    let told = summarize(&doc, &all, how);
    let codes: Vec<&str> = told.groups.iter().map(|g| g.code.as_str()).collect();
    assert_eq!(
        codes[..3],
        ["port.unknown", "input.required", "file.missing"]
    );
    let short = summarize(
        &doc,
        &all,
        Grouping {
            bytes: Some(500),
            ..how
        },
    );
    let size = serde_json::to_string(&short.groups).unwrap().len();
    assert!(size <= 502 && !short.groups.is_empty(), "{size}");
    assert_eq!(short.groups.len() + short.more_groups, told.groups.len());
    assert_eq!(short.errors, 6, "what is cut is counted");
}
