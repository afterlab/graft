use super::{
    problems::{First, told},
    *,
};
use graft_core::graph::{Scope, Severity};
use graft_core::types::NodeId;

fn one(code: &str, id: usize, severity: Severity) -> Diagnostic {
    let d = json!({
        "severity": severity,
        "code": code,
        "scope": "root",
        "node": format!("n_{code}_{id}"),
        "message": format!("{code} is wrong at {id}"),
        "id": format!("p_{code}_{id}"),
    });
    serde_json::from_value(d).unwrap()
}

/// What the user looks at, then what the last edit made, then the errors by their number, then warnings.
#[test]
fn groups_come_in_the_order_of_what_they_mean_to_the_user() {
    let mut all: Vec<Diagnostic> = (0..50).map(|i| one("many", i, Severity::Error)).collect();
    all.extend((0..90).map(|i| one("soft", i, Severity::Warning)));
    all.extend((0..5).map(|i| one("few", i, Severity::Error)));
    all.extend((0..3).map(|i| one("fresh", i, Severity::Error)));
    all.extend((0..2).map(|i| one("near", i, Severity::Error)));
    let doc = json!({"format": "graft.graph", "version": 1, "id": "g", "meta": {"title": "x"}, "nodes": {}});
    let doc = GraphDoc::load(&doc.to_string()).unwrap();
    let near = [(Scope::Root, NodeId::new("n_near_1"))].into();
    let first = First {
        near: &near,
        fresh: &["p_fresh_2".to_owned()],
    };
    let said = told(&doc, &all, &first, 1_500);
    assert!(said.len() <= 1_500, "{}: {said}", said.len());
    let heads: Vec<&str> = (said.lines())
        .map(|l| l.split(" in ").next().unwrap())
        .collect();
    let order = [
        "2 problems near",
        "3 problems fresh",
        "50 problems many",
        "5 problems few",
        "90 warnings soft",
    ];
    assert_eq!(heads, order, "{said}");
    assert!(
        said.contains("n_many_0: many is wrong at 0 [p_many_0]; n_many_1 [p_many_1]"),
        "{said}"
    );
    // Less room: the last are only counted, and it is said how to see them.
    for bytes in [200, 300, 400] {
        let said = told(&doc, &all, &first, bytes);
        assert!(said.len() <= bytes, "{bytes}: {} {said}", said.len());
        assert!(said.starts_with("2 problems near"), "{said}");
        let last = said.lines().last().unwrap();
        assert!(
            last.contains("90 soft") && last.contains("validate_graph"),
            "{said}"
        );
    }
    // Few enough: each in its line.
    assert_eq!(
        told(&doc, &all[..1], &first, 1_500),
        "problem: n_many_0: many is wrong at 0\n"
    );
}
