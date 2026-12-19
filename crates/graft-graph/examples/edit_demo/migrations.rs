use super::*;

pub fn run() {
    banner("9. diagnostics the document can raise");
    let bad: GraphDoc =
        GraphDoc::from_json(include_str!("../fixtures/diagnostics.graft")).expect("fixture doc");
    let (bs, report) = support::session(bad);
    println!(
        "   {} diagnostics from loading the fixture graph",
        report.diagnostics.0.len()
    );
    report.diagnostics.0.iter().for_each(show_diag);
    let codes: std::collections::BTreeSet<&str> = report
        .diagnostics
        .0
        .iter()
        .map(|d| d.code.as_str())
        .collect();
    println!(
        "   codes covered: {}",
        codes.into_iter().collect::<Vec<_>>().join(" ")
    );
    drop(bs);

    banner("10. declarative migrations on load");
    let old =
        GraphDoc::from_json(include_str!("../fixtures/migration.graft")).expect("fixture doc");
    println!("   before: {}", j(&old.nodes[&n("n_blur")]));
    let (ms, report) = support::session(old);
    println!("   after:  {}", j(&ms.snapshot().nodes[&n("n_blur")]));
    println!(
        "   migrated {:?}; dirty {}",
        report
            .migrated
            .iter()
            .map(|m| format!("{}/{} from {}", m.scope, m.node, m.from))
            .collect::<Vec<_>>(),
        ms.is_dirty()
    );
    report.diagnostics.0.iter().for_each(show_diag);
}
