//! Every template is checked as it was: `GRAFT_PROBLEMS=<file> cargo test -p graft-core --test same_problems` compares with
//! another commit. The first run writes the file; a later one fails for an error a template did not have.

use graft_core::{
    Config, EngineApi, GraphSource, LocalEngine,
    graph::{GraphDoc, Severity},
};
use std::{collections::BTreeMap, path::Path};

#[tokio::test(flavor = "multi_thread")]
async fn no_template_has_a_new_error() {
    let root = std::env::temp_dir().join(format!("graft-same-problems-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let config = Config {
        data_dir: root.join("data"),
        outputs_dir: root.join("out"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, true).unwrap();
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/templates");
    let mut now: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "graft") {
            continue;
        }
        let graph = GraphDoc::load(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let found = engine.validate(GraphSource::Graph { graph }).await.unwrap();
        let errors = found.0.iter().filter(|d| d.severity == Severity::Error);
        let mut errors: Vec<String> = errors
            .map(|d| format!("{} {} {:?} {:?}", d.code, d.scope, d.node, d.port))
            .collect();
        errors.sort();
        // A template needs models this PC may lack, and now and then a file of the user's; nothing else is wrong with it.
        let known = [
            "model.missing",
            "file.missing",
            "input.required",
            "type.arch",
        ];
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        for e in &errors {
            assert!(known.iter().any(|k| e.starts_with(k)), "{name}: {e}");
        }
        now.insert(name, errors);
    }
    assert!(now.len() > 50, "{} templates", now.len());
    println!(
        "{} templates, {} errors",
        now.len(),
        now.values().map(Vec::len).sum::<usize>()
    );
    if let Ok(file) = std::env::var("GRAFT_PROBLEMS") {
        match std::fs::read_to_string(&file) {
            Ok(before) => {
                let before: BTreeMap<String, Vec<String>> = serde_json::from_str(&before).unwrap();
                for (name, errors) in &now {
                    let new: Vec<_> = errors
                        .iter()
                        .filter(|e| !before[name].contains(e))
                        .collect();
                    assert!(
                        new.is_empty() && errors.len() <= before[name].len(),
                        "{name}: {new:?}"
                    );
                }
                println!("compared with {file}");
            }
            Err(_) => std::fs::write(file, serde_json::to_string(&now).unwrap()).unwrap(),
        }
    }
    let _ = std::fs::remove_dir_all(&root);
}
