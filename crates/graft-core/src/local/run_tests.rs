//! What a run of a workflow saved by an alpha is given.

use super::*;
use crate::{Config, DocSource};
use serde_json::{Value, json};

struct Home(PathBuf);

impl Home {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-run-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Home(dir)
    }

    fn engine(&self) -> Arc<LocalEngine> {
        let config = Config {
            data_dir: self.0.join("data"),
            outputs_dir: self.0.join("outputs"),
            ..Config::defaults()
        };
        LocalEngine::start(config, true).unwrap()
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Krea 2 Raw as alpha.7 saved it, with its scale as a recipe field.
fn saved() -> Value {
    json!({
        "format": "graft.graph", "version": 1, "id": "old",
        "nodes": {
            "n_model": {"type": "graft.core@1.1/LoadKrea2Model", "inputs": {}},
            "n_base": {"type": "graft.core@1.1/Sampler", "inputs": {"model": {"from": "n_model:model"}, "cfg": {"value": 3.5}}}
        },
        "interface": {"inputs": [{"name": "guidance", "type": "Float", "default": 3.5, "bind": ["n_base:cfg"]}]}
    })
}

fn cfg(graph: &GraphDoc) -> Value {
    serde_json::to_value(graph).unwrap()["nodes"]["n_base"]["inputs"]["cfg"]["value"].clone()
}

#[test]
fn what_a_run_gives_a_workflow_of_an_alpha_is_in_the_numbers_of_the_file() {
    let home = Home::new("given");
    let engine = home.engine();
    let given = |source| {
        let parts = RunRequestParts {
            inputs: BTreeMap::from([(graft_types::PortName::new("guidance"), json!(0))]),
            set: vec![("n_base:cfg".into(), json!(2.5))],
            targets: Targets::AllOutputs,
            inner: Vec::new(),
        };
        let source = engine.source_graph(&source).unwrap();
        let input = engine.compile_input(source, &parts).unwrap();
        let guidance = input.inputs.values().next().cloned().unwrap();
        (cfg(&input.graph), guidance, input.set[0].1.clone())
    };
    let graph: GraphDoc = serde_json::from_value(saved()).unwrap();
    assert_eq!(
        given(GraphSource::graph(graph)),
        (json!(4.5), json!(1), json!(3.5))
    );
    // Opened it has the numbers of now, and a run of it is given those.
    let path = home.0.join("old.graft");
    std::fs::write(&path, saved().to_string()).unwrap();
    let doc = engine.open(DocSource::Path { path }).unwrap();
    assert_eq!(
        given(GraphSource::Doc { doc }),
        (json!(4.5), json!(0), json!(2.5))
    );
}

#[test]
fn a_picture_an_alpha_saved_opens_with_what_it_meant() {
    let home = Home::new("picture");
    let engine = home.engine();
    let path = home.0.join("old.png");
    let sample = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/input/mask.png");
    std::fs::copy(sample, &path).unwrap();
    graft_engine::png_meta::embed(&path, &[("graft.graph", &saved().to_string())]).unwrap();
    let doc = engine.open(DocSource::Path { path }).unwrap();
    assert_eq!(cfg(&engine.graph_of(&doc).unwrap().1), 4.5);
}
