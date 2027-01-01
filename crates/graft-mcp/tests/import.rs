//! A model file of the user's as an agent meets it: looked at, asked for, and found by a workflow's name. The files are
//! made up and a few bytes long.

mod common;

use common::Agent;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

fn lora(path: &Path, fill: u8) {
    let name = "lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight";
    let head =
        format!(r#"{{"{name}":{{"dtype":"F16","shape":[4,1280],"data_offsets":[0,10240]}}}}"#);
    let mut bytes = (head.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(head.as_bytes());
    bytes.resize(bytes.len() + 10240, fill);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

/// What the folder of models holds, hidden files too.
fn models(dir: &Path) -> Vec<PathBuf> {
    let all = std::fs::read_dir(dir.join("data/models")).into_iter();
    all.flatten().map(|e| e.unwrap().path()).collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn an_agent_looks_at_a_file_and_brings_nothing_in_by_itself() {
    let mut c = Agent::connect("import").await;
    let file = c.dir.join("downloads/soft.safetensors");
    lora(&file, 1);
    let seen = c.ok("import_model", json!({"path": file})).await;
    assert_eq!(c.structured.as_ref(), Some(&seen));
    assert_eq!(seen["found"]["kind"], "lora");
    assert_eq!(seen["found"]["arch"], "sdxl");
    assert_eq!(seen["name"], "soft.safetensors");
    assert_eq!(seen["folders"].as_array().unwrap().len(), 1);
    assert!(seen.get("taken").is_none() && seen.get("model").is_none());

    // Nobody is there to say yes.
    for how in ["copy", "move", "link"] {
        let (error, no) = c
            .call(
                "import_model",
                json!({"path": file, "how": how, "start": true}),
            )
            .await;
        assert!(
            error
                && no[0]
                    .as_str()
                    .unwrap()
                    .contains("Only the user can allow it"),
            "{no:?}"
        );
        assert!(c.structured.is_none());
    }
    assert!(file.is_file() && models(&c.dir).is_empty());

    // What is not a model and what is not there are told alike, without the path.
    let text = c.dir.join("downloads/diary.safetensors");
    std::fs::write(&text, "dear diary").unwrap();
    let mut said: Vec<Value> = Vec::new();
    for path in [
        text,
        c.dir.join("downloads/nothing.safetensors"),
        c.dir.join("data/model-index.json"),
    ] {
        let (error, no) = c.call("import_model", json!({"path": path})).await;
        assert!(error);
        said.push(Value::from(no));
    }
    assert!(said.iter().all(|s| *s == said[0]), "{said:?}");
    assert!(!said[0].to_string().contains("diary"));
}

#[tokio::test(flavor = "multi_thread")]
async fn list_models_resolves_a_name_and_looks_again() {
    let mut c = Agent::connect("resolve").await;
    lora(&c.dir.join("data/models/loras/soft light.safetensors"), 1);
    let ask = json!({"resolve": "loras/soft light.safetensors", "kind": "lora", "rescan": true});
    let exact = c.ok("list_models", ask).await;
    let row = |v: &Value| (v[0]["name"].clone(), v[0]["match"].clone());
    let name = json!("loras/soft light.safetensors");
    assert_eq!(row(&exact), (name.clone(), json!("exact")));
    let ask = json!({"resolve": "SoftLight_fp16.safetensors", "kind": "lora", "arch": "sdxl"});
    assert_eq!(
        row(&c.ok("list_models", ask).await),
        (name.clone(), json!("compatible"))
    );
    let ask = json!({"resolve": "SoftLight_fp16.safetensors", "limit": 1});
    assert_eq!(
        row(&c.ok("list_models", ask).await),
        (name, json!("similar"))
    );
    // Without them a row is as it was.
    let all = c.ok("list_models", json!({})).await;
    assert!(all[0].get("match").is_none());
}
