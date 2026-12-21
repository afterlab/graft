//! Language models the user has already: found where they are, told from everything else, used in place.

use graft_assistant::models::{self, Choice, Fit, Pc};
use graft_core::{Config, LocalEngine, host::Card};
use serde_json::{Map, Value, json};
use std::path::Path;

fn file(path: &Path, tensors: &[(&str, &[u64])]) {
    let header: Map<String, Value> = tensors
        .iter()
        .map(|(name, shape)| {
            let meta = json!({"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]});
            ((*name).to_owned(), meta)
        })
        .collect();
    let text = Value::Object(header).to_string();
    let mut bytes = (text.len() as u64).to_le_bytes().to_vec();
    bytes.extend(text.as_bytes());
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn what_is_on_this_pc_is_listed_and_works_in_place() {
    let dir = std::env::temp_dir().join(format!("graft-own-models-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let models = dir.join("models");
    let layer = "model.layers.0.self_attn.q_norm.weight";
    let words = "model.embed_tokens.weight";
    let whole: &[(&str, &[u64])] = &[
        (words, &[151_936, 4_096]),
        (layer, &[128]),
        ("model.layers.35.mlp.up_proj.weight", &[1, 1]),
        ("model.norm.weight", &[4_096]),
        ("lm_head.weight", &[151_936, 4_096]),
    ];
    file(&models.join("text_encoders/qwen3-8b.safetensors"), whole);
    file(&models.join("my models/chat.safetensors"), whole);
    // A download of the list is shown there, not here; an encoder that cannot write is no model to talk to.
    file(&models.join("llm/qwen3.5-9b/other.safetensors"), whole);
    file(
        &models.join("text_encoders/encoder-only.safetensors"),
        &whole[..4],
    );
    let mut config = Config {
        data_dir: dir.join("data"),
        outputs_dir: dir.join("outputs"),
        ..Config::defaults()
    };
    config.models = serde_json::from_value(json!({"roots": [{"path": models}]})).unwrap();
    let engine = LocalEngine::start(config, true).unwrap();
    engine.scan_models().await.unwrap();
    let card = Card {
        name: "RTX".into(),
        total: 12 << 30,
    };
    let pc = Pc::with(vec![card], 32 << 30);
    let found = models::found(&engine, &pc);
    let mut names: Vec<String> = found
        .iter()
        .map(|f| f.path.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["chat.safetensors", "qwen3-8b.safetensors"]);
    for f in &found {
        assert_eq!((f.title.as_str(), f.sees), ("Qwen3 8B", false));
        assert!(matches!(f.fit, Fit::Card { .. }));
        let picked = models::pick(&Choice::File(f.path.clone()), &pc, &[]).unwrap();
        assert_eq!((&picked.file, picked.pictures.is_none()), (&f.path, true));
    }
    // What is here already never decides the recommended one.
    assert_eq!(pc.recommended().unwrap().id, "qwen3.5-9b-q8");
    let wrong = Choice::File(models.join("text_encoders/encoder-only.safetensors"));
    let why = models::pick(&wrong, &pc, &[]).unwrap_err();
    assert!(why.contains("without the part that writes text"), "{why}");
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
