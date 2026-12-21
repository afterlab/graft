use super::*;

type Tensor<'a> = (&'a str, &'a [u64]);

/// A GGUF file of nothing but its header.
pub(in crate::models) fn gguf(path: &Path, arch: &str, name: &str, tensors: &[Tensor]) {
    let text = |b: &mut Vec<u8>, s: &str| {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    };
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend(2u64.to_le_bytes());
    for (key, value) in [("general.architecture", arch), ("general.name", name)] {
        text(&mut b, key);
        b.extend(8u32.to_le_bytes());
        text(&mut b, value);
    }
    for (name, shape) in tensors {
        text(&mut b, name);
        b.extend((shape.len() as u32).to_le_bytes());
        shape.iter().rev().for_each(|d| b.extend(d.to_le_bytes()));
        b.extend(2u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
    }
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, b).unwrap();
}

/// The same for safetensors; the tensors have no data.
fn safetensors(path: &Path, tensors: &[Tensor]) {
    let map: std::collections::BTreeMap<&str, serde_json::Value> = tensors
        .iter()
        .map(|(n, shape)| {
            let v = serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [0, 0]});
            (*n, v)
        })
        .collect();
    let json = serde_json::to_vec(&map).unwrap();
    let mut b = (json.len() as u64).to_le_bytes().to_vec();
    b.extend(json);
    std::fs::write(path, b).unwrap();
}

struct Folder(PathBuf);

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn folder(name: &str) -> Folder {
    let dir = std::env::temp_dir().join(format!("graft-language-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    Folder(dir)
}

#[test]
fn the_files_of_the_list_are_told_by_their_headers() {
    let dir = folder("gguf");
    let model = dir.0.join("m/model.gguf");
    let last = |n: usize| format!("blk.{n}.attn_norm.weight");
    for (arch, name, hidden, layers, head, title) in [
        ("qwen35", "Qwen3.8-27B", 5120, 65, true, "Qwen3.8 27B"),
        ("qwen35", "Qwen3.5-9B", 4096, 32, true, "Qwen3.5 9B"),
        ("qwen35", "", 2560, 32, false, "Qwen3.5 4B"),
        ("qwen3vl", "", 4096, 36, true, "Qwen3-VL 8B"),
        ("qwen3", "", 2560, 36, false, "Qwen3 4B"),
        ("qwen4exp", "Qwen4-35B-A3B", 2048, 41, true, "Qwen4 35B A3B"),
        ("qwen4exp", "", 2048, 41, true, "Qwen4 35B-A3B"),
        ("gemma4", "", 3840, 48, false, "Gemma 4 12B"),
    ] {
        let last = last(layers - 1);
        let mut tensors: Vec<Tensor> = vec![("token_embd.weight", &[248_320, 0]), (&last, &[1])];
        let embed = [248_320, hidden];
        tensors[0].1 = &embed;
        if head {
            tensors.push(("output.weight", &embed));
        }
        gguf(&model, arch, name, &tensors);
        let found = language_model(&model).unwrap();
        assert_eq!((found.title.as_str(), found.sees), (title, false));
    }
}

#[test]
fn the_picture_part_beside_a_model_is_found_by_its_width() {
    let dir = folder("pictures");
    let model = dir.0.join("model.gguf");
    let embed: Tensor = ("token_embd.weight", &[248_320, 2560]);
    gguf(&model, "qwen35", "", &[embed]);
    let part = |name: &str, width: u64| {
        let shape = [width, 4096];
        gguf(&dir.0.join(name), "clip", "", &[("mm.2.weight", &shape)]);
    };
    part("mmproj-9B.gguf", 4096);
    assert_eq!(language_model(&model).unwrap().pictures, None);
    part("mmproj-BF16.gguf", 2560);
    let found = language_model(&model).unwrap();
    assert!(found.sees);
    assert_eq!(found.pictures, Some(dir.0.join("mmproj-BF16.gguf")));
    let why = language_model(&dir.0.join("mmproj-BF16.gguf")).unwrap_err();
    assert!(why.contains("picture part"), "{why}");
}

#[test]
fn gemmas_release_is_told_by_its_shapes_and_its_picture_part_by_its_projection() {
    let dir = folder("gemma");
    let model = dir.0.join("gemma-4-12b-it-qat-q4_0.gguf");
    let last = "blk.47.attn_norm.weight";
    gguf(
        &model,
        "gemma4",
        "Hf",
        &[("token_embd.weight", &[262_144, 3840]), (last, &[3840])],
    );
    let part = |name: &str, width: u64| {
        let shape = [width, width];
        gguf(
            &dir.0.join(name),
            "clip",
            "Hf",
            &[("mm.input_projection.weight", &shape)],
        );
    };
    part("mmproj-other.gguf", 4096);
    let found = language_model(&model).unwrap();
    assert_eq!((found.title.as_str(), found.sees), ("Gemma 4 12B", false));
    part("mmproj-gemma-4-12b-it-qat-q4_0.gguf", 3840);
    let found = language_model(&model).unwrap();
    let beside = dir.0.join("mmproj-gemma-4-12b-it-qat-q4_0.gguf");
    assert_eq!((found.sees, found.pictures), (true, Some(beside)));
    let file = dir.0.join("gemma.safetensors");
    let prefix = "model.language_model.";
    let names = [
        "embed_tokens.weight",
        "layers.0.layer_scalar",
        "layers.47.x",
        "norm.weight",
    ]
    .map(|n| format!("{prefix}{n}"));
    let shapes: [&[u64]; 4] = [&[262_144, 3840], &[1], &[1], &[3840]];
    let mut tensors: Vec<Tensor> = names.iter().map(String::as_str).zip(shapes).collect();
    tensors.push(("model.embed_vision.patch_dense.weight", &[3840, 6912]));
    safetensors(&file, &tensors);
    let found = language_model(&file).unwrap();
    assert_eq!((found.title.as_str(), found.sees), ("Gemma 4 12B", true));
}

#[test]
fn qwen4_is_told_by_its_hyper_connections_and_sees_with_the_part_beside_it() {
    let dir = folder("qwen4");
    let model = dir.0.join("model.gguf");
    let words: &[u64] = &[248_320, 2048];
    let ahead: Tensor = ("blk.40.nextn.eh_proj.weight", &[2048, 4096]);
    gguf(
        &model,
        "qwen4exp",
        "",
        &[
            ("token_embd.weight", words),
            ("output.weight", words),
            ahead,
        ],
    );
    gguf(
        &dir.0.join("mmproj-model.gguf"),
        "clip",
        "",
        &[("mm.2.weight", &[2048, 4608])],
    );
    let found = language_model(&model).unwrap();
    assert_eq!((found.title.as_str(), found.sees), ("Qwen4 35B-A3B", true));
    assert_eq!(found.pictures, Some(dir.0.join("mmproj-model.gguf")));
    // The release: the text model under model.language_model., its last norm in the last mixer of the streams.
    let file = dir.0.join("model.safetensors");
    let names = [
        "embed_tokens.weight",
        "layers.0.attn_hyper_connection.hc_norm.weight",
        "layers.0.linear_attn.A_log",
        "layers.39.x",
        "hyper_connection_mixer.hc_norm.weight",
    ]
    .map(|n| format!("model.language_model.{n}"));
    let shapes: [&[u64]; 5] = [words, &[8192], &[32], &[1], &[8192]];
    let mut tensors: Vec<Tensor> = names.iter().map(String::as_str).zip(shapes).collect();
    tensors.push(("lm_head.weight", words));
    tensors.push((
        "model.visual.patch_embed.proj.weight",
        &[1152, 3, 2, 16, 16],
    ));
    safetensors(&file, &tensors);
    let found = language_model(&file).unwrap();
    assert_eq!((found.title.as_str(), found.sees), ("Qwen4 35B-A3B", true));
    tensors.retain(|(n, _)| *n != "lm_head.weight");
    safetensors(&file, &tensors);
    let why = language_model(&file).unwrap_err();
    assert!(why.contains("without the part that writes text"), "{why}");
}

#[test]
fn single_files_of_picture_models_count_when_they_can_write() {
    let dir = folder("safetensors");
    let file = dir.0.join("encoder.safetensors");
    let layers = |prefix: &str, hidden: u64, n: usize, rest: &[&str]| {
        let mut names = vec![
            (
                format!("{prefix}embed_tokens.weight"),
                vec![151_936, hidden],
            ),
            (
                format!("{prefix}layers.0.self_attn.q_norm.weight"),
                vec![128],
            ),
            (format!("{prefix}layers.{}.x", n - 1), vec![1]),
        ];
        names.extend(rest.iter().map(|r| ((*r).to_owned(), vec![1])));
        let tensors: Vec<Tensor> = names.iter().map(|(n, s)| (n.as_str(), &s[..])).collect();
        safetensors(&file, &tensors);
        language_model(&file)
    };
    let vl = "model.language_model.";
    let sees = "model.visual.patch_embed.proj.weight";
    let norm = "model.language_model.norm.weight";
    let whole = layers(vl, 4096, 36, &[sees, norm, "lm_head.weight"]).unwrap();
    assert_eq!((whole.title.as_str(), whole.sees), ("Qwen3-VL 8B", true));
    // Z-Image's encoder: the release ties its output to the word table.
    let small = layers("model.", 2560, 36, &["model.norm.weight"]).unwrap();
    assert_eq!((small.title.as_str(), small.sees), ("Qwen3 4B", false));
    // Without the output layer, and MiniMax H3's, which stops after 50 of its 64 layers.
    for why in [
        layers(vl, 4096, 36, &[sees, norm]).unwrap_err(),
        layers(vl, 5120, 50, &[sees]).unwrap_err(),
    ] {
        assert!(why.contains("without the part that writes text"), "{why}");
    }
}

#[test]
fn any_other_file_is_refused_with_what_it_is() {
    let dir = folder("wrong");
    let refused = |name: &str| language_model(&dir.0.join(name)).unwrap_err();
    std::fs::write(dir.0.join("notes.txt"), "hello").unwrap();
    assert!(refused("notes.txt").contains(".gguf and .safetensors"));
    std::fs::write(dir.0.join("cut.gguf"), "GG").unwrap();
    assert!(refused("cut.gguf").starts_with("cut.gguf cannot be read"));
    assert!(refused("gone.gguf").contains("cannot be read"));
    let embed: Tensor = ("token_embd.weight", &[32_000, 4096]);
    gguf(&dir.0.join("l.gguf"), "llama", "Llama-3-8B", &[embed]);
    let why = refused("l.gguf");
    assert!(
        why.starts_with("l.gguf is Llama-3-8B.") && why.contains("Qwen3.5"),
        "{why}"
    );
    safetensors(
        &dir.0.join("clip_l.safetensors"),
        &[
            (
                "text_model.embeddings.token_embedding.weight",
                &[49_408, 768],
            ),
            ("text_model.encoder.layers.0.x", &[1]),
        ],
    );
    assert!(refused("clip_l.safetensors").contains("text encoder for pictures"));
    let vae: Tensor = ("decoder.conv_in.weight", &[512, 4, 3, 3]);
    safetensors(&dir.0.join("vae.safetensors"), &[vae]);
    assert!(refused("vae.safetensors").contains("a VAE"));
}
