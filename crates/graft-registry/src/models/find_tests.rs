use super::*;
use crate::models::ModelRoot;

/// A safetensors file with these tensors; the zeros after the header are `extra` longer than they need.
pub(crate) fn safetensors(path: &Path, tensors: &[(&str, &[u64])], extra: u8) {
    let mut header = serde_json::Map::new();
    let mut at = 0u64;
    for (name, shape) in tensors {
        let bytes = shape.iter().product::<u64>() * 2;
        header.insert(
            (*name).to_owned(),
            serde_json::json!({"dtype": "F16", "shape": shape, "data_offsets": [at, at + bytes]}),
        );
        at += bytes;
    }
    let text = serde_json::Value::Object(header).to_string();
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(text.as_bytes());
    out.resize(out.len() + at as usize, extra);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, out).unwrap();
}

/// A LoRA for SDXL (its text encoder width says so).
pub(crate) fn lora(path: &Path, fill: u8) {
    safetensors(
        path,
        &[
            (
                "lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight",
                &[4, 1280],
            ),
            (
                "lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k.lora_down.weight",
                &[4, 2048],
            ),
            (
                "lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k.lora_up.weight",
                &[640, 4],
            ),
        ],
        fill,
    );
}

struct Home(PathBuf);

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn registry(name: &str, files: &[(&str, u8)]) -> (Home, ModelRegistry) {
    let dir = std::env::temp_dir().join(format!("graft-find-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    for root in ["one", "two"] {
        std::fs::create_dir_all(dir.join(root)).unwrap();
    }
    for (file, fill) in files {
        match file.ends_with(".safetensors") {
            true => lora(&dir.join(file), *fill),
            false => {
                let path = dir.join(file);
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, [*fill; 9]).unwrap();
            }
        }
    }
    let root = |name: &str| ModelRoot {
        path: dir.join(name),
        layout: RootLayout::Comfy,
        read_only: true,
    };
    let reg = ModelRegistry::open(vec![root("one"), root("two")], dir.join("index.json")).unwrap();
    reg.scan().unwrap();
    (Home(dir), reg)
}

fn found(reg: &ModelRegistry, name: &str, kind: &str, arch: &str) -> Vec<(String, ModelMatch)> {
    let some = |s: &str| (!s.is_empty()).then(|| s.to_owned());
    let q = ModelQuery {
        kind: some(kind),
        arch: some(arch),
        ..ModelQuery::default()
    };
    let all = reg.find(name, &q).into_iter();
    all.map(|(e, fits)| (e.name, fits)).collect()
}

#[test]
fn a_name_finds_the_exact_file_then_those_like_it() {
    use ModelMatch::*;
    let (_home, reg) = registry(
        "kinds",
        &[
            ("one/loras/soft-light_v2.safetensors", 0),
            ("one/loras/other_style.safetensors", 1),
            ("one/upscale_models/soft light v2.pth", 2),
        ],
    );
    let own = "loras/soft-light_v2.safetensors";
    let pth = "upscale_models/soft light v2.pth";
    let is = |name: &str, kind: &str, arch: &str, want: &[(&str, ModelMatch)]| {
        let want: Vec<_> = want.iter().map(|(n, m)| ((*n).to_owned(), *m)).collect();
        assert_eq!(found(&reg, name, kind, arch), want, "{name} {kind} {arch}");
    };
    is(own, "lora", "sdxl", &[(own, Exact), (pth, Similar)]);
    is(own, "", "", &[(own, Exact), (pth, Similar)]);
    is(
        "loras\\soft-light_v2.safetensors",
        "lora",
        "",
        &[(own, Exact), (pth, Similar)],
    );
    // Another folder, another way to write it, another precision: of the same family and kind it may do.
    for near in ["soft-light_v2.safetensors", "x/SoftLight v2 fp16.gguf"] {
        is(near, "lora", "sdxl", &[(own, Compatible), (pth, Similar)]);
        // Nobody said which family.
        is(near, "lora", "", &[(own, Similar), (pth, Similar)]);
    }
    // The name is there, of another kind or family.
    is(own, "vae", "", &[(own, Similar), (pth, Similar)]);
    is(own, "lora", "flux1", &[(own, Similar), (pth, Similar)]);
    is("something else", "lora", "sdxl", &[]);
}

#[test]
fn content_is_exact_and_two_files_of_one_name_are_not() {
    let name = "loras/a.safetensors";
    let (home, reg) = registry(
        "hash",
        &[
            ("one/loras/a.safetensors", 0),
            ("two/loras/a.safetensors", 1),
        ],
    );
    let kinds = |reg: &ModelRegistry| -> Vec<ModelMatch> {
        let all = found(reg, name, "lora", "sdxl").into_iter();
        all.map(|(_, fits)| fits).collect()
    };
    assert_eq!(kinds(&reg), [ModelMatch::Compatible; 2]);
    let hash = reg
        .hash_now(&home.0.join("one/loras/a.safetensors"))
        .unwrap();
    reg.hash_now(&home.0.join("two/loras/a.safetensors"))
        .unwrap();
    assert_eq!(kinds(&reg), [ModelMatch::Compatible; 2]);
    let same = found(&reg, hash.as_str(), "vae", "");
    assert_eq!(same, [(name.to_owned(), ModelMatch::Exact)]);
    assert!(found(&reg, &"0".repeat(64), "", "").is_empty());

    // Two copies of one file are one answer, once their content is known.
    let (home, reg) = registry(
        "copies",
        &[
            ("one/loras/a.safetensors", 0),
            ("two/loras/a.safetensors", 0),
        ],
    );
    assert_eq!(kinds(&reg), [ModelMatch::Compatible; 2]);
    for root in ["one", "two"] {
        reg.hash_now(&home.0.join(root).join(name)).unwrap();
    }
    assert_eq!(kinds(&reg), [ModelMatch::Exact; 2]);
}

#[test]
fn a_file_says_what_it_is_before_it_is_in_a_folder() {
    let (home, reg) = registry("look", &[("one/x.txt", 0)]);
    let path = home.0.join("new.safetensors");
    lora(&path, 0);
    let Looked::Is(d) = reg.look_at(&path, None) else {
        panic!("a model")
    };
    assert_eq!(d.kind.as_str(), "lora");
    assert_eq!(d.arch.as_ref().map(ArchId::as_str), Some("sdxl"));
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
    assert!(matches!(reg.look_at(&path, None), Looked::Cut));
    std::fs::write(&path, "a letter to a friend, in the wrong place").unwrap();
    assert!(!matches!(reg.look_at(&path, None), Looked::Is(_)));
    assert!(matches!(
        reg.look_at(&home.0.join("one/x.txt"), None),
        Looked::NoModel
    ));
    // A pickle file is not opened: it need not even be there.
    let Looked::Is(d) = reg.look_at(
        &home.0.join("no such.pth"),
        Some(Path::new("upscale_models/no such.pth")),
    ) else {
        panic!("its place says what it is")
    };
    assert!(d.kind.as_str() == "upscale" && d.unsupported.is_none());
}

#[test]
fn a_kind_has_one_folder() {
    let (_home, reg) = registry("folder", &[]);
    assert_eq!(reg.folder_of("lora").unwrap(), Path::new("loras"));
    assert_eq!(reg.folder_of("llm").unwrap(), Path::new("llm"));
    for none in ["..", "", "loras", "no_such"] {
        let kinds = reg.folder_of(none).unwrap_err();
        assert!(kinds.contains(&"lora".to_owned()) && kinds.contains(&"llm".to_owned()));
    }
}
