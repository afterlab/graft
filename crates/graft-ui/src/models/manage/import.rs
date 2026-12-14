//! Extra model roots from other tools: a ComfyUI `extra_model_paths.yaml`, a ComfyUI folder, or an
//! Automatic1111 / Forge install (or its `models` folder). Nothing is copied or moved: the folders
//! become read-only roots the registry scans, with their own names kept.

use graft_registry::{ModelRoot, RootLayout};
use std::path::{Path, PathBuf};

/// Keys of an `extra_model_paths.yaml` section that name no model folder.
const NOT_MODELS: [&str; 5] = [
    "base_path",
    "is_default",
    "configs",
    "custom_nodes",
    "hypernetworks",
];

/// Model folders of an A1111 / Forge install, inside its `models` folder.
const A1111: [&str; 8] = [
    "Stable-diffusion",
    "Lora",
    "LyCORIS",
    "VAE",
    "ControlNet",
    "ESRGAN",
    "RealESRGAN",
    "text_encoder",
];

/// The folders `input` (a yaml file or a folder) names, as roots not yet in `known`.
pub fn discover(input: &Path, known: &[PathBuf]) -> Result<Vec<ModelRoot>, String> {
    let mut found: Vec<ModelRoot> = Vec::new();
    if input.is_file() {
        let text =
            std::fs::read_to_string(input).map_err(|e| format!("{}: {e}", input.display()))?;
        let base = input.parent().unwrap_or(Path::new("."));
        add_yaml(&text, base, &mut found);
    } else if input.is_dir() {
        let yaml = input.join("extra_model_paths.yaml");
        if let Ok(text) = std::fs::read_to_string(&yaml) {
            add_yaml(&text, input, &mut found);
        }
        // An A1111 / Forge install or a ComfyUI folder, or the `models` folder of either.
        let models = if input.join("models").is_dir() {
            input.join("models")
        } else {
            input.to_path_buf()
        };
        for name in A1111 {
            push(&mut found, models.join(name), RootLayout::Flat);
        }
        push(&mut found, input.join("embeddings"), RootLayout::Flat);
        if models.join("checkpoints").is_dir() || models.join("loras").is_dir() {
            push(&mut found, models, RootLayout::Comfy);
        }
    } else {
        return Err(format!("{} is not a file or folder", input.display()));
    }
    found.retain(|r| !known.contains(&r.path));
    if found.is_empty() {
        return Err("No model folders found there (looked for extra_model_paths.yaml, A1111 / Forge and ComfyUI folders), or they are already added.".into());
    }
    Ok(found)
}

fn push(found: &mut Vec<ModelRoot>, path: PathBuf, layout: RootLayout) {
    if path.is_dir() && !found.iter().any(|r| r.path == path) {
        found.push(ModelRoot {
            path,
            layout,
            read_only: true,
        });
    }
}

fn add_yaml(text: &str, base_dir: &Path, found: &mut Vec<ModelRoot>) {
    for (key, dir) in parse_extra_paths(text, base_dir) {
        if NOT_MODELS.contains(&key.as_str()) {
            continue;
        }
        // `checkpoints: models/checkpoints` is ComfyUI's own layout: scan the folder above, so every
        // kind folder is found. Any other name (A1111's `Stable-diffusion`) is scanned as it is, the
        // kind coming from each file's header.
        match dir.file_name() {
            Some(n) if n == key.as_str() => match dir.parent() {
                Some(parent) => push(found, parent.to_path_buf(), RootLayout::Comfy),
                None => push(found, dir, RootLayout::Flat),
            },
            _ => push(found, dir, RootLayout::Flat),
        }
    }
}

/// The `key: path` pairs of every section of an `extra_model_paths.yaml`, with relative paths joined to
/// the section's `base_path` (or `base_dir`). Block scalars (`key: |`) give one path per line. This is
/// the small subset of YAML these files use, not a YAML parser.
pub fn parse_extra_paths(text: &str, base_dir: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    let mut section: Vec<(String, String)> = Vec::new();
    let mut block: Option<(String, usize)> = None;
    let flush = |section: &mut Vec<(String, String)>, out: &mut Vec<(String, PathBuf)>| {
        let base = section
            .iter()
            .find(|(k, _)| k == "base_path")
            .map(|(_, v)| expand(v, base_dir))
            .unwrap_or_else(|| base_dir.to_path_buf());
        for (k, v) in section.drain(..) {
            if k != "base_path" {
                let p = expand(&v, &base);
                out.push((k, p));
            }
        }
    };
    for raw in text.lines() {
        let line = raw.trim_end();
        let body = line.trim_start();
        if body.is_empty() || body.starts_with('#') {
            continue;
        }
        let indent = line.len() - body.len();
        if let Some((key, at)) = &block {
            if indent > *at {
                section.push((
                    key.clone(),
                    unquote(body.split(" #").next().unwrap_or(body)),
                ));
                continue;
            }
            block = None;
        }
        if indent == 0 {
            flush(&mut section, &mut out);
            continue;
        }
        let (key, value) = match body.split_once(": ") {
            Some((k, v)) => (k.trim(), v.split(" #").next().unwrap_or(v).trim()),
            None => (body.trim_end_matches(':').trim(), ""),
        };
        if matches!(value.chars().next(), Some('|' | '>')) {
            block = Some((key.to_owned(), indent));
        } else if !value.is_empty() {
            section.push((key.to_owned(), unquote(value)));
        }
    }
    flush(&mut section, &mut out);
    out
}

fn unquote(s: &str) -> String {
    s.trim().trim_matches(['"', '\'']).trim().to_owned()
}

/// `~` and relative paths, against `base`.
fn expand(value: &str, base: &Path) -> PathBuf {
    let value = value.trim();
    if let Some(rest) = value
        .strip_prefix("~/")
        .or_else(|| value.strip_prefix("~\\"))
    {
        if let Some(home) = directories::UserDirs::new() {
            return home.home_dir().join(rest);
        }
    }
    let p = Path::new(value);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base.join(p)
    }
}

/// Writes the model folder list to the user config file (`[models] roots`), keeping the rest of it.
pub fn save_config(folders: &[ModelRoot]) -> Result<(), String> {
    let file = graft_core::config::Layers::discover(&std::env::current_dir().unwrap_or_default())
        .user_file
        .ok_or("This system names no config folder, so the change lasts until Graft quits.")?;
    let mut doc: toml_edit::DocumentMut = match std::fs::read_to_string(&file) {
        Ok(text) => text
            .parse()
            .map_err(|e| format!("{}: {e}", file.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => toml_edit::DocumentMut::new(),
        Err(e) => return Err(format!("{}: {e}", file.display())),
    };
    let roots = toml::Value::Array(
        folders
            .iter()
            .filter_map(|r| toml::Value::try_from(r).ok())
            .collect(),
    );
    let item = roots
        .to_string()
        .parse::<toml_edit::Value>()
        .map(toml_edit::Item::Value)
        .map_err(|e| e.to_string())?;
    if !doc
        .get("models")
        .is_some_and(toml_edit::Item::is_table_like)
    {
        doc["models"] = toml_edit::table();
    }
    if let Some(t) = doc["models"].as_table_like_mut() {
        t.insert("roots", item);
    }
    graft_types::fs_util::write_atomic(&file, doc.to_string().as_bytes())
        .map_err(|e| format!("{}: {e}", file.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_model_paths_sections() {
        let yaml = "# comment\na111:\n    base_path: /srv/webui/\n    is_default: true\n    checkpoints: models/Stable-diffusion\n    loras: |\n         models/Lora\n         models/LyCORIS  # more\ncomfyui:\n    base_path: \"/srv/comfy\"\n    vae: models/vae/\n    clip: ~/x/clip\n";
        let got = parse_extra_paths(yaml, Path::new("/cfg"));
        let want: Vec<(String, PathBuf)> = [
            ("is_default", "/srv/webui/true"),
            ("checkpoints", "/srv/webui/models/Stable-diffusion"),
            ("loras", "/srv/webui/models/Lora"),
            ("loras", "/srv/webui/models/LyCORIS"),
            ("vae", "/srv/comfy/models/vae/"),
        ]
        .iter()
        .map(|(k, v)| ((*k).to_owned(), PathBuf::from(v)))
        .collect();
        assert_eq!(got[..5], want[..]);
        assert_eq!(got[5].0, "clip");
        assert!(got[5].1.ends_with("x/clip") && got[5].1.is_absolute());
    }
}
