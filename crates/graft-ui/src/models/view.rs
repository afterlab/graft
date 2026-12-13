//! One model file as the browser shows it: badges from the detection, folder and file name, search text.

use graft_registry::{FileFormat, ModelEntry};
use graft_tokens as tk;

#[derive(Clone, Debug, PartialEq)]
pub struct Badge {
    pub text: String,
    pub ink: tk::ColorRole,
}

impl Badge {
    fn new(text: impl Into<String>, ink: tk::ColorRole) -> Self {
        Self { text: text.into(), ink }
    }
}

#[derive(Clone, Debug)]
pub struct Row {
    pub entry: ModelEntry,
    pub kind: String,
    pub folder: String,
    pub leaf: String,
    pub badges: Vec<Badge>,
    /// Lower-case text the search box matches against.
    pub search: String,
}

/// "sdxl" -> "SDXL", "flux1.dev" -> "FLUX dev", anything else upper-cased as it is.
pub fn arch_label(id: &str) -> String {
    let (family, variant) = match id.split_once('.') {
        Some((f, v)) => (f, Some(v)),
        None => (id, None),
    };
    let family = match family {
        "sdxl" => "SDXL".to_owned(),
        "sd15" => "SD 1.5".to_owned(),
        "flux1" => "FLUX".to_owned(),
        other => other.to_uppercase(),
    };
    match variant {
        Some(v) => format!("{family} {v}"),
        None => family,
    }
}

fn prediction_label(p: &str) -> String {
    match p {
        "eps" => "eps".to_owned(),
        "v" => "v-pred".to_owned(),
        "v_ztsnr" => "v-pred ztsnr".to_owned(),
        "edm_v" => "EDM v".to_owned(),
        other => other.to_owned(),
    }
}

fn adapter_label(a: &str) -> String {
    match a {
        "locon" => "LoCon".to_owned(),
        "loha" => "LoHa".to_owned(),
        "lokr" => "LoKr".to_owned(),
        other => other.to_owned(),
    }
}

fn format_label(f: FileFormat) -> &'static str {
    match f {
        FileFormat::Safetensors => "safetensors",
        FileFormat::Gguf => "GGUF",
        FileFormat::Pickle => "pickle",
        FileFormat::Cube => "cube",
        FileFormat::Onnx => "ONNX",
        FileFormat::Other => "other",
        FileFormat::Folder => "folder",
    }
}

pub fn format_name(f: FileFormat) -> &'static str {
    format_label(f)
}

impl Row {
    pub fn new(entry: ModelEntry) -> Self {
        let d = &entry.detected;
        let mut badges = Vec::new();
        if d.unsupported.is_some() {
            badges.push(Badge::new("Unsupported", tk::ColorRole::Warn));
        }
        if let Some(arch) = &d.arch {
            badges.push(Badge::new(arch_label(arch.as_str()), tk::ColorRole::Accent));
        }
        if let Some(sub) = &d.subtype {
            badges.push(Badge::new(sub.clone(), tk::ColorRole::Muted));
        }
        if let Some(p) = &d.prediction {
            badges.push(Badge::new(prediction_label(p), tk::ColorRole::Ok));
        }
        if let Some(dtype) = &d.dtype {
            let text = if entry.format == FileFormat::Gguf { format!("GGUF {dtype}") } else { dtype.clone() };
            badges.push(Badge::new(text, tk::ColorRole::Muted));
        } else if entry.format == FileFormat::Gguf {
            badges.push(Badge::new("GGUF", tk::ColorRole::Muted));
        }
        if let Some(a) = &d.adapter {
            badges.push(Badge::new(adapter_label(a), tk::ColorRole::Ok));
        }
        let has = |c: &str| d.capabilities.iter().any(|x| x == c);
        if d.kind.as_str() == "vae" && has("decoder") && !has("encoder") {
            badges.push(Badge::new("decoder only", tk::ColorRole::Muted));
        }
        if entry.format == FileFormat::Pickle {
            badges.push(Badge::new("pickle", tk::ColorRole::Muted));
        }
        if let Some(f) = &entry.folder {
            badges.push(Badge::new(format!("folder · {} files", f.files), tk::ColorRole::Muted));
            if let Some(config) = &f.config {
                badges.push(Badge::new(config.clone(), tk::ColorRole::Muted));
            }
        }
        let (folder, leaf) = match entry.name.rsplit_once('/') {
            Some((f, l)) => (f.to_owned(), l.to_owned()),
            None => (String::new(), entry.name.clone()),
        };
        let kind = d.kind.to_string();
        let search = format!(
            "{} {} {} {}",
            entry.name,
            kind,
            d.arch.as_ref().map(|a| arch_label(a.as_str())).unwrap_or_default(),
            badges.iter().map(|b| b.text.as_str()).collect::<Vec<_>>().join(" ")
        )
        .to_lowercase();
        Self { kind, folder, leaf, badges, search, entry }
    }

    pub fn unsupported(&self) -> bool {
        self.entry.detected.unsupported.is_some()
    }

    /// The one-line "why" of the detection: the matched rule and, for an unsupported file, the reason.
    pub fn why(&self) -> String {
        let d = &self.entry.detected;
        match &d.unsupported {
            Some(reason) => format!("Unsupported: {reason}. Rule: {}", d.rule),
            None => format!("Detected by rule: {}", d.rule),
        }
    }

    pub fn sha(&self) -> Option<&str> {
        self.entry.sha256.as_ref().map(|s| s.as_str())
    }

    pub fn short_sha(&self) -> Option<String> {
        self.sha().map(|s| s.chars().take(8).collect())
    }
}
