//! Civitai: one model version's primary file with its size and sha256 from the public API
//! (`/api/v1/model-versions/<id>`). The optional API key (OS keychain) goes only to civitai.com; the
//! installer adds it to the download link itself, so a resolved model never carries it.

use super::http::{self, Bearer};
use super::{Auth, Host, Resolution, ResolvedFile, ResolvedModel, SourceInput, safe_name};
use graft_registry::download::{DownloadError, ErrorKind};
use graft_types::{LicenseInfo, LicenseTerms};
use serde_json::Value;

const API: &str = "https://civitai.com/api/v1";

pub(super) fn is_civitai_host(host: &str) -> bool {
    matches!(
        host,
        "civitai.com" | "www.civitai.com" | "civitai.green" | "www.civitai.green"
    )
}

/// `models/<id>[/<slug>][?modelVersionId=<v>]`, `api/download/models/<v>`, `api/v1/model-versions/<v>`.
pub(super) fn parse_link(parts: &[&str], query: &str) -> Option<SourceInput> {
    let num = |s: &str| s.parse::<u64>().ok();
    let version_in_query = query.split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=')?;
        (k == "modelVersionId").then(|| num(v)).flatten()
    });
    match parts {
        ["api", "download", "models", v, ..] => {
            num(v).map(|version| SourceInput::CivitaiVersion { version })
        }
        ["api", "v1", "model-versions", v, ..] => {
            num(v).map(|version| SourceInput::CivitaiVersion { version })
        }
        ["models", m, ..] => match version_in_query {
            Some(version) => Some(SourceInput::CivitaiVersion { version }),
            None => num(m).map(|model| SourceInput::CivitaiModel { model }),
        },
        _ => None,
    }
}

fn bearer(auth: &Auth) -> Bearer<'_> {
    Bearer::Civitai(auth.civitai_key.as_deref())
}

/// The model folder of a Civitai model type.
fn folder_of(kind: &str) -> &'static str {
    match kind {
        "LORA" | "LoCon" | "DoRA" | "LyCORIS" => "loras",
        "TextualInversion" => "embeddings",
        "VAE" => "vae",
        "Controlnet" => "controlnet",
        "Upscaler" => "upscale_models",
        "MotionModule" => "animatediff_models",
        _ => "checkpoints",
    }
}

pub(super) fn resolve_model(auth: &Auth, model: u64) -> Result<Resolution, DownloadError> {
    let info = http::get_json(&format!("{API}/models/{model}"), &bearer(auth))?;
    let version = info["modelVersions"]
        .as_array()
        .and_then(|v| v.first())
        .and_then(|v| v["id"].as_u64())
        .ok_or_else(|| {
            DownloadError::new(
                ErrorKind::NotFound,
                format!("Civitai model {model} has no published version"),
            )
        })?;
    resolve_version(auth, version)
}

/// The model version whose file has this sha256 (`/model-versions/by-hash/<sha256>`; only the hash
/// is sent), then that version as [`resolve_version`] reads it.
pub(super) fn resolve_hash(auth: &Auth, sha256: &str) -> Result<Resolution, DownloadError> {
    let hex = sha256.trim().to_ascii_lowercase();
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(DownloadError::new(
            ErrorKind::Other,
            format!("{hex:?} is not a sha256"),
        ));
    }
    let v = http::get_json(
        &format!("{API}/model-versions/by-hash/{hex}"),
        &bearer(auth),
    )?;
    let version = v["id"].as_u64().ok_or_else(|| {
        DownloadError::new(
            ErrorKind::NotFound,
            "Civitai knows no model file with this hash".to_owned(),
        )
    })?;
    resolve_version(auth, version)
}

pub(super) fn resolve_version(auth: &Auth, version: u64) -> Result<Resolution, DownloadError> {
    let v = http::get_json(&format!("{API}/model-versions/{version}"), &bearer(auth))?;
    let files = v["files"].as_array().cloned().unwrap_or_default();
    let file = files
        .iter()
        .find(|f| f["primary"].as_bool() == Some(true))
        .or_else(|| files.iter().find(|f| f["type"].as_str() == Some("Model")))
        .or(files.first())
        .ok_or_else(|| {
            DownloadError::new(
                ErrorKind::NotFound,
                format!("Civitai version {version} lists no file"),
            )
        })?;
    let name = file["name"].as_str().and_then(safe_name).ok_or_else(|| {
        DownloadError::new(
            ErrorKind::Other,
            format!("Civitai version {version}: the file has no usable name"),
        )
    })?;
    // `sizeKB` is bytes / 1024 as a float, exact for every real file size.
    let size = file["sizeKB"]
        .as_f64()
        .map(|kb| (kb * 1024.0).round() as u64)
        .unwrap_or(0);
    if size == 0 {
        return Err(DownloadError::new(
            ErrorKind::Other,
            format!("Civitai version {version}: the file's size is not listed"),
        ));
    }
    let sha256 = file["hashes"]["SHA256"]
        .as_str()
        .map(str::to_ascii_lowercase)
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()));
    let url = file["downloadUrl"]
        .as_str()
        .filter(|u| u.starts_with("https://"))
        .map(str::to_owned)
        .unwrap_or_else(|| format!("https://civitai.com/api/download/models/{version}"));
    let model_id = v["modelId"].as_u64().unwrap_or(0);
    let model_name = v["model"]["name"].as_str().unwrap_or("Civitai model");
    let kind = v["model"]["type"].as_str().unwrap_or("Checkpoint");
    let base = v["baseModel"].as_str().unwrap_or("");
    let page = format!("https://civitai.com/models/{model_id}?modelVersionId={version}");
    let license = permissions(auth, model_id, &page);
    let title = match (v["name"].as_str(), base) {
        (Some(vn), "") => format!("{model_name} {vn}"),
        (Some(vn), b) => format!("{model_name} {vn} ({b})"),
        (None, _) => model_name.to_owned(),
    };
    let model = ResolvedModel {
        key: format!("civitai:{version}"),
        title,
        host: Host::Civitai,
        source: format!("civitai.com model {model_id} version {version}"),
        page: Some(page),
        license,
        gated: false,
        files: vec![ResolvedFile {
            name,
            folder: folder_of(kind).to_owned(),
            size,
            sha256,
            url,
            // The keyless download link of this version (`parse` reads it back).
            origin: Some(graft_types::ModelSource::Url {
                url: format!("https://civitai.com/api/download/models/{version}"),
            }),
        }],
    };
    Ok(Resolution::Ready { model })
}

/// The creator's permissions from the model record, as the licence line (best effort).
fn permissions(auth: &Auth, model_id: u64, page: &str) -> Option<LicenseInfo> {
    let m = http::get_json(&format!("{API}/models/{model_id}"), &bearer(auth)).ok()?;
    let commercial: Vec<&str> = match &m["allowCommercialUse"] {
        Value::Array(a) => a.iter().filter_map(Value::as_str).collect(),
        Value::String(s) => vec![s.as_str()],
        _ => Vec::new(),
    };
    let none = commercial.is_empty() || commercial == ["None"];
    let mut note = Vec::new();
    note.push(match none {
        true => "no commercial use".to_owned(),
        false => format!("commercial use: {}", commercial.join(", ")),
    });
    if m["allowNoCredit"].as_bool() == Some(false) {
        note.push("credit the creator".into());
    }
    if m["allowDerivatives"].as_bool() == Some(false) {
        note.push("no derivatives".into());
    }
    Some(LicenseInfo {
        name: "Civitai creator permissions".into(),
        url: Some(page.to_owned()),
        // Every one of these permissions is a list of what is held back.
        terms: Some(match none {
            true => LicenseTerms::NonCommercial,
            false => LicenseTerms::Limits,
        }),
        note: note.join("; "),
        ..Default::default()
    })
}
