//! Hugging Face: a repo's files with their sizes and sha256 from the Hub API (`/api/models/<repo>/revision/
//! <rev>?blobs=true`), pinned to the commit the API answers with, so the hashes stay true. The endpoint
//! is huggingface.co unless Preferences > Network names a mirror.

use super::http::{self, Bearer};
use super::{
    Auth, Choice, Host, NetworkSettings, Resolution, ResolvedFile, ResolvedModel, SourceInput,
    guess_folder, is_weights, safe_name,
};
use graft_registry::download::{DownloadError, ErrorKind};
use graft_types::{LicenseInfo, LicenseTerms};
use serde_json::Value;

pub(super) fn is_hf_host(host: &str) -> bool {
    matches!(host, "huggingface.co" | "www.huggingface.co" | "hf.co")
}

/// One part of `owner/name`.
pub(super) fn is_repo_part(p: &str) -> bool {
    !p.is_empty()
        && p.len() <= 96
        && !p.starts_with(['.', '-'])
        && p.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// `<owner>/<name>[/(resolve|blob|tree)/<rev>/<path>]` (a leading `models/` is allowed).
pub(super) fn parse_link(parts: &[&str]) -> Option<SourceInput> {
    let parts = match parts.first() {
        Some(&"models") => &parts[1..],
        _ => parts,
    };
    if parts.len() < 2 || !is_repo_part(parts[0]) || !is_repo_part(parts[1]) {
        return None;
    }
    let repo = format!("{}/{}", parts[0], parts[1]);
    let (revision, path) = match parts.get(2) {
        Some(&("resolve" | "blob")) if parts.len() >= 5 => (
            Some(http::percent_decode(parts[3])),
            Some(
                parts[4..]
                    .iter()
                    .map(|p| http::percent_decode(p))
                    .collect::<Vec<_>>()
                    .join("/"),
            ),
        ),
        Some(&"tree") if parts.len() >= 4 => (Some(http::percent_decode(parts[3])), None),
        _ => (None, None),
    };
    Some(SourceInput::HuggingFace {
        repo,
        revision,
        path,
    })
}

fn encode(part: &str) -> String {
    let mut out = String::with_capacity(part.len());
    for b in part.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn encode_path(path: &str) -> String {
    path.split('/').map(encode).collect::<Vec<_>>().join("/")
}

/// What a licence of the hub's own list allows, where its id says it; the rest a person has to read.
fn terms_of(id: &str) -> Option<LicenseTerms> {
    let id = id.to_ascii_lowercase();
    let free = [
        "apache-2.0",
        "mit",
        "bsd",
        "bsd-2-clause",
        "bsd-3-clause",
        "cc0-1.0",
        "cc-by-4.0",
        "isc",
        "unlicense",
        "zlib",
    ];
    if free.contains(&id.as_str()) {
        Some(LicenseTerms::Free)
    } else if id.contains("-nc") || id.contains("non-commercial") {
        Some(LicenseTerms::NonCommercial)
    } else {
        None
    }
}

pub(super) fn resolve(
    net: &NetworkSettings,
    auth: &Auth,
    repo: &str,
    revision: Option<&str>,
    path: Option<&str>,
) -> Result<Resolution, DownloadError> {
    let ep = net.hf_endpoint();
    let rev = revision.unwrap_or("main");
    let url = format!("{ep}/api/models/{repo}/revision/{}?blobs=true", encode(rev));
    // Public repos answer without the token; a private one says 401 and is asked once more with it.
    let (status, text) = http::get_text(&url, &Bearer::None)?;
    let (status, text) = if matches!(status, 401 | 403) && auth.hf_token.is_some() {
        http::get_text(&url, &Bearer::HuggingFace(auth.hf_token.as_deref()))?
    } else {
        (status, text)
    };
    if status != 200 {
        let mut e = http::status_error(&url, status);
        if matches!(status, 401 | 403 | 404) {
            e.message = format!(
                "{repo}: Hugging Face has no public repo by that name{} (a private repo needs your token under Preferences > Models)",
                if revision.is_some() {
                    " and revision"
                } else {
                    ""
                }
            );
        }
        return Err(e);
    }
    let info: Value = serde_json::from_str(&text).map_err(|e| {
        DownloadError::new(ErrorKind::Other, format!("{repo}: unreadable answer: {e}"))
    })?;
    let sha = info["sha"].as_str().unwrap_or(rev).to_owned();
    let gated = !matches!(info["gated"], Value::Bool(false) | Value::Null);
    let siblings: Vec<(String, u64, Option<String>)> = info["siblings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|s| {
            let name = s["rfilename"].as_str()?.to_owned();
            let lfs = &s["lfs"];
            let size = lfs["size"]
                .as_u64()
                .or_else(|| s["size"].as_u64())
                .unwrap_or(0);
            let sha256 = lfs["sha256"].as_str().map(str::to_ascii_lowercase);
            Some((name, size, sha256))
        })
        .collect();
    let chosen = match path {
        Some(p) => siblings
            .iter()
            .find(|(n, ..)| n == p)
            .cloned()
            .ok_or_else(|| {
                DownloadError::new(ErrorKind::NotFound, format!("{repo} has no file {p:?}"))
            })?,
        None => {
            let mut weights: Vec<&(String, u64, Option<String>)> =
                siblings.iter().filter(|(n, ..)| is_weights(n)).collect();
            match weights.len() {
                0 => {
                    return Err(DownloadError::new(
                        ErrorKind::NotFound,
                        format!(
                            "{repo} has no single weight file to install (.safetensors, .gguf, .ckpt); paste the link of the file you want"
                        ),
                    ));
                }
                1 => weights[0].clone(),
                _ => {
                    weights.sort_by(|a, b| a.0.cmp(&b.0));
                    let choices = weights
                        .into_iter()
                        .map(|(n, size, _)| Choice {
                            path: n.clone(),
                            size: *size,
                            input: SourceInput::HuggingFace {
                                repo: repo.to_owned(),
                                revision: Some(sha.clone()),
                                path: Some(n.clone()),
                            },
                        })
                        .collect();
                    return Ok(Resolution::Choose {
                        repo: repo.to_owned(),
                        choices,
                    });
                }
            }
        }
    };
    let (file_path, size, sha256) = chosen;
    let name = safe_name(&file_path).ok_or_else(|| {
        DownloadError::new(
            ErrorKind::Other,
            format!("{file_path:?} is not a file name Graft installs"),
        )
    })?;
    let card = &info["cardData"];
    let license = card["license"].as_str().map(|id| {
        let name = card["license_name"]
            .as_str()
            .filter(|_| id == "other")
            .unwrap_or(id);
        let url = card["license_link"].as_str().map(|l| {
            if l.starts_with("https://") {
                l.to_owned()
            } else {
                format!(
                    "https://huggingface.co/{repo}/blob/main/{}",
                    l.trim_start_matches('/')
                )
            }
        });
        let terms = terms_of(name);
        LicenseInfo {
            name: name.to_owned(),
            url,
            plain: match terms {
                Some(LicenseTerms::Free) => "Free to use, also commercially".into(),
                Some(LicenseTerms::NonCommercial) => "Not for commercial use".into(),
                _ => String::new(),
            },
            terms,
            ..Default::default()
        }
    });
    let ep_host = http::host_of(&ep);
    let model = ResolvedModel {
        key: format!("huggingface:{repo}/{file_path}"),
        title: format!("{name} ({repo})"),
        host: Host::HuggingFace,
        source: format!("{ep_host}/{repo}@{}", &sha[..sha.len().min(12)]),
        page: Some(format!("{ep}/{repo}")),
        license,
        gated,
        files: vec![ResolvedFile {
            folder: guess_folder(&file_path).to_owned(),
            name,
            size,
            sha256,
            url: format!(
                "{ep}/{repo}/resolve/{}/{}",
                encode(&sha),
                encode_path(&file_path)
            ),
            origin: Some(graft_types::ModelSource::HuggingFace {
                repo: repo.to_owned(),
                file: file_path.clone(),
                revision: Some(sha.clone()),
            }),
        }],
    };
    Ok(Resolution::Ready { model })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_licence_is_free_only_when_its_id_says_so() {
        let of = |id| terms_of(id);
        assert_eq!(of("apache-2.0"), Some(LicenseTerms::Free));
        assert_eq!(of("cc-by-nc-4.0"), Some(LicenseTerms::NonCommercial));
        assert_eq!(
            of("flux-1-dev-non-commercial-license"),
            Some(LicenseTerms::NonCommercial)
        );
        for asked in ["other", "openrail++", "gemma", "llama3.1"] {
            assert_eq!(of(asked), None, "{asked}");
        }
    }
}
