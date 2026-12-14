//! Any other HTTPS link to one file: its size and name from a HEAD request. There is no published hash,
//! so the installer computes the sha256 while the file arrives and records it.

use super::http::{self, Bearer};
use super::{Host, Resolution, ResolvedFile, ResolvedModel, guess_folder, safe_name};
use graft_registry::download::{DownloadError, ErrorKind};

pub(super) fn resolve(url: &str) -> Result<Resolution, DownloadError> {
    let head = http::head(url, &Bearer::None)?;
    // Some servers refuse HEAD (presigned links): the size is then learnt from the download itself.
    let size = if head.status < 400 {
        head.size.unwrap_or(0)
    } else {
        0
    };
    if matches!(head.status, 401 | 404 | 410) {
        return Err(http::status_error(url, head.status));
    }
    let from_url = http::percent_decode(http::clean(url).rsplit('/').next().unwrap_or(""));
    let name = head
        .file_name
        .as_deref()
        .and_then(safe_name)
        .or_else(|| safe_name(&from_url))
        .ok_or_else(|| {
            DownloadError::new(
                ErrorKind::Other,
                format!("{}: the link names no file", http::clean(url)),
            )
        })?;
    let host = http::host_of(url);
    let model = ResolvedModel {
        key: format!("web:{}", http::clean(url)),
        title: name.clone(),
        host: Host::Web,
        source: host,
        page: None,
        license: None,
        gated: false,
        files: vec![ResolvedFile {
            folder: guess_folder(&name).to_owned(),
            name,
            size,
            sha256: None,
            url: url.to_owned(),
            // The query of a pasted link can be a signature: a workflow keeps the link without it.
            origin: Some(graft_types::ModelSource::Url {
                url: http::clean(url).to_owned(),
            }),
        }],
    };
    Ok(Resolution::Ready { model })
}
