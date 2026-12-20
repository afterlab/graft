//! Claude's official ACP adapter (github.com/agentclientprotocol/claude-agent-acp, Apache-2.0, by Anthropic, Zed and
//! JetBrains): a program that needs no Node, fetched from its own release after the user said yes. The archive also
//! holds a copy of Claude Code. Graft leaves that in the archive and never runs it: the adapter runs the user's own.

use graft_core::uv_pin::unpack_one;
use graft_registry::download::{self, DownloadError, ErrorKind, Sink};
use std::{
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

pub(crate) const VERSION: &str = "0.118.1";
pub(crate) const PAGE: &str = "https://github.com/agentclientprotocol/claude-agent-acp";
pub(crate) const LICENSE: &str =
    "Apache 2.0 (the copy of Claude Code in the archive, under Anthropic's terms, is not used)";

/// One file of the release.
#[derive(Debug)]
pub(crate) struct Archive {
    file: &'static str,
    pub size: u64,
    sha256: &'static str,
}

/// For this system; none: the adapter is not made for it, and Claude is not offered.
pub(crate) const ARCHIVE: Option<Archive> = if cfg!(all(
    target_os = "linux",
    target_arch = "x86_64",
    target_env = "gnu"
)) {
    Some(Archive {
        file: "claude-agent-acp-linux-x64.tar.gz",
        size: 208_881_296,
        sha256: "803c87cf98d0b4e2b2ac14bf7d29b8c95618df77f6be6bf6b6d1170ec6b568d3",
    })
} else if cfg!(all(windows, target_arch = "x86_64")) {
    Some(Archive {
        file: "claude-agent-acp-windows-x64.zip",
        size: 218_716_864,
        sha256: "85c91056fc299783b94dbb2bf73589b8f13b5ed77320baefcf75f867ea39222b",
    })
} else {
    None
};

impl Archive {
    pub fn url(&self) -> String {
        format!("{PAGE}/releases/download/v{VERSION}/{}", self.file)
    }

    /// Where its program is, or will be. The version is in the name: a newer Graft fetches its own.
    pub fn installed(&self, data: &Path) -> PathBuf {
        let name = match cfg!(windows) {
            true => "claude-agent-acp.exe",
            false => "claude-agent-acp",
        };
        folder(data).join(VERSION).join(name)
    }

    /// Fetches, checks and unpacks it. What arrived stays after a cancel and is gone on with next time.
    pub fn install(
        &self,
        data: &Path,
        cancel: &AtomicBool,
        progress: &dyn Fn(u64),
    ) -> Result<PathBuf, DownloadError> {
        self.install_from(&self.url(), data, cancel, progress)
    }

    fn install_from(
        &self,
        url: &str,
        data: &Path,
        cancel: &AtomicBool,
        progress: &dyn Fn(u64),
    ) -> Result<PathBuf, DownloadError> {
        let io = |e: std::io::Error| DownloadError::new(ErrorKind::Io, e.to_string());
        let program = self.installed(data);
        let name = program.file_name().unwrap_or_default().to_string_lossy();
        let home = folder(data).join(VERSION);
        std::fs::create_dir_all(&home).map_err(io)?;
        let part = folder(data).join(format!("{}.part", self.file));
        let sink = Sink {
            progress,
            note: &|line| tracing::info!("{line}"),
            cancel,
        };
        download::fetch(
            &download::agent(),
            url,
            None,
            &part,
            self.size,
            self.sha256,
            &sink,
        )?;
        let fresh = home.join(format!("{name}.new"));
        let zip = self.file.ends_with(".zip");
        if !unpack_one(&part, zip, &name, &fresh).map_err(io)? {
            return Err(DownloadError::new(
                ErrorKind::Other,
                format!("{} holds no {name}", self.file),
            ));
        }
        graft_types::fs_util::rename(&fresh, &program).map_err(io)?;
        let _ = std::fs::remove_file(&part);
        // Adapters of earlier versions of Graft.
        for old in std::fs::read_dir(folder(data))
            .into_iter()
            .flatten()
            .flatten()
        {
            if old.file_name() != VERSION && old.path().is_dir() {
                let _ = std::fs::remove_dir_all(old.path());
            }
        }
        Ok(program)
    }
}

fn folder(data: &Path) -> PathBuf {
    data.join("assistant").join("adapter")
}

#[cfg(test)]
mod tests;
