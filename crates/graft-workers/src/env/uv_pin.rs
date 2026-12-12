//! The uv release Graft downloads when no uv is configured (`GRAFT_UV`), bundled next to the
//! executable or on PATH. This file is the only place the pinned version and its checksums live.
//!
//! To bump uv: choose a release on https://github.com/astral-sh/uv/releases, set [`UV_VERSION`],
//! and for every row below copy the hash from the release's `<archive>.sha256` file and the archive
//! size (`curl -sIL <url> | grep -i content-length`). Then download at least the Linux and Windows
//! x86_64 archives and check `sha256sum` agrees with the published files. Graft refuses an archive
//! whose size or hash differs, so a wrong row fails loudly on first use, never silently. A uv that an
//! older Graft fetched into `<data>/bin` is replaced the next time downloads are allowed.

/// The pinned uv release.
pub const UV_VERSION: &str = "0.13.12";

/// Where releases are downloaded from; `GRAFT_UV_DOWNLOAD_URL` points it at a mirror with the same
/// layout (`<base>/<version>/<archive>`). The checksums still apply.
pub const UV_RELEASES: &str = "https://github.com/astral-sh/uv/releases/download";

/// One release archive of the pinned version.
#[derive(Clone, Copy, Debug)]
pub struct UvArchive {
    /// Rust target triple the archive is built for.
    pub target: &'static str,
    pub file: &'static str,
    pub sha256: &'static str,
    /// Archive size in bytes.
    pub size: u64,
}

impl UvArchive {
    pub fn is_zip(&self) -> bool {
        self.file.ends_with(".zip")
    }
}

/// uv 0.13.12, every archive Graft can run on.
pub const UV_ARCHIVES: &[UvArchive] = &[
    UvArchive {
        target: "x86_64-unknown-linux-gnu",
        file: "uv-x86_64-unknown-linux-gnu.tar.gz",
        sha256: "0bc2e0afabc7791518b20545e54bc5dec8c401b4063ce4b5060133a73210f8ee",
        size: 17_324_785,
    },
    UvArchive {
        target: "x86_64-pc-windows-msvc",
        file: "uv-x86_64-pc-windows-msvc.zip",
        sha256: "12c4aa5774d2924cbc8b9b7a6b351951f9dfc5d7f11995742ed558434114bd1d",
        size: 15_723_714,
    },
    UvArchive {
        target: "aarch64-unknown-linux-gnu",
        file: "uv-aarch64-unknown-linux-gnu.tar.gz",
        sha256: "33566e9a9736a658745e843cae59e9d749c46b370ec1a96394a1bbae4cfc64bc",
        size: 16_358_414,
    },
    UvArchive {
        target: "aarch64-pc-windows-msvc",
        file: "uv-aarch64-pc-windows-msvc.zip",
        sha256: "7c824762c7e6b38f30b3284876b58aa891373e67b759f9b70e0dfc2b4d2e2765",
        size: 16_003_579,
    },
    UvArchive {
        target: "aarch64-apple-darwin",
        file: "uv-aarch64-apple-darwin.tar.gz",
        sha256: "d905e1a64548255c3ed1235fc933e5f7d0d5b7351d2b458c715d47577fe1412c",
        size: 14_648_604,
    },
    UvArchive {
        target: "x86_64-apple-darwin",
        file: "uv-x86_64-apple-darwin.tar.gz",
        sha256: "ed4e96c5b2c69dc1d3f0866ad5e3b659eeb6bd3e0f2dcf60b7c7d8fa39e77e72",
        size: 17_673_278,
    },
];

/// The archive for the platform this build runs on (any C library on Linux: uv's gnu build is the
/// one Graft supports there).
pub fn this_platform() -> Option<&'static UvArchive> {
    let arch = std::env::consts::ARCH;
    let os = match std::env::consts::OS {
        "linux" => "unknown-linux-gnu",
        "windows" => "pc-windows-msvc",
        "macos" => "apple-darwin",
        _ => return None,
    };
    let target = format!("{arch}-{os}");
    UV_ARCHIVES.iter().find(|a| a.target == target)
}

/// The download URL of `archive` (a mirror when `GRAFT_UV_DOWNLOAD_URL` is set).
pub fn url(archive: &UvArchive) -> String {
    let base = graft_types::legacy::env_var("GRAFT_UV_DOWNLOAD_URL").ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| UV_RELEASES.to_string());
    format!("{}/{UV_VERSION}/{}", base.trim_end_matches('/'), archive.file)
}
