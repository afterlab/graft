//! The check and the download against a stand-in for the releases: a server on this computer that serves
//! the feed and the package. Velopack's own checks (version, size, checksum) are on as in the app.

use super::{Msg, fetch};
use std::{
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    path::{Path, PathBuf},
};
use velopack::{UpdateManager, locator::VelopackLocatorConfig, sources::HttpSource};

const PACKAGE: &[u8] = b"the new version";
/// Its SHA-256 (`printf %s 'the new version' | sha256sum`).
const SHA256: &str = "b455aa8ff3411d00febd8410453b884348a440f8c63249c5d012779cdbaf6677";
const FILE: &str = "graft-app-0.1.0-linux-full.nupkg";

/// Serves `feed` as the release feed and `package` as every other file; gives its address.
fn serve(feed: String, package: Vec<u8>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut lines = BufReader::new(stream.try_clone().unwrap()).lines();
            let request = lines.next().unwrap().unwrap();
            while lines.next().is_some_and(|l| l.is_ok_and(|l| !l.is_empty())) {}
            let body = if request.contains("releases.linux.json") {
                feed.as_bytes()
            } else {
                &package
            };
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(body);
        }
    });
    address
}

/// The feed of a release `version` whose package is [`PACKAGE`].
fn feed(version: &str) -> String {
    serde_json::json!({"Assets": [{
        "PackageId": "graft-app", "Version": version, "Type": "Full", "FileName": FILE,
        "SHA1": "", "SHA256": SHA256, "Size": PACKAGE.len(),
    }]})
    .to_string()
}

/// An installed Graft `version` in `dir` that reads its releases from `address`.
fn installed(dir: &Path, version: &str, address: &str) -> UpdateManager {
    let packages = dir.join("packages");
    std::fs::create_dir_all(&packages).unwrap();
    let manifest = dir.join("sq.version");
    std::fs::write(
        &manifest,
        format!(
            r#"<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://schemas.microsoft.com/packaging/2010/07/nuspec.xsd"><metadata>
<id>graft-app</id><title>Graft</title><version>{version}</version><channel>linux</channel><mainExe>graft</mainExe>
</metadata></package>"#
        ),
    )
    .unwrap();
    let updater = dir.join("updater");
    std::fs::write(&updater, b"").unwrap();
    let place = VelopackLocatorConfig {
        RootAppDir: dir.to_path_buf(),
        UpdateExePath: updater,
        PackagesDir: packages,
        ManifestPath: manifest,
        CurrentBinaryDir: dir.to_path_buf(),
        IsPortable: true,
    };
    UpdateManager::new(HttpSource::new(address), None, Some(place)).unwrap()
}

/// What a check of `version` ends with, the version it found, and the package it left to install.
fn check(name: &str, version: &str, address: &str) -> (Msg, Option<String>, Option<Vec<u8>>) {
    let dir: PathBuf =
        std::env::temp_dir().join(format!("graft-updates-{name}-{}", std::process::id()));
    let (tx, rx) = async_channel::unbounded();
    fetch(&installed(&dir, version, address), &tx);
    let (mut last, mut found) = (None, None);
    while let Ok(msg) = rx.try_recv() {
        match msg {
            Msg::Progress(_) => {}
            Msg::Found(v) => found = Some(v),
            msg => last = Some(msg),
        }
    }
    let package = std::fs::read(dir.join("packages").join(FILE)).ok();
    std::fs::remove_dir_all(&dir).unwrap();
    (last.unwrap(), found, package)
}

#[test]
fn an_alpha_finds_and_downloads_the_release() {
    let address = serve(feed("0.1.0"), PACKAGE.to_vec());
    let (end, found, package) = check("newer", "0.1.0-alpha.7", &address);
    assert!(matches!(end, Msg::Ready(asset) if asset.Version == "0.1.0"));
    assert_eq!(found.as_deref(), Some("0.1.0"));
    assert_eq!(package.as_deref(), Some(PACKAGE));
}

#[test]
fn the_release_itself_and_a_later_version_are_up_to_date() {
    let address = serve(feed("0.1.0"), PACKAGE.to_vec());
    for version in ["0.1.0", "0.2.0-alpha.1"] {
        let (end, _, package) = check("same", version, &address);
        assert!(matches!(end, Msg::UpToDate), "{version}");
        assert_eq!(package, None);
    }
}

#[test]
fn a_changed_or_cut_package_is_never_left_to_install() {
    let changed = b"the bad version".to_vec();
    assert_eq!(changed.len(), PACKAGE.len());
    for (name, sent) in [("changed", changed), ("cut", PACKAGE[..5].to_vec())] {
        let address = serve(feed("0.1.0"), sent);
        let (end, _, package) = check(name, "0.1.0-alpha.7", &address);
        assert!(matches!(end, Msg::Failed(_)), "{name}");
        assert_eq!(package, None, "{name}");
    }
}

/// What the check itself says without a connection, in the words the app shows.
#[test]
fn no_connection_is_said_plainly() {
    let closed = TcpListener::bind("127.0.0.1:0").unwrap();
    let gone = format!("http://{}", closed.local_addr().unwrap());
    drop(closed);
    let (Msg::Failed(raw), ..) = check("gone", "0.1.0-alpha.7", &gone) else {
        panic!("a check without a server");
    };
    let said = crate::plain::trouble(&raw);
    assert_eq!(said.help, Some(crate::plain::Help::Network), "{raw}");
}

#[test]
fn no_server_and_a_broken_feed_are_said() {
    let closed = TcpListener::bind("127.0.0.1:0").unwrap();
    let gone = format!("http://{}", closed.local_addr().unwrap());
    drop(closed);
    for address in [gone, serve("<html>".into(), Vec::new())] {
        let (end, _, _) = check("broken", "0.1.0-alpha.7", &address);
        assert!(matches!(end, Msg::Failed(_)));
    }
}
