//! The check and the download against a stand-in for the releases: a server on this computer that serves
//! the feed and the package. Velopack's own checks (version, size, checksum) are on as in the app.

use super::{Msg, Phase, UpdateNotice, Updates, fetch, hand_over_or};
use crate::bridge::EngineBridge;
use crate::layout_store::LayoutStore;
use crate::shell::Shell;
use gpui_kit::{AppContext as _, Entity, TestAppContext, VisualTestContext};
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
    // The name the updater of a Linux install has.
    let updater = dir.join("UpdateNix");
    if !updater.exists() {
        std::fs::write(&updater, b"").unwrap();
    }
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
    fetch(&installed(&dir, version, address), None, &tx);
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

/// A folder of the test's own, gone with it.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-updates-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn asset(version: &str) -> velopack::VelopackAsset {
    velopack::VelopackAsset {
        Version: version.to_owned(),
        FileName: FILE.to_owned(),
        ..Default::default()
    }
}

/// Hands a downloaded update over with `updater` in the updater's place; says whether the present program was
/// started again, and what was noted for the next start.
#[cfg(target_os = "linux")]
fn handed_over(name: &str, updater: Option<&str>) -> (bool, String) {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = Dir::new(name);
    let manager = installed(&dir.0, "0.1.0-alpha.7", "http://127.0.0.1:9");
    std::fs::write(dir.0.join("packages").join(FILE), PACKAGE).unwrap();
    let program = dir.0.join("UpdateNix");
    match updater {
        Some(script) => {
            std::fs::write(&program, format!("#!/bin/sh\n{script}\n")).unwrap();
            std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        None => std::fs::remove_file(&program).unwrap(),
    }
    let (record, image) = (dir.0.join("update-pending"), dir.0.join("no-such-image"));
    let mut again = false;
    hand_over_or(&manager, &asset("0.1.0"), Some(&image), &record, || {
        again = true
    });
    (again, std::fs::read_to_string(&record).unwrap_or_default())
}

/// An updater that is not there, or ends at once, leaves Graft running: the present program starts again.
#[cfg(target_os = "linux")]
#[test]
fn an_updater_that_does_not_go_brings_the_program_back() {
    assert_eq!(handed_over("missing", None), (true, "0.1.0".to_owned()));
    assert_eq!(
        handed_over("ends", Some("exit 1")),
        (true, "0.1.0".to_owned())
    );
    assert_eq!(
        handed_over("goes", Some("sleep 3")),
        (false, "0.1.0".to_owned())
    );
}

/// The updates of an installed 0.1.0-alpha.7 that has `ready` downloaded, and what it is told to say.
fn waiting(
    dir: &Dir,
    address: &str,
    ready: &str,
    cx: &mut TestAppContext,
) -> (
    Entity<Updates>,
    std::rc::Rc<std::cell::RefCell<Vec<String>>>,
) {
    cx.executor().allow_parking();
    let manager = installed(&dir.0, "0.1.0-alpha.7", address);
    let updates = cx.new(|cx| Updates::with(Some(manager), &dir.0, cx));
    let said = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let heard = said.clone();
    cx.update(|cx| {
        cx.subscribe(&updates, move |_, notice: &UpdateNotice, _| {
            heard.borrow_mut().push(match notice {
                UpdateNotice::Said(text) => text.to_string(),
                UpdateNotice::Failed(_) => "failed".to_owned(),
                UpdateNotice::Ready(version) => format!("ready {version}"),
            });
        })
        .detach();
    });
    updates.update(cx, |u, _| {
        u.phase = Phase::Ready {
            version: ready.to_owned(),
        };
        u.asset = Some(asset(ready));
    });
    (updates, said)
}

/// Waits for the check, which runs on a thread of its own, to say something.
fn answered(said: &std::cell::RefCell<Vec<String>>, last: &str, cx: &mut TestAppContext) {
    for _ in 0..400 {
        cx.run_until_parked();
        if said.borrow().iter().any(|s| s.starts_with(last)) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    panic!("no answer: {:?}", said.borrow());
}

#[gpui_kit::test]
fn check_for_updates_answers_while_one_is_ready(cx: &mut TestAppContext) {
    let dir = Dir::new("answers");
    let address = serve(feed("0.1.0"), PACKAGE.to_vec());
    let (updates, said) = waiting(&dir, &address, "0.1.0", cx);
    updates.update(cx, |u, cx| u.check(true, cx));
    answered(&said, "ready 0.1.0", cx);
    assert_eq!(*said.borrow(), ["ready 0.1.0"]);
    assert!(
        !dir.0.join("packages").join(FILE).exists(),
        "the one that waits is not fetched again"
    );
}

#[gpui_kit::test]
fn a_newer_version_replaces_the_one_that_waits(cx: &mut TestAppContext) {
    let dir = Dir::new("newer-waits");
    let address = serve(feed("0.1.1"), PACKAGE.to_vec());
    let (updates, said) = waiting(&dir, &address, "0.1.0", cx);
    updates.update(cx, |u, cx| u.check(true, cx));
    answered(&said, "Graft 0.1.1 is ready", cx);
    updates.read_with(cx, |u, _| {
        assert_eq!(
            u.phase,
            Phase::Ready {
                version: "0.1.1".into()
            }
        );
        assert_eq!(u.asset.as_ref().map(|a| a.Version.as_str()), Some("0.1.1"));
    });
}

/// A check that does not work keeps the one that waits, and still offers it.
#[gpui_kit::test]
fn a_failed_look_keeps_the_one_that_waits(cx: &mut TestAppContext) {
    let dir = Dir::new("look-failed");
    let closed = TcpListener::bind("127.0.0.1:0").unwrap();
    let gone = format!("http://{}", closed.local_addr().unwrap());
    drop(closed);
    let (updates, said) = waiting(&dir, &gone, "0.1.0", cx);
    updates.update(cx, |u, cx| u.check(true, cx));
    answered(&said, "ready 0.1.0", cx);
    updates.read_with(cx, |u, _| {
        assert_eq!(
            u.phase,
            Phase::Ready {
                version: "0.1.0".into()
            }
        );
    });
}

/// Where the window keeps its own files.
fn ui(dir: &Dir) -> PathBuf {
    let ui = dir.0.join("ui");
    std::fs::create_dir_all(&ui).unwrap();
    ui
}

/// The shell of a test over the data folder `dir`.
fn shell<'a>(dir: &Dir, cx: &'a mut TestAppContext) -> (Entity<Shell>, &'a mut VisualTestContext) {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
        crate::mounts::install(cx);
    });
    let mut shell = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let bridge = cx.new(|cx| EngineBridge::new(None, None, cx));
        let store = LayoutStore::in_data_dir(&dir.0);
        let view = cx.new(|cx| Shell::new(bridge, store, Default::default(), window, cx));
        shell = Some(view.clone());
        gpui_kit::component::Root::new(view, window, cx)
    });
    cx.run_until_parked();
    (shell.expect("a shell"), cx)
}

/// The start after an update that did not go through says so, once.
#[gpui_kit::test]
fn the_next_start_says_that_an_update_failed(cx: &mut TestAppContext) {
    let dir = Dir::new("said");
    let record = ui(&dir).join("update-pending");
    std::fs::write(&record, "99.0.0").unwrap();
    let (_, cx) = shell(&dir, cx);
    let asked = cx.update(|window, cx| crate::dialog::asked(window, cx));
    let (title, text) = asked.expect("it is said");
    assert_eq!(title, "The update did not go through");
    assert!(text[0].contains("99.0.0"), "{text:?}");
    assert!(!record.exists(), "once");
}

/// A start of the version that was asked for says nothing.
#[gpui_kit::test]
fn a_finished_update_says_no_failure(cx: &mut TestAppContext) {
    let dir = Dir::new("done");
    std::fs::write(ui(&dir).join("update-pending"), env!("CARGO_PKG_VERSION")).unwrap();
    let (_, cx) = shell(&dir, cx);
    assert!(
        cx.update(|window, cx| crate::dialog::asked(window, cx))
            .is_none()
    );
}

/// With an update downloaded, Check for Updates asks whether to restart: the keyboard's way to it.
#[gpui_kit::test]
fn a_ready_update_is_asked_about(cx: &mut TestAppContext) {
    let dir = Dir::new("ask");
    let (shell, cx) = shell(&dir, cx);
    let updates = shell.read_with(cx, |s, _| s.updates.clone());
    updates.update(cx, |_, cx| cx.emit(UpdateNotice::Ready("0.1.0".into())));
    cx.run_until_parked();
    let asked = cx.update(|window, cx| crate::dialog::asked(window, cx));
    assert_eq!(asked.expect("a question").0, "Graft 0.1.0 is ready");
}
