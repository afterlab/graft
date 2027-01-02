//! The downloader against a local HTTP server: a first download, a resume, a restart when the server
//! ignores the range, a dropped connection and a wrong checksum. These run on every platform CI
//! covers; the first one is the Windows "Access is denied (os error 5)" failure of 0.1.0-alpha.1.

use super::*;
use crate::models::{
    DeclaredEntry,
    download::{download, going::READ, plan},
};
use sha2::{Digest, Sha256};
use std::{
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    path::PathBuf,
    sync::{Arc, Mutex, atomic::AtomicBool},
    thread,
};

#[derive(Clone, Copy)]
enum Mode {
    /// Answers a range request with 206 and the rest.
    Ranges,
    /// Always 200 and the whole file.
    IgnoreRange,
    /// Like `Ranges`, but the first answer stops after this many bytes.
    DropFirstAfter(usize),
    /// Like `Ranges`, but every answer stops after this many bytes.
    DropEachAfter(usize),
}

/// A one-file server on 127.0.0.1; `ranges` records each request's `Range` start (`None`: no range).
struct Server {
    url: String,
    ranges: Arc<Mutex<Vec<Option<usize>>>>,
}

fn serve(body: Vec<u8>, mode: Mode) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!(
        "http://{}/file.bin",
        listener.local_addr().expect("address")
    );
    let ranges = Arc::new(Mutex::new(Vec::new()));
    let seen = ranges.clone();
    thread::spawn(move || {
        for (n, stream) in listener.incoming().enumerate() {
            let Ok(mut stream) = stream else { continue };
            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
            let mut range = None;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim_end().is_empty() {
                    break;
                }
                let line = line.trim_end().to_ascii_lowercase();
                if let Some(v) = line.strip_prefix("range: bytes=") {
                    range = v.trim_end_matches('-').parse::<usize>().ok();
                }
            }
            seen.lock().unwrap().push(range);
            let from = match mode {
                Mode::IgnoreRange => 0,
                _ => range.unwrap_or(0),
            };
            let rest = &body[from..];
            let head = if from > 0 {
                format!(
                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {from}-{}/{}\r\nConnection: close\r\n\r\n",
                    rest.len(),
                    body.len() - 1,
                    body.len()
                )
            } else {
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    rest.len()
                )
            };
            let send = match mode {
                Mode::DropFirstAfter(k) if n == 0 => &rest[..k],
                Mode::DropEachAfter(k) => &rest[..k.min(rest.len())],
                _ => rest,
            };
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(send);
            let _ = stream.flush();
        }
    });
    Server { url, ranges }
}

fn body(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 31 % 251) as u8).collect()
}

fn sha(bytes: &[u8]) -> String {
    graft_types::fs_util::hex(&Sha256::digest(bytes))
}

/// A fresh folder for one test; the `.part` file goes in it.
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("graft-fetch-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("scratch folder");
    dir
}

fn run(server: &Server, part: &Path, data: &[u8], sha256: &str) -> Result<(), DownloadError> {
    let never = AtomicBool::new(false);
    let sink = Sink {
        progress: &|_| {},
        note: &|_| {},
        cancel: &never,
    };
    fetch(
        &agent(),
        &server.url,
        None,
        part,
        data.len() as u64,
        sha256,
        &sink,
    )
}

#[test]
fn first_download_writes_the_whole_file() {
    let data = body(600_000);
    let server = serve(data.clone(), Mode::Ranges);
    let dir = scratch("first");
    let part = dir.join("file.part");
    run(&server, &part, &data, &sha(&data)).expect("first download");
    assert_eq!(fs::read(&part).unwrap(), data);
    assert_eq!(*server.ranges.lock().unwrap(), vec![None]);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn resume_continues_from_the_bytes_on_disk() {
    let data = body(400_000);
    let server = serve(data.clone(), Mode::Ranges);
    let dir = scratch("resume");
    let part = dir.join("file.part");
    fs::write(&part, &data[..123_456]).unwrap();
    run(&server, &part, &data, &sha(&data)).expect("resumed download");
    assert_eq!(fs::read(&part).unwrap(), data);
    assert_eq!(*server.ranges.lock().unwrap(), vec![Some(123_456)]);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_server_that_ignores_the_range_restarts_the_file() {
    let data = body(300_000);
    let server = serve(data.clone(), Mode::IgnoreRange);
    let dir = scratch("restart");
    let part = dir.join("file.part");
    // Bytes that are not the file's: kept they would corrupt it, so the restart must truncate.
    fs::write(&part, vec![b'x'; 50_000]).unwrap();
    run(&server, &part, &data, &sha(&data)).expect("restarted download");
    assert_eq!(fs::read(&part).unwrap(), data);
    assert_eq!(*server.ranges.lock().unwrap(), vec![Some(50_000)]);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_dropped_connection_resumes_with_a_range() {
    let data = body(200_000);
    let server = serve(data.clone(), Mode::DropFirstAfter(70_000));
    let dir = scratch("dropped");
    let part = dir.join("file.part");
    run(&server, &part, &data, &sha(&data)).expect("download after a drop");
    assert_eq!(fs::read(&part).unwrap(), data);
    assert_eq!(*server.ranges.lock().unwrap(), vec![None, Some(70_000)]);
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_wrong_checksum_downloads_once_more_then_fails() {
    let data = body(10_000);
    let server = serve(data.clone(), Mode::Ranges);
    let dir = scratch("checksum");
    let part = dir.join("file.part");
    let err = run(&server, &part, &data, &"0".repeat(64)).expect_err("checksum mismatch");
    assert_eq!(err.kind, ErrorKind::Checksum);
    assert!(!part.exists(), "a part that does not verify is removed");
    assert_eq!(*server.ranges.lock().unwrap(), vec![None, None]);
    let _ = fs::remove_dir_all(dir);
}

/// The root cause of the alpha.1 failure, pinned on every Windows run: an append-only handle carries only
/// FILE_APPEND_DATA, and truncating (SetEndOfFile) needs FILE_WRITE_DATA, so `set_len` on it fails with
/// "Access is denied" (os error 5). The write handle `get` opens now truncates. Linux and Wine allow both,
/// which is why this went unseen.
#[cfg(windows)]
#[test]
fn windows_refuses_to_truncate_an_append_only_handle() {
    let dir = scratch("append-only");
    let part = dir.join("file.part");
    let append = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&part)
        .unwrap();
    let err = append
        .set_len(0)
        .expect_err("Windows truncated an append-only handle");
    assert_eq!(err.raw_os_error(), Some(5), "{err}");
    drop(append);
    let write = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(&part)
        .unwrap();
    write.set_len(0).expect("a write handle truncates");
    drop(write);
    let _ = fs::remove_dir_all(dir);
}

/// A lost connection says what is kept: the bar of whoever watches must not jump back to the start of the file.
#[test]
fn a_lost_connection_does_not_take_back_what_is_here() {
    let data = body(3 << 20);
    let server = serve(data.clone(), Mode::DropFirstAfter(2 << 20));
    let dir = scratch("kept");
    let model: graft_types::DeclaredModel = serde_json::from_value(serde_json::json!({
        "id": "net", "title": "Net", "kind": "diffusion_model", "source": {"type": "url"},
        "files": [{"path": "net.safetensors", "size": data.len(), "sha256": sha(&data), "url": server.url}]
    }))
    .expect("a declaration");
    let entry = DeclaredEntry::new(graft_types::PluginName::new("test.pack"), model);
    let (never, told) = (AtomicBool::new(false), Mutex::new(Vec::new()));
    let hear = |p: crate::models::download::DownloadProgress| {
        told.lock().unwrap().push((p.done_bytes, p.message));
    };
    download(&entry, &dir.join("models"), None, &never, &hear).expect("download");
    let told = told.into_inner().unwrap();
    let lost = |m: &Option<String>| m.as_ref().is_some_and(|m| m.starts_with("connection lost"));
    let (done, _) = told.iter().find(|(_, m)| lost(m)).expect("it says so");
    assert_eq!(*done, 2 << 20, "{told:?}");
    let _ = fs::remove_dir_all(&dir);
}

/// A single file that sits in a folder of its repo: fetched from there, installed by its file name.
#[test]
fn a_declared_file_in_a_repo_folder_is_installed_by_its_name() {
    let data = body(40_000);
    let server = serve(data.clone(), Mode::Ranges);
    let dir = scratch("declared");
    let model: graft_types::DeclaredModel = serde_json::from_value(serde_json::json!({
        "id": "encoder", "title": "Encoder", "kind": "text_encoder", "source": {"type": "url"},
        "files": [{"path": "split_files/text_encoders/te.safetensors", "size": data.len(), "sha256": sha(&data), "url": server.url}]
    }))
    .expect("a declaration");
    let entry = DeclaredEntry::new(graft_types::PluginName::new("test.pack"), model);
    let root = dir.join("models");
    let never = AtomicBool::new(false);
    let installed = download(&entry, &root, None, &never, &|_| {}).expect("download");
    assert_eq!(
        installed,
        root.join("text_encoder/test.pack/te.safetensors")
    );
    assert_eq!(fs::read(&installed).expect("the file"), data);
    assert!(plan(&entry, &root).installed);
    let left: Vec<_> = fs::read_dir(installed.parent().unwrap())
        .expect("folder")
        .flatten()
        .map(|e| e.file_name())
        .collect();
    assert_eq!(left, ["te.safetensors"], "the staging folder is gone");
    let _ = fs::remove_dir_all(&dir);
}

/// As [`run`], where waiting takes no time; the notes come too.
fn run_fast(
    server: &Server,
    part: &Path,
    data: &[u8],
    cancel: &AtomicBool,
    hear: &dyn Fn(&str),
) -> Result<(), DownloadError> {
    let sink = Sink {
        progress: &|_| {},
        note: &|m| hear(&m),
        cancel,
    };
    let (size, ms) = (data.len() as u64, Duration::from_millis(1));
    let sha256 = sha(data);
    fetch_within(&agent(), &server.url, None, part, size, &sha256, &sink, ms)
}

#[test]
fn a_connection_that_drops_after_each_megabyte_brings_the_whole_file() {
    let data = body(12_000_000);
    let server = serve(data.clone(), Mode::DropEachAfter(1_000_000));
    let dir = scratch("each");
    let part = dir.join("file.part");
    let notes = Mutex::new(Vec::new());
    let hear = |m: &str| notes.lock().unwrap().push(m.to_owned());
    run_fast(&server, &part, &data, &AtomicBool::new(false), &hear).expect("it gets on");
    assert_eq!(fs::read(&part).unwrap(), data);
    assert_eq!(server.ranges.lock().unwrap().len(), 12);
    // The wait begins anew too.
    let notes = notes.into_inner().unwrap();
    assert!(notes.len() == 11 && notes.iter().all(|n| n.contains("in 4 s (attempt 2 of 6)")));
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn a_server_that_gives_nothing_is_asked_six_times() {
    let data = body(3_000_000);
    let dir = scratch("nothing");
    let part = dir.join("file.part");
    fs::write(&part, &data[..1_500_000]).unwrap();
    let server = serve(data.clone(), Mode::DropEachAfter(0));
    let never = AtomicBool::new(false);
    let err = run_fast(&server, &part, &data, &never, &|_| {}).expect_err("nothing came");
    assert_eq!(err.kind, ErrorKind::Network);
    assert_eq!(server.ranges.lock().unwrap().len(), 6);
    assert_eq!(fs::metadata(&part).unwrap().len(), 1_500_000, "it is kept");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn what_is_here_is_read_once_however_often_the_connection_drops() {
    let data = body(3_000_000);
    let server = serve(data.clone(), Mode::DropEachAfter(1_000_000));
    let dir = scratch("once");
    let part = dir.join("file.part");
    fs::write(&part, &data[..500_000]).unwrap();
    let (never, notes) = (AtomicBool::new(false), Mutex::new(Vec::new()));
    let hear = |m: &str| notes.lock().unwrap().push(m.to_owned());
    let before = READ.get();
    run_fast(&server, &part, &data, &never, &hear).expect("downloaded");
    assert_eq!(fs::read(&part).unwrap(), data);
    assert_eq!(server.ranges.lock().unwrap().len(), 3, "two drops");
    assert_eq!(READ.get() - before, 500_000);
    let notes = notes.into_inner().unwrap();
    let said = notes.iter().filter(|n| *n == "checking what is here");
    assert_eq!(said.count(), 1, "{notes:?}");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn reading_what_is_here_can_be_stopped() {
    let data = body(40_000_000);
    let server = serve(data.clone(), Mode::Ranges);
    let dir = scratch("stopped");
    let part = dir.join("file.part");
    fs::write(&part, &data[..39_000_000]).unwrap();
    let cancel = AtomicBool::new(false);
    let hear = |_: &str| cancel.store(true, Ordering::Relaxed);
    let before = READ.get();
    let err = run_fast(&server, &part, &data, &cancel, &hear).expect_err("stopped");
    assert_eq!(err.kind, ErrorKind::Cancelled);
    assert!(READ.get() - before <= 1_000_000, "{}", READ.get() - before);
    assert!(server.ranges.lock().unwrap().is_empty());
    assert_eq!(fs::metadata(&part).unwrap().len(), 39_000_000);
    let _ = fs::remove_dir_all(dir);
}
