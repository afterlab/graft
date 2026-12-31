//! The downloader's pause, resume and discard, against a file server on this PC and a file of a few kilobytes.

use super::*;
use crate::sources::{Auth, Host, NetworkSettings, ResolvedModel};
use sha2::{Digest, Sha256 as Sha};
use std::{
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

/// One file, sent up to `stop` bytes and then held until released. Each request's start byte is noted.
struct Server {
    body: Vec<u8>,
    stop: Mutex<Option<usize>>,
    released: Condvar,
    starts: Mutex<Vec<usize>>,
}

fn serve(body: Vec<u8>) -> (Arc<Server>, String) {
    let server = Arc::new(Server {
        body,
        stop: Mutex::new(None),
        released: Condvar::new(),
        starts: Mutex::new(Vec::new()),
    });
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!(
        "http://{}/model.gguf",
        listener.local_addr().expect("address")
    );
    let me = server.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let me = me.clone();
            std::thread::spawn(move || drop(me.answer(stream)));
        }
    });
    (server, url)
}

impl Server {
    fn answer(&self, mut stream: std::net::TcpStream) -> std::io::Result<()> {
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut from = 0;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line)? == 0 || line.trim().is_empty() {
                break;
            }
            if let Some(v) = line
                .to_ascii_lowercase()
                .trim()
                .strip_prefix("range: bytes=")
            {
                from = v.trim_end_matches('-').parse().unwrap_or(0);
            }
        }
        self.starts.lock().unwrap().push(from);
        let rest = &self.body[from..];
        let status = if from > 0 {
            "206 Partial Content"
        } else {
            "200 OK"
        };
        write!(
            stream,
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            rest.len()
        )?;
        let at = self
            .stop
            .lock()
            .unwrap()
            .map_or(rest.len(), |s| s.saturating_sub(from));
        stream.write_all(&rest[..at])?;
        stream.flush()?;
        let mut stop = self.stop.lock().unwrap();
        while stop.is_some() {
            stop = self.released.wait(stop).unwrap();
        }
        drop(stop);
        stream.write_all(&rest[at..])
    }

    fn release(&self) {
        *self.stop.lock().unwrap() = None;
        self.released.notify_all();
    }
}

fn model(body: &[u8], url: &str) -> ResolvedModel {
    let sha256 = format!("{:x}", Sha::digest(body));
    ResolvedModel {
        key: "assistant:test".into(),
        title: "Test".into(),
        host: Host::Web,
        source: "127.0.0.1".into(),
        page: None,
        license: None,
        gated: false,
        files: vec![ResolvedFile {
            name: "model.gguf".into(),
            folder: "llm/test".into(),
            size: body.len() as u64,
            sha256: Some(sha256),
            url: url.into(),
            origin: None,
        }],
    }
}

fn temp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("graft-download-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The downloader tells how far it is every 1 MiB, and pauses are noticed then: the file is a few MiB.
fn body() -> Vec<u8> {
    (0..3_000_000u32).map(|i| (i * 31 % 251) as u8).collect()
}

#[test]
fn a_paused_download_keeps_what_came_and_goes_on_from_there() {
    let (body, dir) = (body(), temp("resume"));
    let (server, url) = serve(body.clone());
    let model = model(&body, &url);
    let file = &model.files[0];
    let (net, auth) = (NetworkSettings::default(), Auth::default());
    *server.stop.lock().unwrap() = Some(1_500_000);
    let pause = AtomicBool::new(false);
    let seen = |p: DownloadProgress| {
        if p.done_bytes >= 1 << 20 {
            pause.store(true, Ordering::Relaxed);
            server.release();
        }
    };
    let first = install(&model, &dir, &auth, &net, &pause, &seen);
    assert!(first.is_err(), "pausing ends the call");
    let kept = partial_bytes(file, &dir);
    assert!(kept > 0 && kept < body.len() as u64, "kept {kept}");
    assert!(!in_place(file, &dir));
    // Pressing Resume: the same call again, which asks for the rest only.
    let again = AtomicBool::new(false);
    let done = install(&model, &dir, &auth, &net, &again, &|_| {}).expect("resumed");
    assert_eq!(std::fs::read(&done[0].path).unwrap(), body);
    let starts = server.starts.lock().unwrap().clone();
    assert!(
        starts.len() == 2 && starts[1] > 0,
        "the second request starts late: {starts:?}"
    );
    assert_eq!(partial_bytes(file, &dir), 0, "nothing is left behind");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cancel_removes_the_part_and_a_new_download_starts_from_the_beginning() {
    let (body, dir) = (body(), temp("cancel"));
    let (server, url) = serve(body.clone());
    let model = model(&body, &url);
    let file = &model.files[0];
    let (net, auth) = (NetworkSettings::default(), Auth::default());
    *server.stop.lock().unwrap() = Some(1_500_000);
    let stop = AtomicBool::new(false);
    let seen = |p: DownloadProgress| {
        if p.done_bytes >= 1 << 20 {
            stop.store(true, Ordering::Relaxed);
            server.release();
        }
    };
    assert!(install(&model, &dir, &auth, &net, &stop, &seen).is_err());
    assert!(partial_bytes(file, &dir) > 0);
    discard(file, &dir).unwrap();
    assert_eq!(partial_bytes(file, &dir), 0);
    discard(file, &dir).expect("nothing to remove is no error");
    let again = AtomicBool::new(false);
    install(&model, &dir, &auth, &net, &again, &|_| {}).expect("a whole new download");
    let starts = server.starts.lock().unwrap().clone();
    assert_eq!(starts.last(), Some(&0), "from the beginning: {starts:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Answers each request with the next of `answers`: the head without its first line's version, and the body.
fn scripted(answers: Vec<(String, Vec<u8>)>) -> (Arc<Mutex<Vec<String>>>, String) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    let asked = Arc::new(Mutex::new(Vec::new()));
    let seen = asked.clone();
    std::thread::spawn(move || {
        for (stream, (head, body)) in listener.incoming().flatten().zip(answers) {
            let mut stream = stream;
            let mut reader = BufReader::new(stream.try_clone().expect("clone"));
            let mut text = String::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                    break;
                }
                text.push_str(&line.to_ascii_lowercase());
            }
            seen.lock().unwrap().push(text);
            let _ = write!(stream, "HTTP/1.1 {head}\r\nConnection: close\r\n\r\n");
            let _ = stream.write_all(&body);
        }
    });
    (asked, url)
}

fn plain_link(name: &str, url: &str) -> ResolvedModel {
    let mut m = model(b"", &format!("{url}/{name}"));
    m.files[0] = ResolvedFile {
        name: name.into(),
        size: 0,
        sha256: None,
        ..m.files[0].clone()
    };
    m
}

fn get(m: &ResolvedModel, dir: &Path) -> Result<Vec<InstalledFile>, DownloadError> {
    let never = AtomicBool::new(false);
    let (auth, net) = (Auth::default(), NetworkSettings::default());
    install(m, dir, &auth, &net, &never, &|_| {})
}

/// A link without a hash whose file became another one between two starts: the two are never joined.
#[test]
fn a_plain_link_whose_file_changed_starts_again() {
    let dir = temp("changed");
    let (old, new) = (vec![b'a'; 1000], vec![b'b'; 900]);
    let head = |status: &str, tag: &str, len: usize| {
        format!("{status}\r\nETag: \"{tag}\"\r\nContent-Length: {len}")
    };
    let (asked, url) = scripted(vec![
        // Cut after 400 bytes, then the new file, although only the rest was asked for.
        (head("200 OK", "one", 1000), old[..400].to_vec()),
        (head("200 OK", "two", 900), new.clone()),
    ]);
    let done = get(&plain_link("words.bin", &url), &dir).expect("downloaded");
    assert_eq!(std::fs::read(&done[0].path).unwrap(), new);
    let asked = asked.lock().unwrap().clone();
    assert!(
        asked[1].contains("range: bytes=400-") && asked[1].contains("if-range: \"one\""),
        "{asked:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_web_page_and_a_cut_weights_file_are_not_installed() {
    let dir = temp("not-a-model");
    let page = b"<html>Sign in</html>".to_vec();
    let json = br#"{"w":{"dtype":"U8","shape":[100],"data_offsets":[0,100]}}"#;
    let mut cut = (json.len() as u64).to_le_bytes().to_vec();
    cut.extend_from_slice(json);
    cut.extend([0; 40]);
    let len = page.len();
    let (_, url) = scripted(vec![
        (
            format!("200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {len}"),
            page,
        ),
        // No length: where it ends is all there is to go on.
        ("200 OK".into(), cut),
    ]);
    let name = "net.safetensors";
    for word in ["web page", "only a piece"] {
        let said = get(&plain_link(name, &url), &dir).expect_err("no model");
        assert!(said.message.contains(word), "{said}");
        assert!(!dir.join("llm/test").join(name).exists());
    }
    let _ = std::fs::remove_dir_all(&dir);
}
