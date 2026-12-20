//! The download against a server on this PC, with an archive made here.

use super::*;
use std::{
    io::{Read, Write},
    net::TcpListener,
    sync::atomic::{AtomicU64, Ordering},
};

/// A tar.gz with a copy of Claude Code beside the adapter, as the real one has.
fn archive(adapter: &str) -> Vec<u8> {
    let gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    let mut tar = tar::Builder::new(gz);
    for (name, body) in [("claude", "theirs"), (adapter, "the adapter")] {
        let mut header = tar::Header::new_gnu();
        header.set_size(body.len() as u64);
        header.set_mode(0o755);
        tar.append_data(&mut header, name, body.as_bytes()).unwrap();
    }
    tar.into_inner().unwrap().finish().unwrap()
}

/// Serves the bytes to whoever asks.
fn serve(body: Vec<u8>) -> String {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/a.tar.gz", server.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in server.incoming() {
            let mut stream = stream.unwrap();
            let mut asked = Vec::new();
            let mut byte = [0; 1];
            while !asked.ends_with(b"\r\n\r\n") && stream.read_exact(&mut byte).is_ok() {
                asked.push(byte[0]);
            }
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(head.as_bytes());
            let _ = stream.write_all(&body);
        }
    });
    url
}

fn made_here(body: &[u8]) -> Archive {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(body);
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    Archive {
        file: "adapter.tar.gz",
        size: body.len() as u64,
        sha256: Box::leak(hex.into_boxed_str()),
    }
}

#[test]
fn only_the_adapter_is_taken_and_an_older_one_goes() {
    let data = std::env::temp_dir().join(format!("graft-adapter-{}", std::process::id()));
    let name = format!("claude-agent-acp{}", std::env::consts::EXE_SUFFIX);
    let body = archive(&name);
    let here = made_here(&body);
    let url = serve(body);
    let old = folder(&data).join("0.100.0");
    std::fs::create_dir_all(&old).unwrap();
    let (cancel, got) = (AtomicBool::new(false), AtomicU64::new(0));
    let count = |bytes| got.store(bytes, Ordering::Relaxed);

    // Another file than the one this Graft knows is not used.
    let other = Archive {
        sha256: made_here(b"something else").sha256,
        ..made_here(b"")
    };
    let other = Archive {
        size: here.size,
        ..other
    };
    assert!(other.install_from(&url, &data, &cancel, &count).is_err());
    assert!(!here.installed(&data).exists());

    let program = here.install_from(&url, &data, &cancel, &count).unwrap();
    assert_eq!(program, here.installed(&data));
    assert_eq!(std::fs::read_to_string(&program).unwrap(), "the adapter");
    assert_eq!(got.load(Ordering::Relaxed), here.size);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&program).unwrap().permissions().mode();
        assert_eq!(mode & 0o111, 0o111);
    }
    let left = |dir: &Path| -> Vec<String> {
        let all = std::fs::read_dir(dir).unwrap().flatten();
        all.map(|e| e.file_name().to_string_lossy().into_owned())
            .collect()
    };
    assert_eq!(left(&folder(&data)), [VERSION]);
    assert_eq!(left(program.parent().unwrap()), [name]);
    std::fs::remove_dir_all(&data).unwrap();
}

#[test]
fn it_comes_from_the_release_of_its_own_project() {
    let Some(archive) = &ARCHIVE else { return };
    let start = "https://github.com/agentclientprotocol/claude-agent-acp/releases/download/v";
    assert!(archive.url().starts_with(start), "{}", archive.url());
    assert_eq!(archive.sha256.len(), 64);
}
