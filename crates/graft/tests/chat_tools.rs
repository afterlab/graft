//! `graft mcp --chat`: the program of the assistant's chat reaches the app through it, and nobody else gets anything.

use graft_ipc::side::SideListener;
use std::process::Stdio;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::Command,
};

const GRAFT: &str = env!("CARGO_BIN_EXE_graft");

#[tokio::test(flavor = "multi_thread")]
async fn it_passes_on_what_the_chat_offers() {
    let dir = std::env::temp_dir().join(format!("graft-chat-tools-{}", std::process::id()));
    let side = SideListener::open(&dir).await.unwrap();
    let mut graft = Command::new(GRAFT)
        .args(["mcp", "--chat"])
        .env("GRAFT_CHAT", side.endpoint())
        .env("GRAFT_CHAT_KEY", side.key())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut app = side.accept().await.unwrap();
    let mut stdin = graft.stdin.take().unwrap();
    stdin.write_all(b"a question\n").await.unwrap();
    stdin.flush().await.unwrap();
    let mut got = [0; 11];
    app.read_exact(&mut got).await.unwrap();
    assert_eq!(&got, b"a question\n");
    app.write_all(b"an answer\n").await.unwrap();
    // The app's end: so does the program, with nothing lost and nothing added.
    drop(app);
    let mut said = String::new();
    let mut stdout = graft.stdout.take().unwrap();
    stdout.read_to_string(&mut said).await.unwrap();
    assert_eq!(said, "an answer\n");
    drop(stdin);
    graft.wait().await.unwrap();
    drop(side);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn by_hand_it_says_what_it_is_for() {
    let mut graft = Command::new(GRAFT);
    graft.args(["mcp", "--chat"]).env_remove("GRAFT_CHAT");
    let out = graft.output().await.unwrap();
    assert!(!out.status.success() && out.stdout.is_empty());
    let said = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(said.contains("started by Graft's assistant"), "{said}");
}
