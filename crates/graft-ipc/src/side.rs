//! A second endpoint beside the engine's, for one purpose and one key: the tools of the assistant's chat, which a program
//! the user chose reaches through `graft mcp --chat`. The same place and the same access rules as [`crate::endpoint`]: a
//! socket in a folder of this user, or a pipe only this user may open. No TCP, no port.

use crate::{
    endpoint::{
        check_endpoint_len, endpoint, prepare_dirs, restrict_file, socket_name, socket_path,
    },
    server::listen,
    token,
};
use interprocess::local_socket::tokio::{Stream, prelude::*};
use rand::Rng;
use std::{io, path::Path, time::Duration};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// How long a client has to show the key.
const HELLO: Duration = Duration::from_secs(5);
const KEY: usize = 64;

/// Listens until it is dropped, which also removes the socket.
pub struct SideListener {
    endpoint: String,
    key: String,
    listener: interprocess::local_socket::tokio::Listener,
}

impl SideListener {
    /// A new endpoint with a new key.
    pub async fn open(data_dir: &Path) -> io::Result<Self> {
        prepare_dirs(data_dir)?;
        let mut bytes = [0u8; KEY / 2];
        rand::rng().fill(&mut bytes);
        let key: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        let name = format!("{:08x}", rand::rng().random::<u32>());
        let engine = endpoint(data_dir);
        let endpoint = match engine.strip_suffix("engine.sock") {
            Some(folder) => format!("{folder}chat-{name}.sock"),
            None => format!("{engine}-chat-{name}"),
        };
        check_endpoint_len(&endpoint)?;
        let listener = listen(&endpoint, Duration::ZERO).await?;
        if let Some(path) = socket_path(&endpoint) {
            restrict_file(&path)?;
        }
        Ok(Self {
            endpoint,
            key,
            listener,
        })
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    /// What a client has to show: 64 characters, good for this listener only.
    pub fn key(&self) -> &str {
        &self.key
    }

    /// The next client that showed the key. One that does not is dropped without a word.
    pub async fn accept(&self) -> io::Result<Stream> {
        loop {
            let mut stream = self.listener.accept().await?;
            let mut shown = [0u8; KEY];
            let read = tokio::time::timeout(HELLO, stream.read_exact(&mut shown)).await;
            let shown = String::from_utf8_lossy(&shown);
            if matches!(read, Ok(Ok(_))) && token::matches(&self.key, &shown) {
                return Ok(stream);
            }
            tracing::warn!("a program without the key was turned away from the chat's tools");
        }
    }
}

impl Drop for SideListener {
    fn drop(&mut self) {
        if let Some(path) = socket_path(&self.endpoint) {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Connects and shows the key.
pub async fn connect(endpoint: &str, key: &str) -> io::Result<Stream> {
    let mut stream = Stream::connect(socket_name(endpoint)?).await?;
    stream.write_all(key.as_bytes()).await?;
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "multi_thread")]
    async fn only_who_shows_the_key_gets_in() {
        let dir = std::env::temp_dir().join(format!("graft-side-{}", std::process::id()));
        let side = SideListener::open(&dir).await.unwrap();
        let (endpoint, key) = (side.endpoint().to_owned(), side.key().to_owned());
        assert_ne!(SideListener::open(&dir).await.unwrap().key(), key);
        let clients = tokio::spawn(async move {
            let mut stranger = connect(&endpoint, &"0".repeat(KEY)).await.unwrap();
            let mut friend = connect(&endpoint, &key).await.unwrap();
            let mut said = String::new();
            // The stranger's connection ends without a word.
            let nothing = stranger.read_to_string(&mut said).await;
            assert!(nothing.is_err() || said.is_empty(), "{said}");
            friend.write_all(b"hello").await.unwrap();
            friend.read_exact(&mut [0u8; 2]).await.unwrap();
        });
        let mut stream = side.accept().await.unwrap();
        let mut said = [0u8; 5];
        stream.read_exact(&mut said).await.unwrap();
        assert_eq!(&said, b"hello");
        stream.write_all(b"ok").await.unwrap();
        clients.await.unwrap();
        let socket = socket_path(side.endpoint());
        drop(side);
        assert!(socket.is_none_or(|s| !s.exists()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
