//! An MCP client at the other end of a pipe, and an engine with the shipped node catalog in a folder of its own.

#![allow(dead_code)]

use graft_core::{Config, LocalEngine};
use graft_mcp::GraftMcp;
use rmcp::ServiceExt;
use serde_json::{Value, json};
use std::path::PathBuf;
use tokio::io::{
    AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream, Lines, ReadHalf, WriteHalf,
};

pub struct Agent {
    read: Lines<BufReader<ReadHalf<DuplexStream>>>,
    write: WriteHalf<DuplexStream>,
    id: u64,
    pub dir: PathBuf,
    /// `structuredContent` of the last tool's answer.
    pub structured: Option<Value>,
}

impl Drop for Agent {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Agent {
    pub async fn connect(name: &str) -> Self {
        Self::connect_with(name, || {}).await
    }

    /// `prepare` runs once the agent's folder is there and empty, before the engine starts in it.
    pub async fn connect_with(name: &str, prepare: impl FnOnce()) -> Self {
        Self::connect_set(name, prepare, |_| {}).await
    }

    /// `set` changes the engine's settings before it starts.
    pub async fn connect_set(
        name: &str,
        prepare: impl FnOnce(),
        set: impl FnOnce(&mut Config),
    ) -> Self {
        Self::connect_as(name, "2025-06-18", prepare, set).await
    }

    /// A client that speaks this version of MCP.
    pub async fn connect_as(
        name: &str,
        version: &str,
        prepare: impl FnOnce(),
        set: impl FnOnce(&mut Config),
    ) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-agent-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        prepare();
        let mut config = Config {
            data_dir: dir.join("data"),
            outputs_dir: dir.join("outputs"),
            ..Config::defaults()
        };
        set(&mut config);
        let engine = LocalEngine::start(config, true).unwrap();
        let (ours, theirs) = tokio::io::duplex(1 << 20);
        tokio::spawn(async move {
            let server = GraftMcp::new(engine, false).serve(theirs).await.unwrap();
            let _ = server.waiting().await;
        });
        let (read, write) = tokio::io::split(ours);
        let mut agent = Self {
            read: BufReader::new(read).lines(),
            write,
            id: 0,
            dir,
            structured: None,
        };
        let hello = json!({"protocolVersion": version, "capabilities": {}, "clientInfo": {"name": "agent", "version": "1"}});
        agent.ask("initialize", hello).await;
        agent
            .send(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))
            .await;
        agent
    }

    pub async fn send(&mut self, message: Value) {
        let line = format!("{message}\n");
        self.write.write_all(line.as_bytes()).await.unwrap();
    }

    pub async fn ask(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        let id = self.id;
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))
            .await;
        loop {
            let line = self.read.next_line().await.unwrap().expect("an answer");
            let mut v: Value = serde_json::from_str(&line).unwrap();
            if v["id"] == json!(id) {
                assert!(v.get("error").is_none(), "{method}: {v}");
                return v["result"].take();
            }
        }
    }

    pub async fn tools(&mut self) -> Vec<Value> {
        let list = self.ask("tools/list", json!({})).await;
        list["tools"].as_array().unwrap().clone()
    }

    /// A tool's answer: whether it is an error, and its text blocks as JSON (or as text).
    pub async fn call(&mut self, tool: &str, args: Value) -> (bool, Vec<Value>) {
        let r = self
            .ask("tools/call", json!({"name": tool, "arguments": args}))
            .await;
        let blocks = r["content"].as_array().unwrap().iter();
        self.structured = r.get("structuredContent").cloned();
        let texts = blocks.filter_map(|b| b["text"].as_str());
        let values = texts
            .map(|t| serde_json::from_str(t).unwrap_or_else(|_| json!(t)))
            .collect();
        (r["isError"] == json!(true), values)
    }

    pub async fn ok(&mut self, tool: &str, args: Value) -> Value {
        let (error, mut blocks) = self.call(tool, args).await;
        assert!(!error, "{tool}: {blocks:?}");
        blocks.swap_remove(0)
    }
}
