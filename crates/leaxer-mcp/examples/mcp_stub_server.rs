//! The MCP server over stdio against the in-memory stub engine, for scripted sessions
//! (`mcp_session` starts it). `--headless` makes approvals deny, as `leaxer mcp --headless` does.
//!
//!   cargo run -p leaxer-mcp --example mcp_stub_server -- [--headless] [--out DIR]

use leaxer_ipc::stub::StubEngine;
use leaxer_mcp::LeaxerMcp;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut headless = false;
    let mut out = std::env::temp_dir().join("leaxer-mcp-stub");
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--headless" => headless = true,
            "--out" => out = args.next().ok_or("--out needs a directory")?.into(),
            other => return Err(format!("unknown argument {other}").into()),
        }
    }
    let engine = StubEngine::new(&out, headless);
    LeaxerMcp::new(engine, !headless).serve_stdio().await?;
    Ok(())
}
