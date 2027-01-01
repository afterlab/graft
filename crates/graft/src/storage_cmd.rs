//! `graft storage status | clear | details-files`: what the running Graft (or none) holds on the disk, and what it saves.

use crate::{
    cli::{ClearWhat, OnOff, StorageCmd},
    engine::{self, Mode},
    exit::{self, CliResult},
    json_out,
    plugin_git_cmd::confirm,
};
use graft_core::{StoragePart, StorageState, StorageUse, types::fs_util::size_label};

pub async fn run(cmd: StorageCmd) -> CliResult {
    let config = engine::load_config()?;
    let session = engine::open(Mode::Auto, false, "graft storage", config).await?;
    let result = match cmd {
        StorageCmd::Status { json } => session.api.storage().await.map(|state| {
            if json {
                json_out::storage_status(&state);
            } else {
                print!("{}", text(&state));
            }
        }),
        StorageCmd::Clear { what, yes } => clear(&*session.api, what, yes).await,
        StorageCmd::DetailsFiles { set } => details_files(&*session.api, set).await,
    };
    session.close().await;
    result?;
    Ok(exit::OK)
}

async fn clear(
    api: &dyn graft_core::EngineApi,
    what: ClearWhat,
    yes: bool,
) -> graft_core::Result<()> {
    let state = api.storage().await?;
    let (part, question) = match what {
        ClearWhat::Previews => (
            StoragePart::Temp,
            format!(
                "Delete the temporary files nothing uses (of {})?",
                size_label(state.temp.bytes)
            ),
        ),
        ClearWhat::Cache => (
            StoragePart::Cache,
            format!(
                "Empty the disk cache ({})? Those results are computed again when they are needed.",
                size_label(state.cache.bytes)
            ),
        ),
    };
    if confirm(&question, yes) {
        let cleared = api.clear_storage(part).await?;
        println!("removed {}", size_label(cleared.bytes));
    }
    Ok(())
}

/// Kept in the config file first: an engine that hears of it follows from its next run on.
async fn details_files(
    api: &dyn graft_core::EngineApi,
    set: Option<OnOff>,
) -> graft_core::Result<()> {
    let set = set.map(|s| s == OnOff::On);
    if let Some(on) = set {
        let cwd = std::env::current_dir().unwrap_or_default();
        let file = graft_core::Layers::discover(&cwd).user_file;
        let kept = match file {
            Some(file) => graft_core::config_file::update(&file, |doc| {
                let on = graft_core::config_file::value(on);
                graft_core::config_file::set(doc, "outputs", "details_file", on);
            }),
            None => Err("this system names no config folder".into()),
        };
        kept.map_err(|message| graft_core::CoreError::Other { message })?;
    }
    let on = api.details_files(set).await?;
    println!(
        "details files beside outputs: {}",
        if on { "on" } else { "off" }
    );
    Ok(())
}

fn text(s: &StorageState) -> String {
    let of = |u: &StorageUse| format!("{} of {}", size_label(u.bytes), size_label(u.limit));
    let free = s.free.map_or("not known".into(), size_label);
    let mut out = format!(
        "previews    {}\ndisk cache  {}\nfree        {free} ({} stays free)\n",
        of(&s.temp),
        of(&s.cache),
        size_label(s.keep_free)
    );
    if let Some(p) = &s.paused {
        out += &p.message;
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pause_is_said_below_the_sizes() {
        let mut state = StorageState {
            temp: StorageUse {
                bytes: 2_000_000_000,
                limit: 5_000_000_000,
            },
            free: Some(3_000_000_000),
            ..Default::default()
        };
        let calm = text(&state);
        assert!(calm.contains("2.0 GB of 5.0 GB"), "{calm}");
        assert_eq!(calm.lines().count(), 3);
        state.paused = Some(graft_core::QueuePause {
            reason: graft_core::PauseReason::DiskSpace,
            message: "Paused: disk space.".into(),
            folder: "/data".into(),
            free: 1,
            needed: 2,
            fault: None,
        });
        assert!(text(&state).ends_with("Paused: disk space.\n"));
    }
}
