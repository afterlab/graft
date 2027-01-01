//! `graft assets …`: the library of assets from the command line. The same calls as in the app and for agents; here the
//! user is at the keyboard, so paths are shown and a question is asked in the terminal.

use crate::{
    cli::{AddAssetArgs, AssetsCmd, EditAssetArgs},
    engine::{self, Mode},
    exit::{self, CliError, CliResult},
    json_out::{self, AssetShown},
    plugin_git_cmd::confirm,
};
use graft_core::{AssetsExt, EngineApi, types::fs_util::size_label};
use graft_types::{
    Asset, AssetEdit, AssetFile, AssetKind, AssetQuery, AssetSummary, FileInput, FileState,
    NewAsset,
    asset_names::{KnownNames, close_name, name_key},
};
use std::{collections::BTreeMap, fmt::Write, path::PathBuf};

pub async fn run(cmd: AssetsCmd) -> CliResult {
    let config = engine::load_config()?;
    let session = engine::open(Mode::Auto, false, "graft assets", config).await?;
    let result = command(&*session.api, cmd).await;
    session.close().await;
    result
}

async fn command(api: &dyn EngineApi, cmd: AssetsCmd) -> CliResult {
    let assets = api.assets();
    match cmd {
        AssetsCmd::List {
            query,
            kind,
            tag,
            json,
        } => {
            let query = AssetQuery {
                text: query.join(" "),
                kind: kind_of(kind)?,
                tag,
                ..AssetQuery::default()
            };
            let list = assets.list(query).await?;
            if json {
                json_out::assets_list(&list);
                return Ok(exit::OK);
            }
            for a in &list.assets {
                println!("{}", line(a));
            }
            if list.assets.is_empty() {
                println!("no assets");
            }
        }
        AssetsCmd::Show { name, json } => {
            let asset = find(api, &name).await?;
            let shown = AssetShown {
                files: assets.files(asset.id.clone(), None).await?,
                used_by: assets.used_by(asset.id.clone()).await?,
                asset,
            };
            match json {
                true => json_out::assets_show(&shown),
                false => print!("{}", text(&shown)),
            }
        }
        AssetsCmd::Add(args) => return add(api, args).await,
        AssetsCmd::Edit(args) => return edit(api, args).await,
        AssetsCmd::Delete { name, yes } => {
            let asset = find(api, &name).await?;
            let used = titles(&assets.used_by(asset.id.clone()).await?);
            let question = match used.is_empty() {
                true => format!("Delete @{}?", asset.name),
                false => format!("Delete @{}, which {used} uses?", asset.name),
            };
            if !confirm(&question, yes) {
                return Ok(exit::CANCELLED);
            }
            assets.delete(vec![asset.id]).await?;
            println!("deleted @{}; it waits 30 days in Deleted", asset.name);
        }
        AssetsCmd::Export {
            names,
            output,
            all_versions,
        } => {
            let mut ids = Vec::new();
            for name in &names {
                let id = find(api, name).await?.id;
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            let (count, target) = (ids.len(), std::path::absolute(&output)?);
            let bytes = assets.export(ids, target, all_versions).await?;
            let what = many(count, "asset");
            println!("{what}, {} in {}", size_label(bytes), output.display());
        }
        AssetsCmd::Import { file } => {
            let done = assets
                .import(std::path::absolute(&file)?, Vec::new())
                .await?;
            for change in &done {
                println!("{}", line(&AssetSummary::from(&change.asset)));
            }
            println!("took in {}", many(done.len(), "asset"));
        }
    }
    Ok(exit::OK)
}

async fn add(api: &dyn EngineApi, a: AddAssetArgs) -> CliResult {
    let new = NewAsset {
        name: a.name.trim_start_matches('@').to_owned(),
        kind: kind_of(a.kind)?,
        files: inputs(&a.files, &a.label, a.link)?,
        called: a.called.unwrap_or_default(),
        description: a.description.unwrap_or_default(),
        tags: a.tag,
        ..NewAsset::default()
    };
    let made = api.assets().add(new).await?;
    println!("made {}", line(&AssetSummary::from(&made.asset)));
    Ok(exit::OK)
}

async fn edit(api: &dyn EngineApi, a: EditAssetArgs) -> CliResult {
    let asset = find(api, &a.name).await?;
    let now = asset.now().cloned().unwrap_or_default();
    let mut new = inputs(&a.add, &a.label, a.link)?;
    let is = |f: &AssetFile, l: &str| name_key(&f.label) == name_key(l);
    if let Some(l) = a
        .remove
        .iter()
        .find(|l| !now.files.iter().any(|f| is(f, l)))
    {
        let all: Vec<&str> = now.files.iter().map(|f| f.label.as_str()).collect();
        return Err(CliError::usage(format!(
            "@{} has no file {l}; it has {}",
            asset.name,
            all.join(", ")
        )));
    }
    let gone = |f: &AssetFile| a.remove.iter().any(|l| is(f, l));
    let replaced = |f: &AssetFile| a.label.iter().take(a.add.len()).any(|l| is(f, l));
    let lost = now.files.iter().filter(|f| gone(f) || replaced(f));
    let lost: Vec<&str> = lost.map(|f| f.label.as_str()).collect();
    if !lost.is_empty() {
        let word = if a.remove.is_empty() {
            "Replace"
        } else {
            "Remove"
        };
        let question = format!("{word} {} of @{}?", lost.join(", "), asset.name);
        if !confirm(&question, a.yes) {
            return Ok(exit::CANCELLED);
        }
    }
    let files = (!a.add.is_empty() || !a.remove.is_empty()).then(|| {
        let mut out = Vec::new();
        for f in now.files.iter().filter(|f| !gone(f)) {
            // A new file stands where the one it replaces stood.
            let same = |n: &FileInput| n.label.as_ref().is_some_and(|l| is(f, l));
            out.push(match new.iter().position(same) {
                Some(at) => new.remove(at),
                None => FileInput::keep(f.sha256.clone()).label(f.label.clone()),
            });
        }
        out.append(&mut new);
        out
    });
    let edit = AssetEdit {
        name: a.rename.map(|n| n.trim_start_matches('@').to_owned()),
        kind: kind_of(a.kind)?,
        called: a.called,
        description: a.description,
        tags: (!a.tag.is_empty()).then(|| a.tag.into_iter().filter(|t| !t.is_empty()).collect()),
        files,
        ..AssetEdit::default()
    };
    if edit == AssetEdit::default() {
        return Err(CliError::usage(
            "nothing to change: see graft assets edit --help",
        ));
    }
    let done = api.assets().edit(asset.id, asset.rev, edit).await?;
    println!("{}", line(&AssetSummary::from(&done.asset)));
    Ok(exit::OK)
}

fn kind_of(kind: Option<String>) -> CliResult<Option<AssetKind>> {
    kind.map(|k| k.parse()).transpose().map_err(CliError::usage)
}

fn inputs(files: &[PathBuf], labels: &[String], link: bool) -> CliResult<Vec<FileInput>> {
    if labels.len() > files.len() {
        return Err(CliError::usage("there are more --label than files"));
    }
    let mut out = Vec::new();
    for (i, file) in files.iter().enumerate() {
        // The engine may be another process, in another folder.
        let mut input = FileInput::path(std::path::absolute(file)?);
        if let graft_types::FileSource::Path { link: stays, .. } = &mut input.source {
            *stays = link;
        }
        input.label = labels.get(i).cloned();
        out.push(input);
    }
    Ok(out)
}

/// The asset of this name; without one the closest name is said.
async fn find(api: &dyn EngineApi, name: &str) -> CliResult<Asset> {
    if let Some(asset) = api.assets().find(name).await? {
        return Ok(asset);
    }
    let names = api.assets().names().await?;
    let known = KnownNames::new(names.into_iter().map(|n| (n.name, n.labels)));
    let name = name.trim_start_matches('@');
    let close = close_name(name, &known).map(|n| format!("; did you mean @{n}?"));
    Err(CliError::failed(format!(
        "there is no asset called @{name}{}",
        close.unwrap_or_default()
    )))
}

/// `@mira  character  3 pictures, 1 sound  film night  a woman with a green raincoat`
fn line(a: &AssetSummary) -> String {
    let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
    for f in &a.files {
        *kinds.entry(f.kind.as_str()).or_default() += 1;
    }
    let files: Vec<String> = kinds.into_iter().map(|(k, n)| many(n, k)).collect();
    let about = a.description.lines().next().unwrap_or_default().to_owned();
    let all = [
        format!("@{}", a.name),
        a.kind.to_string(),
        files.join(", "),
        a.tags.join(" "),
        about,
    ];
    let all: Vec<String> = all.into_iter().filter(|t| !t.is_empty()).collect();
    all.join("  ")
}

fn many(n: usize, what: &str) -> String {
    match n {
        1 => format!("1 {what}"),
        n => format!("{n} {what}s"),
    }
}

fn titles(uses: &[graft_types::AssetUse]) -> String {
    let mut all: Vec<&str> = uses.iter().map(|u| u.title.as_str()).collect();
    all.dedup();
    all.join(", ")
}

fn text(s: &AssetShown) -> String {
    let (a, now) = (&s.asset, s.asset.now().cloned().unwrap_or_default());
    let mut out = format!("name         @{}\ntype         {}\n", a.name, a.kind);
    let mut row = |name: &str, value: &str| {
        if !value.is_empty() {
            let _ = writeln!(out, "{name:<12} {value}");
        }
    };
    row("called", &now.called);
    row("description", &now.description);
    row("tags", &a.tags.join(", "));
    row("version", &format!("{} of {}", a.current, a.versions.len()));
    row("made by", now.made_by.as_deref().unwrap_or_default());
    for l in &now.loras {
        row("LoRA", &format!("{} ({})", l.name, l.family));
    }
    for f in &s.files {
        let place = match &f.state {
            FileState::Ready { path } => path.display().to_string(),
            FileState::Gone { path } => format!("{} (gone)", path.display()),
            FileState::Changed { path } => format!("{} (changed since)", path.display()),
        };
        row(&f.label, &place);
    }
    row("used in", &titles(&s.used_by));
    out
}
