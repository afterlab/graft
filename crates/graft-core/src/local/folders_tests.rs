//! The outputs folder and the download folder of a running engine.

use crate::{Config, LocalEngine, download, sources::*};
use graft_registry::ModelRoot;
use std::{
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};

fn temp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("graft-folders-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn config(dir: &Path) -> Config {
    let data_dir = dir.join("data");
    Config {
        outputs_dir: data_dir.join("outputs"),
        data_dir,
        ..Config::defaults()
    }
}

fn start(config: Config) -> Arc<LocalEngine> {
    LocalEngine::start(config, true).unwrap()
}

#[test]
fn previews_mirrors_and_worker_settings_apply_to_a_running_engine() {
    let dir = temp("live");
    let engine = start(config(&dir));
    let live = || crate::util::lock(&engine.runtime.workers.config.live_env).clone();
    let has = |name: &str, value: &str| live().iter().any(|(k, v)| k == name && v == value);

    engine.set_preview(&crate::config::PreviewSection {
        method: "none".into(),
        interval_ms: 500,
        size: 768,
    });
    let spec = crate::util::lock(&engine.runtime.workers.config.preview).clone();
    assert_eq!(
        (spec.method.as_str(), spec.min_interval_ms, spec.max_side),
        ("none", 500, 768)
    );

    let mirror = NetworkSettings {
        hf_endpoint: Some("https://mirror.example/".into()),
        ..Default::default()
    };
    engine.set_network(&mirror);
    engine.set_media(&crate::MediaSection {
        ffmpeg: Some("/x/ffmpeg".into()),
        ffprobe: None,
    });
    engine.set_worker_env(&crate::config::WorkersSection {
        attention: "sage".into(),
        ..Default::default()
    });
    assert!(has("HF_ENDPOINT", "https://mirror.example"));
    assert!(has("GRAFT_FFMPEG", "/x/ffmpeg") && has("GRAFT_ATTENTION", "sage"));
    engine.set_network(&NetworkSettings::default());
    assert!(!live().iter().any(|(k, _)| k == "HF_ENDPOINT"));
    assert!(has("GRAFT_ATTENTION", "sage"));
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Commands start the engine inside an async runtime: a start that fails says why there, too.
#[tokio::test]
async fn a_start_that_fails_in_an_async_command_says_why() {
    let dir = temp("fails");
    let config = config(&dir);
    std::fs::create_dir_all(config.data_dir.join("seed-state.json")).unwrap();
    let error = LocalEngine::start(config, true).err().unwrap().to_string();
    assert!(error.contains("seed state"), "{error}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[tokio::test]
async fn a_read_only_data_folder_says_what_to_do() {
    use std::os::unix::fs::PermissionsExt;
    let dir = temp("readonly");
    let config = config(&dir);
    let data = config.data_dir.clone();
    std::fs::create_dir_all(config.wildcards_folder()).unwrap();
    let mode = |m| std::fs::set_permissions(&data, std::fs::Permissions::from_mode(m)).unwrap();
    mode(0o555);
    let started = LocalEngine::start(config, true);
    mode(0o755);
    let error = started.err().unwrap().to_string();
    assert!(
        error.contains("GRAFT_DATA_DIR") && error.contains(&data.display().to_string()),
        "{error}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Downloads a four-byte LoRA from a server on this machine into the engine's download folder.
fn download_into(engine: &LocalEngine, name: &str) -> PathBuf {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/{name}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let mut lines = BufReader::new(stream.try_clone().unwrap()).lines();
            while lines.next().is_some_and(|l| l.is_ok_and(|l| !l.is_empty())) {}
            let head = "HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(format!("{head}lora").as_bytes());
        }
    });
    let model = ResolvedModel {
        key: format!("test:{name}"),
        title: name.into(),
        host: Host::Web,
        source: "127.0.0.1".into(),
        page: None,
        license: None,
        gated: false,
        files: vec![ResolvedFile {
            name: name.into(),
            folder: "loras".into(),
            size: 4,
            sha256: None,
            url,
            origin: None,
        }],
    };
    let files = download::install(
        &model,
        &engine.download_folder(),
        &Auth::default(),
        &NetworkSettings::default(),
        &AtomicBool::new(false),
        &|_| {},
    );
    files.map_err(|e| e.message).unwrap().remove(0).path
}

#[test]
fn a_new_download_folder_is_used_and_searched_at_once() {
    let dir = temp("downloads");
    let engine = start(config(&dir));
    let own = engine.config.own_models();
    assert_eq!(engine.download_folder(), own);

    let (first, second) = (dir.join("first"), dir.join("second"));
    for folder in [&first, &second] {
        std::fs::create_dir_all(folder).unwrap();
    }
    assert!(engine.set_download_folder(first.clone()).is_none());
    let file = download_into(&engine, "one.safetensors");
    assert!(file.starts_with(&first) && file.is_file(), "{file:?}");
    engine.models().scan().unwrap();
    let found = |engine: &LocalEngine| engine.models().list(&Default::default()).len();
    assert_eq!(found(&engine), 1);

    // Another folder: the models of the one before it stay, because it joins the model folders.
    let kept = engine.set_download_folder(second.clone()).unwrap();
    assert_eq!(kept.path, first);
    let listed: Vec<_> = engine.model_folders().into_iter().map(|r| r.path).collect();
    assert_eq!(listed, [first]);
    let file = download_into(&engine, "two.safetensors");
    assert!(file.starts_with(&second), "{file:?}");
    engine.models().scan().unwrap();
    assert_eq!(found(&engine), 2);
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_download_folder_that_is_a_model_folder_stays_in_the_list() {
    let dir = temp("listed");
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    let mut config = config(&dir);
    config.models.roots = vec![ModelRoot {
        path: models.clone(),
        layout: Default::default(),
        read_only: true,
    }];
    let engine = start(config);
    engine.set_download_folder(models.clone());
    assert_eq!(engine.model_folders().len(), 1);
    let searched = engine.models().roots();
    assert_eq!(searched.iter().filter(|r| r.path == models).count(), 1);
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A checkpoint file with one tensor, as a merge node writes it.
fn write_checkpoint(path: &Path) {
    let header = br#"{"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0, 0, 0, 0]);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, bytes).unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn a_merged_checkpoint_is_listed_after_the_run_in_the_outputs_folder_and_a_projects() {
    let dir = temp("merges");
    let engine = start(config(&dir));
    let listed = |engine: &LocalEngine| -> Vec<PathBuf> {
        engine
            .models()
            .list(&Default::default())
            .into_iter()
            .map(|m| m.path)
            .collect()
    };
    assert!(listed(&engine).is_empty());

    // The default folder of the Preferences outputs folder: not made yet, a model folder of Graft's own once it is.
    let usual = engine.outputs_folder().join("merges");
    assert!(!engine.models().roots().iter().any(|r| r.path == usual));
    let first = usual.join("merge_00001.safetensors");
    write_checkpoint(&first);
    engine
        .use_merged_checkpoints(std::slice::from_ref(&usual))
        .await;
    assert_eq!(listed(&engine), std::slice::from_ref(&first));
    assert!(
        engine.model_folders().is_empty(),
        "the folder is not one the user listed"
    );

    // The `merges` folder of a project's outputs folder, which Preferences knows nothing about.
    let project = dir.join("project").join("outputs").join("merges");
    let second = project.join("baked_00001.safetensors");
    write_checkpoint(&second);
    engine
        .use_merged_checkpoints(std::slice::from_ref(&project))
        .await;
    assert_eq!(listed(&engine).len(), 2);
    assert!(engine.model_folders().is_empty());
    drop(engine);

    // It is still searched at the next start.
    let engine = start(config(&dir));
    assert!(engine.models().roots().iter().any(|r| r.path == project));
    engine.scan_models().await.unwrap();
    assert_eq!(listed(&engine).len(), 2);
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_folder_that_cannot_be_opened_does_not_stop_the_start() {
    let dir = temp("gone");
    let file = dir.join("not-a-folder");
    std::fs::write(&file, b"x").unwrap();
    let mut config = config(&dir);
    config.outputs_dir = file.join("outputs");
    config.models.download_dir = Some(file.join("models"));
    let engine = start(config);
    assert_eq!(engine.outputs_folder(), dir.join("data").join("outputs"));
    assert_eq!(engine.download_folder(), engine.config.own_models());
    let problems = engine.folder_problems();
    assert!(problems.outputs.unwrap().contains("not-a-folder"));
    assert!(problems.downloads.is_some());
    // Choosing a folder ends the problem; the Outputs panel keeps the folder before it.
    let next = dir.join("next");
    engine.set_outputs_folder(next.clone());
    assert_eq!(engine.outputs_folder(), next);
    assert!(engine.folder_problems().outputs.is_none());
    let listed = crate::save_folders::remembered(&engine.config.ui_folder());
    assert_eq!(listed, [dir.join("data").join("outputs")]);
    drop(engine);
    let _ = std::fs::remove_dir_all(&dir);
}
