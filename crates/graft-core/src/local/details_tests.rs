use super::*;
use crate::{Config, EngineApi, OutputQuery};
use serde_json::json;
use std::fs;

struct Home {
    dir: PathBuf,
    engine: Arc<LocalEngine>,
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn home(name: &str) -> Home {
    let dir = std::env::temp_dir().join(format!("graft-details-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("outputs")).unwrap();
    let config = Config {
        data_dir: dir.join("data"),
        outputs_dir: dir.join("outputs"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, true).unwrap();
    Home { dir, engine }
}

fn sha(path: &Path) -> String {
    graft_types::fs_util::sha256_file(path, None).unwrap()
}

/// Outputs as 0.1.5 left them: a run's files, each with the manifest beside it.
fn old_run(dir: &Path, job: &str, names: &[&str]) -> Vec<PathBuf> {
    fs::create_dir_all(dir).unwrap();
    let files: Vec<PathBuf> = names.iter().map(|n| dir.join(n)).collect();
    for f in &files {
        fs::write(f, format!("{job} {}", f.display())).unwrap();
    }
    let outputs: Vec<_> = files
        .iter()
        .map(|f| json!({"node": "n", "port": "p", "index": 0, "file": f.file_name().unwrap().to_str(), "sha256": sha(f)}))
        .collect();
    let app = json!({"version": "0.1.5", "os": "linux"});
    let text = format!(
        "{{\n  \"format\": \"graft.manifest\",\n  \"version\": 1, \"job\": \"{job}\", \"created\": \"\", \"app\": {app}, \"graph\": {{}}, \"seeds\": {{}},
        \"models\": [], \"plugins\": [], \"workers\": [], \"outputs\": {}, \"timings\": {{\"total_ms\": 1, \"nodes\": {{}}}},
        \"cache\": {{\"hits\": 0, \"misses\": 0}}}}",
        json!(outputs)
    );
    for f in &files {
        fs::write(sidecar_path(f), &text).unwrap();
    }
    files
}

fn to(dir: &Path) -> impl Fn(&[PathBuf]) -> Result<(), String> {
    let bin = crate::trash_bin::Bin::Folder(dir.join("bin"));
    fs::create_dir_all(dir.join("bin")).unwrap();
    move |files| bin.delete(files)
}

#[test]
fn old_details_files_are_taken_in_and_only_those() {
    let h = home("tidy");
    let out = h.dir.join("outputs");
    let mut all = old_run(&out, "j1", &["a.mp4", "b.txt"]);
    let own = h.dir.join("own folder");
    all.extend(old_run(&own, "j2", &["c.glb"]));
    save_folders::remember(&h.engine.config.ui_folder(), &own).unwrap();
    // Not Graft's, one whose output is gone, and one whose output was changed.
    fs::write(out.join("mine.json"), "{}").unwrap();
    fs::write(
        out.join("mine.json.graft-manifest.json"),
        "{\"mine\": true}",
    )
    .unwrap();
    let lost = old_run(&out, "j3", &["lost.mp4"]).remove(0);
    fs::remove_file(&lost).unwrap();
    let changed = old_run(&out, "j4", &["changed.mp4"]).remove(0);
    fs::write(&changed, "edited").unwrap();

    let found = h.engine.old_details();
    let mut outputs = found.outputs.clone();
    outputs.sort();
    let mut wanted = all.clone();
    wanted.push(changed.clone());
    wanted.sort();
    assert_eq!((outputs, found.folders), (wanted, 2));
    let before: Vec<String> = all
        .iter()
        .map(|p| fs::read_to_string(sidecar_path(p)).unwrap())
        .collect();
    assert_eq!(
        found.bytes,
        before.iter().map(|t| t.len() as u64).sum::<u64>()
            + sidecar_path(&changed).metadata().unwrap().len()
    );

    // Stopped before the first: nothing went.
    let none = h
        .engine
        .tidy_details(&found.outputs, &to(&h.dir), &|_| false);
    assert!(none.stopped && none.files == 0 && sidecar_path(&all[0]).exists());
    // A trash that refuses leaves them.
    let refused = h
        .engine
        .tidy_details(&found.outputs, &|_| Err("no trash here".into()), &|_| true);
    assert_eq!((refused.files, refused.stayed.len()), (0, 4));
    assert!(sidecar_path(&all[0]).exists());

    let done = h
        .engine
        .tidy_details(&found.outputs, &to(&h.dir), &|_| true);
    assert_eq!(done.files, 3);
    assert_eq!(done.stayed.len(), 1);
    assert!(
        done.stayed[0].0 == changed && done.stayed[0].1.contains("changed"),
        "{:?}",
        done.stayed
    );
    for (path, text) in all.iter().zip(before) {
        assert!(path.is_file() && !sidecar_path(path).exists());
        let now = graft_engine::records::details(Some(h.engine.records()), path)
            .unwrap()
            .unwrap();
        assert_eq!(now.text, text);
    }
    assert!(sidecar_path(&lost).exists() && out.join("mine.json.graft-manifest.json").exists());
    assert_eq!(
        h.engine.old_details().outputs,
        [changed],
        "only the one that stayed"
    );
}

/// What an agent lists and marks is the same whether a file has its details beside it or not.
#[test]
fn outputs_are_listed_and_marked_by_graft_s_own_record() {
    let h = home("list");
    let out = h.dir.join("outputs");
    let old = old_run(&out, "j1", &["old.mp4"]).remove(0);
    let new = out.join("new.txt");
    fs::write(&new, "text").unwrap();
    let text = fs::read_to_string(sidecar_path(&old)).unwrap();
    let kept = [graft_engine::records::Kept {
        path: &new,
        sha256: &sha(&new),
    }];
    h.engine.records().keep("j2", &text, &kept).unwrap();
    fs::write(out.join("mine.txt"), "mine").unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let listed = h.engine.list_outputs(OutputQuery::default()).await.unwrap();
        let mut paths: Vec<PathBuf> = listed.outputs.iter().map(|o| o.path.clone()).collect();
        paths.sort();
        assert_eq!(paths, [new.clone(), old]);
        h.engine
            .mark_outputs(vec![new], Some(crate::OutputMark::Keep))
            .await
            .unwrap();
        let mine = h
            .engine
            .mark_outputs(vec![out.join("mine.txt")], None)
            .await;
        assert!(mine.is_err());
        assert!(
            !h.engine.details_files(None).await.unwrap(),
            "off until asked for"
        );
        assert!(h.engine.details_files(Some(true)).await.unwrap() && h.engine.details_file());
    });
}
