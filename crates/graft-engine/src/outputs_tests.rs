//! Where the manifest of a run goes: into Graft's records always, beside the outputs when it is asked for.

use crate::{
    CacheMode, JobId, JobSpec, JobStatus, OutputRecord, RunManifest, StorageLimits,
    manifest::sidecar_path,
    records::{self, DetailsFrom},
    runtime::Runtime,
    storage::tests::{folder, node, plan, runtime},
};
use graft_graph::Hold;
use graft_types::{ConstValue, FileRef, NodeSpec, PortName, Writes};
use serde_json::json;
use std::path::{Path, PathBuf};

fn spec() -> NodeSpec {
    serde_json::from_value(json!({
        "id": "Save", "version": "1.0", "title": "", "category": "t", "inputs": [], "output_node": true,
        "outputs": [{"name": "film", "ty": "File<video/mp4>"}, {"name": "picture", "ty": "File<image/png>"},
            {"name": "look", "ty": "File<text/plain>"}],
        "implementations": [{"worker": "rust", "entry": "t.save"}]
    }))
    .unwrap()
}

/// Saves a clip and a picture, and shows a text from the session's folder.
fn save_node() -> &'static graft_std::RustNode {
    static NODE: std::sync::LazyLock<graft_std::RustNode> =
        std::sync::LazyLock::new(|| graft_std::RustNode {
            spec: spec(),
            run: |ctx, _| {
                let temp = ctx.temp_dir.expect("a session folder");
                std::fs::create_dir_all(temp)?;
                let out = temp.ancestors().nth(3).unwrap().join("outputs");
                let n = std::fs::read_dir(&out)?.count();
                let (film, picture) =
                    (out.join(format!("f{n}.mp4")), out.join(format!("p{n}.png")));
                std::fs::write(&film, format!("film {n}"))?;
                let mut png = png::Encoder::new(std::fs::File::create(&picture)?, 1, 1);
                png.set_color(png::ColorType::Grayscale);
                let mut png = png.write_header().unwrap();
                png.write_image_data(&[n as u8]).unwrap();
                png.finish().unwrap();
                let look = temp.join("look.txt");
                std::fs::write(&look, "text")?;
                let file = |p: &Path| {
                    graft_std::RValue::Const(ConstValue::File(FileRef {
                        path: p.to_string_lossy().into_owned(),
                        sha256: None,
                    }))
                };
                Ok([("film", &film), ("picture", &picture), ("look", &look)]
                    .map(|(name, p)| (PortName::new(name), file(p)))
                    .into())
            },
            want: None,
        });
    &NODE
}

async fn run(rt: &Runtime, n: u32) -> Vec<OutputRecord> {
    run_held(rt, n, spec(), Default::default()).await
}

async fn run_held(rt: &Runtime, n: u32, spec: NodeSpec, hold: Hold) -> Vec<OutputRecord> {
    let holding = crate::Holding {
        hold,
        ..Default::default()
    };
    let job = rt.enqueue(JobSpec {
        job: JobId::fresh(),
        title: String::new(),
        compile: Box::new(move || Ok(plan(vec![node("save", spec, "t.save", Some(n))]))),
        priority: 0,
        cache: CacheMode::Use,
        input_dir: None,
        outputs_dir: None,
        batch: None,
        doc: None,
        files: Vec::new(),
        holding,
        by: None,
        values: [("save:n".to_owned(), serde_json::json!(n))].into(),
        shown: Default::default(),
    });
    let end = rt.wait(&job).await.unwrap();
    assert_eq!(end.status, JobStatus::Succeeded, "{:?}", end.error);
    let mut outputs = end.outputs;
    outputs.sort_by(|a, b| a.port.cmp(&b.port));
    outputs
}

fn manifest_of(text: &str) -> RunManifest {
    serde_json::from_str(text).unwrap()
}

fn names(dir: &Path) -> Vec<String> {
    let all = std::fs::read_dir(dir.join("outputs")).unwrap().flatten();
    let mut names: Vec<String> = all.map(|e| e.file_name().into_string().unwrap()).collect();
    names.sort();
    names
}

#[tokio::test(flavor = "multi_thread")]
async fn only_the_outputs_lie_in_the_outputs_folder_until_more_is_asked_for() {
    let dir = folder("details");
    let rt = runtime(
        &dir,
        StorageLimits {
            keep_free: 0,
            ..StorageLimits::default()
        },
    );
    rt.set_rust_nodes(|entry| (entry == "t.save").then(save_node));
    let details = |p: &PathBuf| records::details(Some(rt.records()), p).unwrap().unwrap();

    let off = run(&rt, 1).await;
    assert_eq!(names(&dir), ["f0.mp4", "p0.png"]);
    for o in &off {
        // What an answer names is there, and is the manifest of this run with every hash.
        let named = manifest_of(&std::fs::read_to_string(&o.manifest).unwrap());
        assert_eq!(named.job, o.job.0);
        assert!(named.outputs.iter().all(|o| !o.sha256.is_empty()));
        assert_eq!(manifest_of(&details(&o.path).text).job, o.job.0);
    }
    assert_eq!(details(&off[0].path).from, DetailsFrom::Kept);
    assert_eq!(
        off[1].manifest,
        sidecar_path(&off[1].path),
        "a preview has it in the session folder"
    );
    let inside = crate::png_meta::manifest_from_png(&off[2].path)
        .unwrap()
        .unwrap();
    assert_eq!(
        manifest_of(&inside).job,
        off[2].job.0,
        "a PNG carries it as before"
    );
    assert_eq!(manifest_of(&inside).values["save:n"], 1, "and the values");

    // The same again comes from the cache: its record is the first run's, and it says so.
    let again = run(&rt, 1).await;
    assert_eq!(
        (&again[0].path, &again[0].manifest),
        (&off[0].path, &off[0].manifest)
    );
    assert_eq!(manifest_of(&details(&again[0].path).text).job, off[0].job.0);

    // From the next run on, without a restart.
    rt.records().set_beside(true);
    let on = run(&rt, 2).await;
    assert_eq!(
        names(&dir),
        [
            "f0.mp4",
            "f2.mp4",
            "f2.mp4.graft-manifest.json",
            "p0.png",
            "p2.png",
            "p2.png.graft-manifest.json"
        ]
    );
    assert_eq!(on[0].manifest, sidecar_path(&on[0].path));
    assert_eq!(details(&on[0].path).from, DetailsFrom::Beside);
    std::fs::remove_file(&on[0].manifest).unwrap();
    assert_eq!(
        details(&on[0].path).from,
        DetailsFrom::Kept,
        "nothing is lost with it"
    );
    rt.records().set_beside(false);
    run(&rt, 3).await;
    assert_eq!(
        names(&dir).iter().filter(|n| n.ends_with("json")).count(),
        1
    );
    drop(rt);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A run that holds files leaves nothing about a file outside its session: no record, no details file, and a picture it only
/// shows stays as it is. One that holds requests only saves for real, and its files are known like any other.
#[tokio::test(flavor = "multi_thread")]
async fn a_held_run_leaves_no_record() {
    let dir = folder("details-held");
    let rt = runtime(
        &dir,
        StorageLimits {
            keep_free: 0,
            ..StorageLimits::default()
        },
    );
    rt.set_rust_nodes(|entry| (entry == "t.save").then(save_node));
    rt.records().set_beside(true);
    // It says that it writes for the session only, so it runs; what it gives lies in the outputs folder all the same.
    let shows = NodeSpec {
        writes: Some(Writes::Session),
        ..spec()
    };
    let files = Hold {
        files: true,
        requests: false,
    };
    let held = run_held(&rt, 1, shows, files).await;
    assert_eq!(held.len(), 3);
    assert_eq!(names(&dir), ["f0.mp4", "p0.png"]);
    assert!(
        held[1].manifest.is_file(),
        "a preview has its own in the session folder"
    );
    for o in [&held[0], &held[2]] {
        let known = records::details(Some(rt.records()), &o.path).unwrap();
        assert_eq!(known, None, "{}", o.path.display());
        assert!(!o.manifest.exists());
    }

    let requests = Hold {
        requests: true,
        files: false,
    };
    let saved = run_held(&rt, 2, spec(), requests).await;
    assert!(saved.iter().all(|o| o.manifest.is_file()));
    assert!(
        records::details(Some(rt.records()), &saved[0].path)
            .unwrap()
            .is_some()
    );
    drop(rt);
    std::fs::remove_dir_all(&dir).unwrap();
}
