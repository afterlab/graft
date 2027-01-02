use super::*;
use serde_json::json;

struct Home {
    dir: PathBuf,
    records: Records,
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

impl Home {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-records-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("outputs")).unwrap();
        let records = Records::open(dir.join("data"), false);
        Self { dir, records }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.dir.join("outputs").join(name)
    }

    fn file(&self, name: &str, content: &str) -> PathBuf {
        let path = self.path(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, content).unwrap();
        path
    }

    /// Files a run saved, with their record.
    fn run(&self, run: &str, files: &[(&str, &str)]) -> Vec<PathBuf> {
        let paths: Vec<PathBuf> = files.iter().map(|(n, c)| self.file(n, c)).collect();
        let hashes: Vec<String> = paths.iter().map(|p| sha(p)).collect();
        let kept = paths
            .iter()
            .zip(&hashes)
            .map(|(path, sha256)| Kept { path, sha256 });
        self.records
            .keep(run, &manifest(run, &paths), &kept.collect::<Vec<_>>())
            .unwrap();
        paths
    }

    /// The same records, as the next start or another engine reads them.
    fn again(&self) -> Records {
        Records::open(self.dir.join("data"), false)
    }

    fn job(&self, path: &Path) -> Option<String> {
        job(&self.records, path)
    }
}

fn sha(path: &Path) -> String {
    fs_util::sha256_file(path, None).unwrap()
}

fn manifest(job: &str, files: &[PathBuf]) -> String {
    let outputs: Vec<_> = files
        .iter()
        .enumerate()
        .map(|(i, p)| json!({"node": "n", "port": "files", "index": i, "file": p.file_name().unwrap().to_str(), "sha256": sha(p)}))
        .collect();
    json!({
        "format": "graft.manifest", "version": 1, "job": job, "created": "", "app": {"version": "", "os": ""},
        "graph": {"nodes": {}}, "seeds": {"n": 7}, "models": [], "plugins": [], "workers": [], "outputs": outputs,
        "timings": {"total_ms": 1, "nodes": {}}, "cache": {"hits": 0, "misses": 0}
    })
    .to_string()
}

fn job(records: &Records, path: &Path) -> Option<String> {
    let found = details(Some(records), path).unwrap()?;
    let all: serde_json::Value = serde_json::from_str(&found.text).unwrap();
    Some(all["job"].as_str().unwrap().to_owned())
}

fn at(path: &Path, when: SystemTime) {
    let file = File::options().write(true).open(path).unwrap();
    file.set_modified(when).unwrap();
}

fn later() -> SystemTime {
    SystemTime::now() + Duration::from_secs(60)
}

#[test]
fn one_record_serves_every_output_of_a_run_and_the_next_start() {
    let home = Home::new("one");
    let files = home.run(
        "j1",
        &[("a.mp4", "film"), ("b.txt", "text"), ("sub/c.glb", "mesh")],
    );
    for records in [&home.records, &home.again()] {
        for file in &files {
            assert_eq!(
                job(records, file).as_deref(),
                Some("j1"),
                "{}",
                file.display()
            );
            assert!(is_output(Some(records), file, &file.metadata().unwrap()));
        }
    }
    assert_eq!(fs::read_dir(home.dir.join("data/runs")).unwrap().count(), 1);
    let names: Vec<_> = fs::read_dir(home.dir.join("outputs"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name())
        .collect();
    assert_eq!(names.len(), 3, "nothing but the outputs: {names:?}");
    // The plain copy an answer names is made again when it had to go.
    let plain = home.records.plain_of(&files[0]).unwrap();
    fs::remove_file(&plain).unwrap();
    assert!(named_by_record(&plain).unwrap().contains("graft.manifest") && !plain.exists());
    assert!(present(&plain).is_file());
}

#[test]
fn what_lies_beside_a_file_comes_first_then_the_record_then_nothing() {
    let home = Home::new("order");
    let a = home.run("j1", &[("a.wav", "sound")]).remove(0);
    fs::write(
        sidecar_path(&a),
        manifest("beside", std::slice::from_ref(&a)),
    )
    .unwrap();
    let from = |p: &Path| details(Some(&home.records), p).unwrap().map(|d| d.from);
    assert_eq!(
        (home.job(&a).as_deref(), from(&a)),
        (Some("beside"), Some(DetailsFrom::Beside))
    );
    fs::remove_file(sidecar_path(&a)).unwrap();
    assert_eq!(from(&a), Some(DetailsFrom::Kept));
    let inside = details_or(None, &a, || Some("{}".into())).unwrap();
    assert_eq!(inside.unwrap().from, DetailsFrom::Inside);
    let other = home.file("other.wav", "noise");
    assert_eq!(home.job(&other), None);
    assert!(!is_output(
        Some(&home.records),
        &other,
        &other.metadata().unwrap()
    ));
}

/// Another program writes a file of the same name, even of the same size.
#[test]
fn a_replaced_file_does_not_show_the_details_of_the_one_before() {
    let home = Home::new("replaced");
    let a = home.run("j1", &[("a.txt", "one")]).remove(0);
    fs::write(&a, "two").unwrap();
    at(&a, later());
    assert_eq!(home.job(&a), None);
    assert!(!is_output(Some(&home.records), &a, &a.metadata().unwrap()));
    // The same with a manifest beside it.
    let b = home.file("b.txt", "one");
    fs::write(sidecar_path(&b), manifest("old", std::slice::from_ref(&b))).unwrap();
    at(&b, later());
    assert_eq!(
        home.job(&b).as_deref(),
        Some("old"),
        "only its time is another"
    );
    fs::write(&b, "new").unwrap();
    at(&b, later());
    assert_eq!(home.job(&b), None);
    // A program that only touched it leaves it what it is.
    fs::write(&a, "one").unwrap();
    at(&a, later() + Duration::from_secs(1));
    assert_eq!(home.job(&a).as_deref(), Some("j1"));
}

#[test]
fn a_file_moved_outside_graft_is_found_by_its_content() {
    let home = Home::new("moved");
    let a = home.run("j1", &[("a.mp4", "first film")]).remove(0);
    let away = home.path("kept/renamed.mp4");
    fs::create_dir_all(away.parent().unwrap()).unwrap();
    fs::rename(&a, &away).unwrap();
    // The next run takes the free name before anybody looked.
    home.run("j2", &[("a.mp4", "other film")]);
    assert_eq!(job(&home.again(), &away).as_deref(), Some("j1"));
    assert_eq!(home.job(&away).as_deref(), Some("j1"));
    assert_eq!(home.job(&a).as_deref(), Some("j2"));
    // A copy has the details too, and so has the original.
    let copy = home.path("copy.mp4");
    fs::copy(&a, &copy).unwrap();
    assert_eq!(
        (home.job(&copy).as_deref(), home.job(&a).as_deref()),
        (Some("j2"), Some("j2"))
    );
}

#[test]
fn a_file_graft_moves_or_copies_takes_its_record_along() {
    let home = Home::new("sent");
    let a = home.run("j1", &[("a.mp4", "film")]).remove(0);
    let (b, c) = (home.path("b.mp4"), home.path("c.mp4"));
    fs::rename(&a, &b).unwrap();
    home.records.sent(&a, &b, true);
    assert!(home.records.plain_of(&b).is_some(), "without reading it");
    let time = b.metadata().unwrap().modified().unwrap();
    fs::copy(&b, &c).unwrap();
    at(&c, time);
    home.records.sent(&b, &c, false);
    assert!(home.records.plain_of(&b).is_some() && home.records.plain_of(&c).is_some());
    // What was there under the name is another file now: nothing goes along.
    fs::write(&b, "another one").unwrap();
    home.records
        .sent(&b, &home.file("d.mp4", "another one"), false);
    assert_eq!(home.job(&home.path("d.mp4")), None);
}

#[test]
fn records_go_a_month_after_their_files_but_not_with_an_unplugged_disk() {
    let home = Home::new("sweep");
    let a = home.run("j1", &[("a.mp4", "gone")]).remove(0);
    let b = home.run("j2", &[("b.mp4", "stays")]).remove(0);
    let usb = home.run("j3", &[("usb.mp4", "elsewhere")]).remove(0);
    // As if it had been saved on a disk that is not there now.
    let line = Line {
        p: "/nowhere/stick/usb.mp4".into(),
        on: "/nowhere/stick".into(),
        ..home.records.line(&usb, &sha(&usb), "j3").unwrap()
    };
    home.records.add(&[line]).unwrap();
    fs::remove_file(&usb).unwrap();
    fs::remove_file(&a).unwrap();
    let runs = || fs::read_dir(home.dir.join("data/runs")).unwrap().count();
    let (today, month) = (now(), GONE_FOR.as_secs() + 10);
    assert_eq!(home.records.sweep_at(today).unwrap(), Swept::default());
    // It comes back from the trash, and goes again: the month starts anew.
    fs::write(&a, "gone").unwrap();
    assert_eq!(
        home.again().sweep_at(today + month).unwrap(),
        Swept { files: 1, runs: 0 },
        "the other usb.mp4"
    );
    fs::remove_file(&a).unwrap();
    assert_eq!(
        home.records.sweep_at(today + month).unwrap(),
        Swept::default()
    );
    assert_eq!(runs(), 3);
    let swept = home.again().sweep_at(today + 2 * month + 10).unwrap();
    assert_eq!((swept, runs()), (Swept { files: 1, runs: 1 }, 2));
    assert_eq!(home.job(&b).as_deref(), Some("j2"));
    assert!(home.records.book().at("/nowhere/stick/usb.mp4").is_some());
}

/// The index is rewritten when most of it is history, and another engine notices.
#[test]
fn the_index_stays_small_and_two_engines_see_the_same() {
    let home = Home::new("two");
    let other = home.again();
    let a = home.run("j1", &[("a.txt", "a")]).remove(0);
    assert_eq!(job(&other, &a).as_deref(), Some("j1"));
    let b = home.file("b.txt", "b");
    other
        .keep(
            "j2",
            &manifest("j2", std::slice::from_ref(&b)),
            &[Kept {
                path: &b,
                sha256: &sha(&b),
            }],
        )
        .unwrap();
    assert_eq!(home.job(&b).as_deref(), Some("j2"));
    let line = home.records.line(&a, &sha(&a), "j1").unwrap();
    home.records.add(&vec![line; 1200]).unwrap();
    home.records.sweep().unwrap();
    let text = fs::read_to_string(home.records.index()).unwrap();
    assert_eq!(text.lines().count(), 3, "a head and two files");
    for records in [&home.records, &other] {
        assert_eq!(
            (job(records, &a).as_deref(), job(records, &b).as_deref()),
            (Some("j1"), Some("j2"))
        );
    }
}

/// The computer went down in the middle of a line.
#[test]
fn a_line_that_was_cut_off_costs_only_itself() {
    let home = Home::new("cut");
    let a = home.run("j1", &[("a.txt", "a")]).remove(0);
    let mut file = File::options()
        .append(true)
        .open(home.records.index())
        .unwrap();
    file.write_all(b"{\"p\":\"/half").unwrap();
    drop(file);
    let b = home.run("j2", &[("b.txt", "b")]).remove(0);
    let again = home.again();
    assert_eq!(
        (job(&again, &a).as_deref(), job(&again, &b).as_deref()),
        (Some("j1"), Some("j2"))
    );
}

#[test]
fn a_details_file_is_taken_in_only_when_it_is_one_of_this_file() {
    let home = Home::new("adopt");
    let (a, b) = (home.file("a.mp4", "a"), home.file("b.mp4", "b"));
    let text = manifest("old", &[a.clone(), b.clone()]);
    for p in [&a, &b] {
        fs::write(sidecar_path(p), &text).unwrap();
        home.records.adopt(p).unwrap();
        assert!(sidecar_path(p).exists(), "who asks for it takes it away");
        fs::remove_file(sidecar_path(p)).unwrap();
        assert_eq!(details(Some(&home.again()), p).unwrap().unwrap().text, text);
    }
    assert_eq!(
        fs::read_dir(home.dir.join("data/runs")).unwrap().count(),
        1,
        "one for both"
    );
    let c = home.file("c.json", "{}");
    for (beside, why) in [
        ("{}", "no details file"),
        ("{\"mine\": 1}", "no details file"),
        (text.as_str(), "changed"),
    ] {
        fs::write(sidecar_path(&c), beside).unwrap();
        let e = home.records.adopt(&c).unwrap_err();
        assert!(e.contains(why), "{e}");
    }
    assert_eq!(home.records.text_of(&c, u64::MAX), None);
}

/// 1,000 runs of a workflow with 200 nodes, and a list of 10,000 files. `cargo test --release -p graft-engine scale --
/// --ignored --nocapture` prints sizes and times.
#[test]
#[ignore = "measures"]
fn scale() {
    let home = Home::new("scale");
    let node = |n: usize| {
        json!({"type": format!("graft.core@1.0/Node{}", n % 40), "pos": [n * 37 % 4000, n * 91 % 3000], "size": [280, 160],
            "title": format!("Step {n}"), "inputs": {
                "a": {"link": {"node": format!("n{}", n / 2), "port": "out"}}, "strength": {"const": {"value": n as f64 / 7.0}},
                "text": {"const": {"value": format!("a long prompt about scene {n}, soft light, film grain, {}", "wide shot, ".repeat(n % 12))}}}})
    };
    let nodes: serde_json::Map<String, serde_json::Value> =
        (0..200).map(|n| (format!("n{n}"), node(n))).collect();
    let mut all: serde_json::Value = serde_json::from_str(&manifest("j", &[])).unwrap();
    all["graph"] = json!({"nodes": nodes});
    all["timings"]["nodes"] = (0..200)
        .map(|n| (format!("n{n}"), json!(n * 13)))
        .collect::<serde_json::Map<_, _>>()
        .into();
    let (mut plain, start) = (0, Instant::now());
    for run in 0..1000 {
        all["seeds"] = (0..20)
            .map(|n| (format!("n{n}"), json!(run * 7919 + n)))
            .collect::<serde_json::Map<_, _>>()
            .into();
        let text = serde_json::to_string_pretty(&all).unwrap();
        plain = text.len();
        let paths: Vec<PathBuf> = (0..10)
            .map(|i| home.file(&format!("o_{run:04}_{i}.mp4"), &format!("{run} {i}")))
            .collect();
        let hashes: Vec<String> = paths.iter().map(|p| sha(p)).collect();
        let kept: Vec<Kept> = paths
            .iter()
            .zip(&hashes)
            .map(|(path, sha256)| Kept { path, sha256 })
            .collect();
        home.records
            .keep(&format!("j{run:031}"), &text, &kept)
            .unwrap();
    }
    let per_run = start.elapsed() / 1000;
    let size = |dir: &str| -> u64 {
        fs::read_dir(home.dir.join("data").join(dir))
            .unwrap()
            .flatten()
            .map(|e| e.metadata().unwrap().len())
            .sum()
    };
    let index = home.records.index().metadata().unwrap().len();
    println!(
        "one manifest {plain} bytes; 1,000 runs: runs {} index {index} open {}; {per_run:?} a run",
        size("runs"),
        size("open")
    );
    println!(
        "beside each of the 10,000 files it would be {}",
        plain * 10_000
    );
    let list = |records: Option<&Records>| {
        let start = Instant::now();
        let files = fs::read_dir(home.dir.join("outputs")).unwrap().flatten();
        let n = files
            .filter(|e| is_output(records, &e.path(), &e.metadata().unwrap()))
            .count();
        (n, start.elapsed())
    };
    let again = home.again();
    println!(
        "first list {:?}, again {:?}",
        list(Some(&again)),
        list(Some(&again))
    );
    let start = Instant::now();
    details(Some(&again), &home.path("o_0500_5.mp4"))
        .unwrap()
        .unwrap();
    println!("details of one {:?}", start.elapsed());
    let start = Instant::now();
    again.sweep().unwrap();
    println!("clean-up {:?}", start.elapsed());
    for e in fs::read_dir(home.dir.join("outputs")).unwrap().flatten() {
        fs::write(sidecar_path(&e.path()), "{}").unwrap();
    }
    println!("as before, with a file beside each {:?}", list(None));
}
