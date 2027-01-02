//! Made-up model files of a few bytes, brought in from a folder beside the engine's own.

use super::*;
use crate::{
    ApprovalMode, ApprovalRow, AssetsExt, Config, EngineApi, Preparation, PrepareAction,
    PrepareState,
};
use graft_graph::Origin;
use graft_registry::{ModelMatch, ModelQuery};
use graft_types::{FileInput, FileSource, NewAsset};
use std::{fs, time::Instant};

struct Home {
    dir: PathBuf,
    engine: Arc<LocalEngine>,
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn config(dir: &Path) -> Config {
    let mut config = Config {
        data_dir: dir.join("data"),
        outputs_dir: dir.join("outputs"),
        ..Config::defaults()
    };
    config.models.roots = vec![ModelRoot {
        path: dir.join("theirs"),
        layout: RootLayout::Comfy,
        read_only: true,
    }];
    config
}

async fn start(dir: &Path, headless: bool) -> Arc<LocalEngine> {
    let engine = LocalEngine::start(config(dir), headless).unwrap();
    // The disk of a test machine may have less than Graft leaves free.
    keep_free(&engine, 0).await;
    engine.scan_models().await.unwrap();
    engine
}

async fn keep_free(engine: &LocalEngine, bytes: u64) {
    let limits = crate::StorageLimits {
        keep_free: bytes,
        ..engine.storage_limits()
    };
    engine.set_storage_limits(limits).await;
}

/// A LoRA for SDXL; files with another `fill` have another content and the same size.
fn lora(path: &Path, fill: u8) {
    let name = "lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight";
    let head =
        format!(r#"{{"{name}":{{"dtype":"F16","shape":[4,1280],"data_offsets":[0,10240]}}}}"#);
    let mut bytes = (head.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(head.as_bytes());
    bytes.resize(bytes.len() + 10240, fill);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, bytes).unwrap();
}

impl Home {
    async fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-bring-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("theirs/vae")).unwrap();
        // As the engine says paths: links followed.
        let dir = canonical(&dir);
        let engine = start(&dir, false).await;
        Self { dir, engine }
    }

    fn lora(&self, name: &str, fill: u8) -> PathBuf {
        let path = self.dir.join("downloads").join(name);
        lora(&path, fill);
        path
    }

    fn pickle(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.dir.join("downloads").join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, bytes).unwrap();
        path
    }

    fn place(&self, name: &str) -> PathBuf {
        let parts = name.split('/');
        parts.fold(self.dir.join("data").join("models"), |p, part| p.join(part))
    }

    /// Everything below the download folder, hidden files too.
    fn here(&self) -> Vec<String> {
        fn go(dir: &Path, root: &Path, out: &mut Vec<String>) {
            for e in fs::read_dir(dir).into_iter().flatten().flatten() {
                let path = e.path();
                match path.is_dir() {
                    true => go(&path, root, out),
                    false => {
                        let below = path.strip_prefix(root).unwrap().to_string_lossy();
                        out.push(below.replace('\\', "/"));
                    }
                }
            }
        }
        let (root, mut out) = (self.place(""), Vec::new());
        go(&root, &root, &mut out);
        out.sort();
        out
    }

    /// The answer once the work is over, and the question when one came. `say` runs while it is open.
    async fn asked(
        &self,
        req: ImportModel,
        yes: bool,
        say: impl FnOnce(),
    ) -> (Result<ImportReport>, Option<ApprovalRequest>) {
        let (report, question) = self.answered(req, yes, say).await;
        let report = match report {
            Ok(report) => self.over(report).await,
            no => no,
        };
        (report, question)
    }

    /// A slow disk makes a small copy go on in the background too: waits for its end, and answers as the engine does
    /// when it waited itself.
    async fn over(&self, mut report: ImportReport) -> Result<ImportReport> {
        let Some(id) = report.preparation.take() else {
            return Ok(report);
        };
        let (engine, events) = (&self.engine, self.engine.stream());
        let end = engine.import_ended(&id, &events, Duration::from_secs(60));
        let end = end.await?.expect("the copy ends");
        let place = end.done.expect("where the model is");
        engine.say_what_it_is(&mut report, &place);
        if place != end.to {
            report.same = report.model.iter().cloned().collect();
        }
        report.note = end.note.or(report.note);
        Ok(report)
    }

    /// The answer as it comes, the work may go on.
    async fn answered(
        &self,
        req: ImportModel,
        yes: bool,
        say: impl FnOnce(),
    ) -> (Result<ImportReport>, Option<ApprovalRequest>) {
        let engine = self.engine.clone();
        let task = tokio::spawn(async move { engine.import_model(req).await });
        let (mut question, mut say) = (None, Some(say));
        while !task.is_finished() {
            if question.is_none()
                && let Some(q) = self.engine.pending_approvals().pop()
            {
                say.take().unwrap()();
                let decision = match yes {
                    true => ApprovalDecision::Approved { remember: true },
                    false => ApprovalDecision::Denied { reason: None },
                };
                assert!(self.engine.resolve_approval(&q.id, decision));
                question = Some(q);
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        (task.await.unwrap(), question)
    }

    async fn yes(&self, req: ImportModel) -> Result<ImportReport> {
        let (report, question) = self.asked(req, true, || {}).await;
        assert!(question.is_some() || report.is_err(), "nobody was asked");
        report
    }

    /// As it comes, with the work still going on.
    async fn begun(&self, req: ImportModel) -> Result<ImportReport> {
        let (report, question) = self.answered(req, true, || {}).await;
        assert!(question.is_some() || report.is_err(), "nobody was asked");
        report
    }

    /// Refused before anybody was asked.
    async fn no(&self, req: ImportModel) -> String {
        let (report, question) = self.asked(req, true, || {}).await;
        assert!(question.is_none(), "{question:?}");
        report.expect_err("refused").to_string()
    }

    fn hold(&self, hold: bool) {
        let held = &self.engine.preparing.hold_imports;
        held.store(hold, Ordering::Relaxed);
    }

    /// Waits until a copy has begun to write.
    async fn until_part(&self) {
        let start = Instant::now();
        while !self.here().iter().any(|f| f.ends_with(".part")) {
            let here = self.here();
            assert!(start.elapsed() < Duration::from_secs(60), "{here:?}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    async fn until(&self, id: &str, is: impl Fn(&Preparation) -> bool) -> Preparation {
        let start = Instant::now();
        loop {
            let all = self.engine.preparations().into_iter();
            if let Some(p) = all.into_iter().find(|p| p.id == id && is(p)) {
                return p;
            }
            assert!(
                start.elapsed() < Duration::from_secs(60),
                "{:?}",
                self.engine.preparations()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
}

fn look(path: &Path) -> ImportModel {
    ImportModel {
        path: path.to_path_buf(),
        kind: None,
        folder: None,
        name: None,
        how: ImportHow::Copy,
        start: false,
        origin: Origin::Mcp {
            client: "helper".into(),
        },
    }
}

fn go(path: &Path, how: ImportHow) -> ImportModel {
    ImportModel {
        how,
        start: true,
        ..look(path)
    }
}

fn of_kind(kind: &str, req: ImportModel) -> ImportModel {
    ImportModel {
        kind: Some(kind.into()),
        ..req
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_copy_is_looked_at_asked_about_and_listed() {
    let h = Home::new("copy").await;
    let file = h.lora("soft.safetensors", 1);
    let (seen, question) = h.asked(look(&file), true, || {}).await;
    let seen = seen.unwrap();
    assert!(
        question.is_none() && h.here().is_empty(),
        "a look changes nothing"
    );
    assert_eq!(seen.found.kind.as_ref().unwrap().as_str(), "lora");
    assert_eq!(seen.found.arch.as_ref().unwrap().as_str(), "sdxl");
    assert_eq!(seen.found.dtype.as_deref(), Some("fp16"));
    assert!(!seen.found.can_run_code && seen.model.is_none() && seen.same.is_empty());
    assert_eq!(seen.folders.len(), 1, "never a folder that is only read");
    assert_eq!(seen.folders[0].path, h.place("loras"));
    assert_eq!(seen.name, "soft.safetensors");

    // No setting answers, and a yes is for once.
    let mut policy = h.engine.approval_policy();
    policy.set(ApprovalRow::AgentActions, ApprovalMode::Allow);
    h.engine.set_approval_policy(policy);
    let (done, question) = h.asked(go(&file, ImportHow::Copy), true, || {}).await;
    let (done, question) = (done.unwrap(), question.expect("a question"));
    let ApprovalKind::ImportModel {
        from,
        to,
        bytes,
        how,
        can_run_code,
    } = question.kind
    else {
        panic!("{question:?}")
    };
    assert_eq!(from, file.display().to_string());
    assert_eq!(to, h.place("loras/soft.safetensors").display().to_string());
    assert_eq!(bytes, fs::metadata(&file).unwrap().len());
    assert!(how == ImportHow::Copy && !can_run_code);
    let model = done.model.expect("its row");
    assert_eq!(model.name, "loras/soft.safetensors");
    assert_eq!(model.sha256, Some(hash_file(&file, None).unwrap()));
    assert_eq!(h.here(), ["loras/soft.safetensors"]);
    assert!(done.preparation.is_none() && done.note.is_none() && file.is_file());
    // It is in the list of downloads as done.
    let all = h.engine.preparations();
    assert!(all.len() == 1 && all[0].state == PrepareState::Done);

    // Once more: it is here, and nobody is asked.
    let other = h.lora("another name.safetensors", 1);
    let (again, question) = h.asked(go(&other, ImportHow::Move), true, || {}).await;
    let again = again.unwrap();
    assert!(question.is_none() && other.is_file());
    assert_eq!(again.same.len(), 1);
    assert_eq!(again.model.unwrap().name, "loras/soft.safetensors");
    assert_eq!(h.here(), ["loras/soft.safetensors"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn what_is_no_model_of_the_users_gets_one_answer() {
    let h = Home::new("refused").await;
    let text = h.pickle("letter.txt", b"dear");
    let fake = h.pickle("letter.safetensors", b"dear");
    let folder = h.dir.join("downloads/folder.ckpt");
    fs::create_dir_all(&folder).unwrap();
    // Graft's own data, a copy the library of assets holds, and a file an asset points to.
    let own = h.dir.join("data/ui/own.ckpt");
    fs::create_dir_all(own.parent().unwrap()).unwrap();
    fs::write(&own, b"x").unwrap();
    h.engine.asset_library().set_keep_free(0);
    let notes = h.pickle("notes.txt", b"private");
    let linked = h.pickle("linked.txt", b"private too");
    let mut link = FileInput::path(linked.clone());
    link.source = FileSource::Path {
        path: linked.clone(),
        link: true,
    };
    let new = NewAsset {
        name: "mira".into(),
        files: vec![FileInput::path(notes), link],
        ..NewAsset::default()
    };
    h.engine.assets().add(new).await.unwrap();
    let library = h.engine.asset_library();
    assert!(library.has_file(&linked).unwrap());
    assert!(!library.has_file(&fake).unwrap());
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut all = vec![
        linked,
        h.dir.join("downloads/no such.safetensors"),
        text,
        fake,
        folder,
        own,
        PathBuf::from("relative.ckpt"),
        PathBuf::from("//server/share/a.ckpt"),
        PathBuf::from(r"\\server\share\a.ckpt"),
        PathBuf::from(r"\\.\pipe\a.ckpt"),
        h.dir.clone(),
    ];
    #[cfg(unix)]
    {
        let pipe = h.dir.join("downloads/pipe.ckpt");
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        assert!(made.unwrap().success());
        let to_text = h.dir.join("downloads/link.ckpt");
        std::os::unix::fs::symlink(h.dir.join("downloads/letter.txt"), &to_text).unwrap();
        let to_own = h.dir.join("downloads/own.ckpt");
        std::os::unix::fs::symlink(h.dir.join("data/ui/own.ckpt"), &to_own).unwrap();
        all.extend([pipe, to_text, to_own, PathBuf::from("/dev/null")]);
    }
    for path in all {
        for req in [look(&path), go(&path, ImportHow::Copy)] {
            assert_eq!(h.no(of_kind("upscale", req)).await, REFUSED, "{path:?}");
        }
    }
    assert!(h.here().is_empty());
    // Half a file says so: the user can mend that.
    let half = h.lora("half.safetensors", 1);
    let bytes = fs::read(&half).unwrap();
    fs::write(&half, &bytes[..bytes.len() - 9]).unwrap();
    assert!(h.no(look(&half)).await.contains("ends before"));
}

/// Its bytes are for who loads it: until the yes nobody opens it, and what it is the caller has to say.
#[tokio::test(flavor = "multi_thread")]
async fn a_pickle_file_is_not_opened_before_the_yes() {
    let h = Home::new("pickle").await;
    let file = h.pickle("4x.pth", b"weights");
    #[cfg(unix)]
    let mode = |m| {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&file, fs::Permissions::from_mode(m)).unwrap();
    };
    // Whoever opens it fails.
    #[cfg(unix)]
    mode(0o000);
    let seen = h.engine.import_model(look(&file)).await.unwrap();
    assert!(seen.found.can_run_code && seen.found.kind.is_none() && seen.folders.is_empty());
    let why = h.no(go(&file, ImportHow::Copy)).await;
    assert!(
        why.contains("give its kind") && why.contains("upscale"),
        "{why}"
    );
    let seen = h
        .engine
        .import_model(of_kind("upscale", look(&file)))
        .await
        .unwrap();
    assert_eq!(seen.folders[0].path, h.place("upscale_models"));
    assert!(seen.note.is_none());
    // Graft loads no pickle of that kind: that is said before the question.
    let as_vae = h
        .engine
        .import_model(of_kind("vae", look(&file)))
        .await
        .unwrap();
    assert!(as_vae.note.unwrap().contains("does not load"));
    let why = h.no(of_kind("nonsense", look(&file))).await;
    assert!(why.contains("no kind") && why.contains("lora"), "{why}");

    let (done, question) = h
        .asked(of_kind("upscale", go(&file, ImportHow::Copy)), true, || {
            #[cfg(unix)]
            mode(0o600);
        })
        .await;
    assert!(matches!(
        question.unwrap().kind,
        ApprovalKind::ImportModel {
            can_run_code: true,
            ..
        }
    ));
    let model = done.unwrap().model.unwrap();
    assert_eq!(model.name, "upscale_models/4x.pth");
    assert!(model.detected.unsupported.is_none());

    // The same once more is found out on the way, and leaves nothing new; a link finds it before it is made.
    let twin = h.pickle("twin.pth", b"weights");
    for how in [ImportHow::Copy, ImportHow::Link, ImportHow::Move] {
        let done = h.yes(of_kind("upscale", go(&twin, how))).await.unwrap();
        assert_eq!(done.model.unwrap().name, "upscale_models/4x.pth");
        assert_eq!(done.same.len(), 1);
        assert_eq!(h.here(), ["upscale_models/4x.pth"]);
    }
    assert!(twin.is_file());
    // One that Graft does not know stays, and its row says so.
    let other = h.pickle("odd.pth", b"other weights");
    let done = h
        .yes(of_kind("vae", go(&other, ImportHow::Copy)))
        .await
        .unwrap();
    assert!(done.model.unwrap().detected.unsupported.is_some() && done.note.is_some());
    assert!(h.place("vae/odd.pth").is_file());
}

#[tokio::test(flavor = "multi_thread")]
async fn names_and_folders_are_checked_and_nothing_is_written_over() {
    let h = Home::new("names").await;
    let file = h.lora("a.safetensors", 1);
    lora(&h.place("loras/a.safetensors"), 2);
    h.engine.scan_models().await.unwrap();
    let seen = h.engine.import_model(look(&file)).await.unwrap();
    assert_eq!(seen.taken.as_deref(), Some("a.safetensors"));
    assert_eq!(seen.name, "a-2.safetensors");
    let why = h.no(go(&file, ImportHow::Copy)).await;
    assert!(why.contains("a-2.safetensors is free"), "{why}");
    let named = |name: &str| ImportModel {
        name: Some(name.into()),
        ..go(&file, ImportHow::Copy)
    };
    for bad in [
        "../b.safetensors",
        "b\\c.safetensors",
        ".b.safetensors",
        "nul.safetensors",
        "b:c",
    ] {
        assert!(h.no(named(bad)).await.contains("is no name"), "{bad}");
    }
    assert!(h.no(named("b.ckpt")).await.contains("end in .safetensors"));
    let to = |folder: PathBuf| ImportModel {
        folder: Some(folder),
        ..named("b")
    };
    for bad in [h.dir.join("theirs/loras"), h.dir.clone(), h.place("vae")] {
        let why = h.no(to(bad)).await;
        assert!(
            why.contains(&h.place("loras").display().to_string()),
            "{why}"
        );
    }
    assert!(h.no(of_kind("vae", named("b"))).await.contains("is a lora"));
    let done = h.yes(to(h.place("loras"))).await.unwrap();
    assert_eq!(done.model.unwrap().name, "loras/b.safetensors");
    assert_eq!(h.here(), ["loras/a.safetensors", "loras/b.safetensors"]);

    // The name went to another file while the question was open.
    for how in [ImportHow::Copy, ImportHow::Move, ImportHow::Link] {
        let file = h.lora("c.safetensors", 3);
        let place = h.place("loras/c.safetensors");
        let (late, _) = h
            .asked(go(&file, how), true, || {
                fs::write(&place, b"theirs").unwrap()
            })
            .await;
        let why = late.unwrap_err().to_string();
        assert!(why.contains("c-2.safetensors is free"), "{why}");
        assert_eq!(fs::read(&place).unwrap(), b"theirs");
        assert!(file.is_file());
        fs::remove_file(&place).unwrap();
    }
    assert_eq!(h.here(), ["loras/a.safetensors", "loras/b.safetensors"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_no_and_a_file_that_changed_bring_nothing() {
    let h = Home::new("no").await;
    for how in [ImportHow::Copy, ImportHow::Move, ImportHow::Link] {
        let file = h.lora("a.safetensors", 1);
        let (no, question) = h.asked(go(&file, how), false, || {}).await;
        assert!(question.is_some() && matches!(no, Err(CoreError::Denied { .. })));
        let (late, _) = h.asked(go(&file, how), true, || lora(&file, 7)).await;
        assert_eq!(late.unwrap_err().to_string(), CHANGED);
        assert!(file.is_file() && h.here().is_empty());
    }
    // Without the app there is nobody to ask.
    let other = Home::new("headless").await;
    let headless = start(&other.dir.join("alone"), true).await;
    let file = other.lora("a.safetensors", 1);
    assert!(headless.import_model(look(&file)).await.is_ok());
    let no = headless.import_model(go(&file, ImportHow::Copy)).await;
    assert!(matches!(no, Err(CoreError::Denied { .. })), "{no:?}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_move_and_a_link() {
    let h = Home::new("move").await;
    let file = h.lora("a.safetensors", 1);
    let moved = h.yes(go(&file, ImportHow::Move)).await.unwrap();
    assert_eq!(moved.model.unwrap().name, "loras/a.safetensors");
    assert!(!file.exists() && h.engine.preparations().is_empty());

    let file = h.lora("b.safetensors", 2);
    let linked = h.yes(go(&file, ImportHow::Link)).await.unwrap();
    assert_eq!(linked.model.unwrap().name, "loras/b.safetensors");
    assert!(file.is_file());
    assert_eq!(
        fs::read(h.place("loras/b.safetensors")).unwrap(),
        fs::read(&file).unwrap()
    );
    #[cfg(unix)]
    assert_eq!(fs::read_link(h.place("loras/b.safetensors")).unwrap(), file);

    // A file of a folder Graft only reads is in the list already, and is not taken out of it.
    let theirs = h.dir.join("theirs/vae/c.safetensors");
    lora(&theirs, 3);
    h.engine.scan_models().await.unwrap();
    assert!(
        h.no(go(&theirs, ImportHow::Move))
            .await
            .contains("only reads")
    );
    let (here, question) = h.asked(go(&theirs, ImportHow::Copy), true, || {}).await;
    assert!(question.is_none());
    assert_eq!(here.unwrap().model.unwrap().path, theirs);
    assert!(theirs.is_file());
}

fn plan(h: &Home, from: &Path, to: &str, moves: bool) -> ImportPlan {
    ImportPlan {
        from: from.to_path_buf(),
        stamp: FileStamp::of(from).unwrap(),
        to: h.place(to),
        moves,
        done: None,
        note: None,
    }
}

/// To another drive a move is a copy that is compared, and only then the old file goes.
#[tokio::test(flavor = "multi_thread")]
async fn a_move_to_another_drive_copies_first() {
    let h = Home::new("drives").await;
    let name = "loras/a.safetensors";
    let file = h.lora("a.safetensors", 1);
    let bytes = fs::read(&file).unwrap();
    h.hold(true);
    let p = h
        .engine
        .start_import(plan(&h, &file, name, true), name.into(), Origin::Ui)
        .unwrap();
    h.until(&p.id, |p| p.files[0].note.is_some()).await;
    assert!(file.is_file() && !h.place(name).exists());
    h.hold(false);
    h.until(&p.id, |p| p.state == PrepareState::Done).await;
    assert!(!file.exists());
    assert_eq!(fs::read(h.place(name)).unwrap(), bytes);

    // One that is written to on the way is neither taken nor lost.
    let file = h.lora("b.safetensors", 2);
    h.hold(true);
    let name = "loras/b.safetensors";
    let p = h
        .engine
        .start_import(plan(&h, &file, name, true), name.into(), Origin::Ui)
        .unwrap();
    h.until(&p.id, |p| p.files[0].note.is_some()).await;
    lora(&file, 9);
    h.hold(false);
    let p = h.until(&p.id, |p| p.state == PrepareState::Failed).await;
    assert_eq!(p.files[0].problem.as_ref().unwrap().message, CHANGED);
    assert!(file.is_file());
    assert_eq!(h.here(), ["loras/a.safetensors"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_copy_goes_on_in_the_background() {
    let h = Home::new("long").await;
    let file = h.lora("a.safetensors", 1);
    h.hold(true);
    let begun = h.begun(go(&file, ImportHow::Copy)).await.unwrap();
    let id = begun.preparation.expect("it goes on");
    assert!(begun.model.is_none());
    let listed = h.engine.list_preparations().await.unwrap();
    let p = listed
        .iter()
        .find(|p| p.id == id)
        .expect("in the list of downloads");
    assert_eq!(
        (p.title.as_str(), p.state),
        ("a.safetensors", PrepareState::Downloading)
    );
    h.until_part().await;
    assert_eq!(h.here().len(), 1, "the part");
    assert!(h.engine.models().list(&ModelQuery::default()).is_empty());
    // Its room is taken, on its own drive.
    assert_eq!(
        h.engine.download_room().promised,
        fs::metadata(&file).unwrap().len()
    );

    h.engine
        .control_preparation(&id, PrepareAction::Pause)
        .unwrap();
    h.until(&id, |p| p.state == PrepareState::Paused && !p.stopping)
        .await;
    assert!(h.here().is_empty());
    h.engine
        .control_preparation(&id, PrepareAction::Resume)
        .unwrap();
    h.until(&id, |p| p.files[0].note.is_some()).await;
    h.engine
        .control_preparation(&id, PrepareAction::Cancel)
        .unwrap();
    h.until(&id, |p| p.state == PrepareState::Cancelled && !p.stopping)
        .await;
    assert!(h.here().is_empty(), "the part goes");
    assert!(file.is_file());

    // Who waits for a copy hears that it was cancelled. Where that took so long that nobody waited any more, once more.
    let began = Instant::now();
    loop {
        let engine = h.engine.clone();
        let cancel = tokio::spawn(async move {
            loop {
                let all = engine.preparations();
                if let Some(p) = all.iter().find(|p| p.state == PrepareState::Downloading) {
                    return engine
                        .control_preparation(&p.id, PrepareAction::Cancel)
                        .unwrap();
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        });
        let no = h.begun(go(&file, ImportHow::Copy)).await;
        cancel.await.unwrap();
        if let Ok(ImportReport {
            preparation: Some(id),
            ..
        }) = &no
            && began.elapsed() < Duration::from_secs(60)
        {
            h.until(id, |p| p.state == PrepareState::Cancelled && !p.stopping)
                .await;
            continue;
        }
        assert!(matches!(no, Err(CoreError::Denied { .. })), "{no:?}");
        break;
    }

    // Graft closes in the middle: the copy goes on at the next start, with the yes it had.
    let begun = h.begun(go(&file, ImportHow::Copy)).await.unwrap();
    let id = begun.preparation.unwrap();
    h.engine.shutdown().await;
    assert_eq!(h.here(), Vec::<String>::new());
    let engine = start(&h.dir, false).await;
    let start = Instant::now();
    while !h.place("loras/a.safetensors").is_file() {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "{:?}",
            engine.preparations()
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(engine.preparations().iter().any(|p| p.id == id));
    engine.shutdown().await;
}

/// Everybody sees a copy in the list a moment before it begins: cancelled there, it never does.
#[tokio::test(flavor = "multi_thread")]
async fn a_copy_cancelled_before_it_begins_does_not_begin() {
    let h = Home::new("early").await;
    let file = h.lora("a.safetensors", 1);
    let name = "loras/a.safetensors";
    h.hold(true);
    let p = h
        .engine
        .start_import(plan(&h, &file, name, false), name.into(), Origin::Ui)
        .unwrap();
    h.engine
        .control_preparation(&p.id, PrepareAction::Cancel)
        .unwrap();
    h.until(&p.id, |p| !p.stopping).await;
    h.engine.go_again(&p.id);
    h.hold(false);
    tokio::time::sleep(Duration::from_millis(200)).await;
    let all = h.engine.preparations();
    assert_eq!(all[0].state, PrepareState::Cancelled);
    assert!(h.here().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_disk_without_room_is_said_before_the_question() {
    let h = Home::new("full").await;
    let file = h.lora("a.safetensors", 1);
    keep_free(&h.engine, 1 << 60).await;
    let why = h.no(go(&file, ImportHow::Copy)).await;
    assert!(why.contains("Free some space"), "{why}");
    assert!(h.here().is_empty());
    // A link needs none.
    assert!(h.yes(go(&file, ImportHow::Link)).await.is_ok());
    // Room that goes while it is copied ends it.
    let p = {
        h.hold(true);
        let file = h.lora("b.safetensors", 2);
        let name = "loras/b.safetensors";
        h.engine
            .start_import(plan(&h, &file, name, false), name.into(), Origin::Ui)
            .unwrap()
    };
    // The room is looked at every two seconds from the moment the part is made.
    h.until_part().await;
    tokio::time::sleep(Duration::from_millis(2100)).await;
    h.hold(false);
    let p = h.until(&p.id, |p| p.state == PrepareState::Failed).await;
    assert!(
        p.files[0]
            .problem
            .as_ref()
            .unwrap()
            .message
            .contains("free space")
    );
    assert_eq!(h.here(), ["loras/a.safetensors"]);
}

/// A folder nobody may write to is no place to offer.
#[cfg(unix)]
#[tokio::test(flavor = "multi_thread")]
async fn a_folder_that_cannot_be_written_is_not_offered() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let h = Home::new("closed").await;
    let file = h.lora("a.safetensors", 1);
    let root = h.place("");
    let mode = |m| fs::set_permissions(&root, fs::Permissions::from_mode(m)).unwrap();
    mode(0o555);
    let seen = h.engine.import_model(look(&file)).await;
    let why = h.no(go(&file, ImportHow::Copy)).await;
    mode(0o755);
    // Who runs the tests as root may write everywhere.
    if seen.unwrap().folders.is_empty() {
        assert!(why.contains("no model folder"), "{why}");
    }
    // Nor one that leads into a folder Graft only reads.
    symlink(h.dir.join("theirs/vae"), h.place("loras")).unwrap();
    assert!(
        h.engine
            .import_model(look(&file))
            .await
            .unwrap()
            .folders
            .is_empty()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_workflows_name_finds_its_file_after_a_look_at_the_folders() {
    let h = Home::new("find").await;
    let find = |resolve: &str, rescan| ModelFind {
        query: ModelQuery {
            kind: Some("lora".into()),
            arch: Some("sdxl".into()),
            ..ModelQuery::default()
        },
        resolve: Some(resolve.into()),
        rescan,
    };
    // Where no watcher sees it at once.
    lora(&h.dir.join("theirs/loras/soft light.safetensors"), 1);
    let found = h
        .engine
        .find_models(find("loras/soft light.safetensors", true))
        .await
        .unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].fits, Some(ModelMatch::Exact));
    let found = h
        .engine
        .find_models(find("soft-light_fp16.safetensors", false))
        .await
        .unwrap();
    assert_eq!(found[0].fits, Some(ModelMatch::Compatible));
    let all = h.engine.find_models(ModelFind::default()).await.unwrap();
    assert!(all.len() == 1 && all[0].fits.is_none());
}
