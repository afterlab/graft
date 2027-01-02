//! The `nvidia-smi` lookup against a stand-in (`examples/fake_nvidia_smi.rs`, built by
//! `cargo build -p graft-workers --example fake_nvidia_smi`, as CI does): found outside PATH in the
//! Windows install folders, run, parsed, and given up on after the time limit.

use super::*;

const QUICK: Duration = Duration::from_secs(10);

/// The tests that copy the stand-in and start it take turns: on Linux a program cannot be started while
/// another thread's copy of it is still open for writing (ETXTBSY, "Text file busy").
static TURN: Mutex<()> = Mutex::new(());

fn turn() -> std::sync::MutexGuard<'static, ()> {
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn compute_capability_and_sysmem_fallback_tables() {
    assert_eq!(parse_compute_cap("6.1\n8.9\n"), Some((6, 1)));
    assert_eq!(parse_compute_cap("[N/A]\n"), None);
    let two = "NVIDIA GeForce RTX 4090, 8.9\nNVIDIA GeForce GTX 1080, 6.1\n";
    assert_eq!(parse_oldest_card(two), Some(("GTX 1080".into(), (6, 1))));
    let one = "NVIDIA RTX A2000, [N/A]\n";
    assert_eq!(parse_oldest_card(one), None);
    assert!(sysmem_fallback_warning("581.57", true).is_some());
    assert!(sysmem_fallback_warning("536.40", true).is_some());
    assert!(sysmem_fallback_warning("536.23", true).is_none());
    assert!(sysmem_fallback_warning("581.57", false).is_none());
}

#[test]
fn parses_driver_and_memory_lines() {
    assert_eq!(parse_driver("581.57\n"), Some((581, "581.57".into())));
    assert_eq!(
        parse_driver("\n  560.35.03\n560.35.03\n"),
        Some((560, "560.35.03".into()))
    );
    assert_eq!(parse_driver("No devices were found"), None);
    assert_eq!(parse_vram("1024, 24576\n"), Some((1024 << 20, 24576 << 20)));
    assert_eq!(parse_vram("[N/A], [N/A]"), None);
}

#[test]
fn parses_the_cards_and_leaves_out_hidden_ones() {
    let text =
        "0, NVIDIA GeForce RTX 3060, 12288\n1, NVIDIA RTX A2000, Laptop, 8192\n2, Broken, [N/A]\n";
    let names = |visible| -> Vec<(String, u64)> {
        let cards = parse_cards(text, visible).into_iter();
        cards.map(|c| (c.name, c.total >> 20)).collect()
    };
    let (first, second) = (
        ("NVIDIA GeForce RTX 3060".to_owned(), 12288),
        ("NVIDIA RTX A2000, Laptop".to_owned(), 8192),
    );
    assert_eq!(names(None), [first.clone(), second.clone()]);
    assert_eq!(names(Some("1")), std::slice::from_ref(&second));
    // The list's own order: a worker's first device is the first it names.
    assert_eq!(names(Some("1, 0")), [second.clone(), first.clone()]);
    assert_eq!(names(Some("")), []);
    // A name that is no number (GPU-8a…, MIG-…) cannot be told from here: all of them.
    assert_eq!(names(Some("GPU-8a12")), [first, second]);
    assert_eq!(parse_cards("No devices were found", None), []);
}

#[test]
fn the_card_of_a_worker_is_its_first_device_not_the_largest() {
    let text = "0, NVIDIA GeForce RTX 3060, 12288\n1, NVIDIA GeForce RTX 4090, 24576\n";
    let name = |visible| worker_card(parse_cards(text, visible)).map(|c| c.name);
    assert_eq!(name(None).as_deref(), Some("NVIDIA GeForce RTX 3060"));
    assert_eq!(
        name(Some("1,0")).as_deref(),
        Some("NVIDIA GeForce RTX 4090")
    );
    assert_eq!(name(Some("1")).as_deref(), Some("NVIDIA GeForce RTX 4090"));
    assert_eq!(name(Some("")), None);
}

/// The stand-in `nvidia-smi`: `GRAFT_TEST_FAKE_SMI`, else `<target>/debug/examples/` (beside this test
/// binary, under `CARGO_TARGET_DIR`, or the workspace's `target`). Missing on CI is a failure; elsewhere
/// (`cargo test --lib` builds no examples) the test is skipped.
fn fake_smi() -> Option<PathBuf> {
    let name = crate::platform::exe_name("fake_nvidia_smi");
    let beside_test = std::env::current_exe()
        .ok()
        .and_then(|exe| Some(exe.parent()?.parent()?.join("examples")));
    let target_dirs = [
        std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from),
        Some(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target")),
    ];
    let found = std::env::var_os("GRAFT_TEST_FAKE_SMI")
        .map(PathBuf::from)
        .into_iter()
        .chain(beside_test.map(|d| d.join(&name)))
        .chain(
            target_dirs
                .into_iter()
                .flatten()
                .map(|t| t.join("debug").join("examples").join(&name)),
        )
        .find(|p| p.is_file());
    if found.is_none() {
        assert!(
            std::env::var_os("CI").is_none(),
            "the fake nvidia-smi is not built: cargo build -p graft-workers --example fake_nvidia_smi"
        );
        eprintln!(
            "skipped: build the fake nvidia-smi first (cargo build -p graft-workers --example fake_nvidia_smi)"
        );
    }
    found
}

fn scratch(tag: &str) -> PathBuf {
    // Beside the test program, so the stand-in is on the same volume and can be linked.
    let exe = std::env::current_exe().unwrap();
    let dir = exe.with_file_name(format!("graft-smi-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Links the stand-in to `dir/<name>` (it reads its own name). Not a copy: another test that starts a process while a
/// copy is being written holds that file open for a moment, and running it then fails with "Text file busy".
fn place(stub: &Path, dir: &Path, name: &str) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    let to = dir.join(name);
    std::fs::hard_link(stub, &to).unwrap();
    to
}

fn smi_name() -> String {
    crate::platform::exe_name("nvidia-smi")
}

/// Candidates with PATH set to `path` and the Windows folders under `base`.
fn candidates(base: &Path, path: &Path) -> Vec<PathBuf> {
    let (path, sys, pf) = (
        path.as_os_str().to_owned(),
        base.join("Windows").into_os_string(),
        base.join("PF").into_os_string(),
    );
    candidates_in(&move |name: &str| match name {
        "PATH" => Some(path.clone()),
        "SystemRoot" => Some(sys.clone()),
        "ProgramW6432" | "ProgramFiles" => Some(pf.clone()),
        _ => None::<OsString>,
    })
}

fn assert_found(c: &[PathBuf], at: &Path) {
    assert_eq!(find_smi(c), Some(at), "{c:?}");
    assert_eq!(
        driver_from(c, QUICK),
        Driver::Found {
            major: 581,
            version: "581.57".into()
        }
    );
    assert_eq!(vram_from(c, None, QUICK), Some((1024 << 20, 24576 << 20)));
}

#[test]
fn a_driver_on_path_is_found_and_read() {
    let _turn = turn();
    let Some(stub) = fake_smi() else { return };
    let base = scratch("path");
    let bin = base.join("bin");
    let at = place(&stub, &bin, &smi_name());
    assert_found(&candidates(&base, &bin), &at);
    let _ = std::fs::remove_dir_all(&base);
}

/// The Windows half of the bug: `nvidia-smi.exe` only in System32, or only in Program Files\NVSMI, with
/// neither folder on PATH, is found, run and read (driver 581 → the CUDA 13.0 build).
#[cfg(windows)]
#[test]
fn a_driver_outside_path_is_found_in_the_windows_install_folders() {
    let _turn = turn();
    let Some(stub) = fake_smi() else { return };
    for (tag, folder) in [
        ("system32", &["Windows", "System32"][..]),
        ("nvsmi", &["PF", "NVIDIA Corporation", "NVSMI"][..]),
    ] {
        let base = scratch(tag);
        let empty = base.join("empty");
        std::fs::create_dir_all(&empty).unwrap();
        let dir = folder.iter().fold(base.clone(), |d, part| d.join(part));
        let at = place(&stub, &dir, &smi_name());
        assert_found(&candidates(&base, &empty), &at);
        let _ = std::fs::remove_dir_all(&base);
    }
}

#[test]
fn a_hung_nvidia_smi_is_given_up_on() {
    let _turn = turn();
    let Some(stub) = fake_smi() else { return };
    let base = scratch("hang");
    let at = place(&stub, &base, &crate::platform::exe_name("nvidia-smi-hang"));
    let started = Instant::now();
    let err = run_at(&at, &["--query-gpu=driver_version"], Duration::from_secs(1)).unwrap_err();
    assert!(err.contains("did not answer within 1 s"), "{err}");
    assert!(
        started.elapsed() < Duration::from_secs(8),
        "{:?}",
        started.elapsed()
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn candidates_include_the_windows_install_folders() {
    let c = smi_candidates();
    assert!(!c.is_empty());
    if cfg!(windows) {
        let all: Vec<String> = c
            .iter()
            .map(|p| p.to_string_lossy().to_ascii_lowercase())
            .collect();
        assert!(
            all.iter().any(|p| p.ends_with(r"system32\nvidia-smi.exe")),
            "{all:?}"
        );
        assert!(
            all.iter().any(|p| p.ends_with(r"nvsmi\nvidia-smi.exe")),
            "{all:?}"
        );
    }
}

/// CI runners have no NVIDIA driver (`GRAFT_TEST_EXPECT_NO_GPU=1` there): the reason must be "not found".
#[test]
fn no_driver_gives_the_not_found_reason() {
    if std::env::var_os("GRAFT_TEST_EXPECT_NO_GPU").is_none() {
        return;
    }
    match driver() {
        Driver::Missing(why) => assert!(why.contains("nvidia-smi was not found"), "{why}"),
        found => panic!("expected no NVIDIA driver on this machine, got {found:?}"),
    }
}

#[test]
fn host_ram_is_known() {
    let (used, total) = ram().expect("RAM");
    assert!(total > 0 && used <= total);
}

#[test]
fn a_card_as_it_is_now_leaves_out_what_the_driver_does_not_tell() {
    let all = parse_card_now("1024, 24576, 37, 54, NVIDIA RTX A2000, Laptop\r\n").unwrap();
    assert_eq!(all.name.as_deref(), Some("NVIDIA RTX A2000, Laptop"));
    assert_eq!((all.used, all.total), (1024 << 20, 24576 << 20));
    assert_eq!((all.busy, all.celsius), (Some(37), Some(54)));
    let few = parse_card_now("0, 8192, [N/A], [Not Supported], [N/A]\n").unwrap();
    assert_eq!((few.name, few.busy, few.celsius), (None, None, None));
    assert_eq!(parse_card_now("[N/A], [N/A], 3, 40, Card"), None);
    assert_eq!(parse_card_now("No devices were found"), None);
}

#[test]
fn the_card_of_a_worker_is_asked_as_it_is_now() {
    let _turn = turn();
    let Some(stub) = fake_smi() else { return };
    let base = scratch("now");
    let bin = base.join("bin");
    place(&stub, &bin, &smi_name());
    let found = candidates(&base, &bin);
    let card = card_now_from(&found, None, QUICK).unwrap();
    assert_eq!(card.name.as_deref(), Some("NVIDIA GeForce RTX 4090"));
    assert_eq!((card.used >> 20, card.total >> 20), (1024, 24576));
    assert_eq!((card.busy, card.celsius), (Some(37), Some(54)));
    assert_eq!(card_now_from(&found, Some("1,0"), QUICK), Some(card));
    assert_eq!(card_now_from(&found, Some(""), QUICK), None);
    let _ = std::fs::remove_dir_all(&base);
}
