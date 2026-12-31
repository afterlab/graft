use super::*;

fn file(name: &str, sha: &str, bytes: u64) -> InstalledFile {
    InstalledFile {
        path: Path::new("/models").join(name),
        name: name.into(),
        bytes,
        sha256: Some(Sha256::new(sha.repeat(64))),
        ..InstalledFile::default()
    }
}

fn model(title: &str, own: &[usize], parts: &[usize]) -> InstalledModel {
    InstalledModel {
        title: title.into(),
        own: own.to_vec(),
        parts: parts.to_vec(),
        ..InstalledModel::default()
    }
}

fn set(all: &[usize]) -> BTreeSet<usize> {
    all.iter().copied().collect()
}

/// Two models with one text encoder, and a file of the person's own.
fn shelf() -> InstalledModels {
    InstalledModels {
        models: vec![model("a", &[0], &[2]), model("b", &[1], &[2])],
        files: vec![
            file("a", "a", 10),
            file("b", "b", 20),
            file("shared", "c", 5),
            file("own", "d", 1),
        ],
        since_ms: 1_000,
        ..InstalledModels::default()
    }
}

#[test]
fn a_part_goes_only_with_the_last_model_that_needs_it() {
    let mut all = shelf();
    assert_eq!(all.loose(), [3]);
    assert_eq!((all.shared(0), all.shared(1)), (1, 1));
    assert_eq!(all.going(&set(&[0]), &set(&[])), [0]);
    assert_eq!(all.going(&set(&[0, 1]), &set(&[3])), [0, 1, 2, 3]);
    // Chosen itself, it goes.
    assert_eq!(all.going(&set(&[]), &set(&[2])), [2]);
    all.files[1].kept = Some(Kept::ReadOnly);
    assert_eq!(all.going(&set(&[0, 1]), &set(&[])), [0, 2]);
}

#[test]
fn nothing_is_called_unused_before_graft_can_know() {
    let mut all = shelf();
    assert!(!all.unused_since(&[0], 999), "the record is younger");
    assert!(all.unused_since(&[0], 2_000));
    all.files[0].last_used_ms = Some(3_000);
    assert!(!all.unused_since(&[0], 2_000) && all.unused_since(&[0], 4_000));
    assert!(!all.unused_since(&[0, 1], 2_000), "one of them was");
}

#[test]
fn copies_have_one_content_and_two_places_on_the_disk() {
    let files = [
        file("z", "a", 10),
        file("name", "b", 10),
        file("sub/name", "c", 10),
        file("y", "a", 10),
        file("link-to-y", "a", 10),
        file("big", "e", 90),
        file("big-too", "e", 90),
    ];
    let one = |p: &Path| {
        let name = p.file_name()?.to_str()?.trim_start_matches("link-to-");
        Some((0, name.bytes().map(u64::from).sum()))
    };
    let same = same_files(&files, one);
    let groups: Vec<_> = same.iter().map(|g| (g.files.clone(), g.wasted())).collect();
    assert_eq!(groups.len(), 2, "a name alone is no copy");
    assert_eq!(groups[0], (vec![5, 6], 90));
    assert_eq!(groups[1].0.len(), 2, "a link is no copy");
    assert_eq!(groups[1].1, 10);
}
