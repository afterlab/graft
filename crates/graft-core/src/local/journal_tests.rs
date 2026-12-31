use super::*;

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("graft-journal-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Dir(dir)
    }

    fn open(&self) -> Journal {
        Journal::open(self.0.clone())
    }

    fn files(&self) -> usize {
        let all = std::fs::read_dir(&self.0).unwrap().flatten();
        all.filter(|e| e.path().extension().is_some_and(|e| e == "json"))
            .count()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn id(n: u32) -> JobId {
    JobId(format!("j{n}"))
}

fn queue(j: &Journal, from: u32, count: u32) {
    let runs: Vec<NewRun> = (0..count)
        .map(|n| NewRun {
            job: id(from + n),
            request: format!("r{from}"),
            place: RunPlace {
                title: "Portrait".into(),
                path: None,
                graph: "g".into(),
            },
            batch: (count > 1).then(|| JobBatch {
                first: id(from),
                index: n + 1,
                total: count,
            }),
            seeds: Seeds::new(),
        })
        .collect();
    j.queued(&runs, &[(format!("r{from}"), b"{}".to_vec())])
        .unwrap();
}

fn held(j: &Journal) -> Vec<JobId> {
    j.all_held().into_iter().map(|r| r.job).collect()
}

#[test]
fn what_had_not_ended_is_held_at_the_next_start() {
    let dir = Dir::new("next");
    let j = dir.open();
    queue(&j, 1, 5);
    queue(&j, 9, 1);
    assert!(held(&j).is_empty(), "they run");
    j.seeds(&id(2), [("n".to_owned(), 7)].into());
    j.ended(&id(1), true, true);
    j.ended(&id(9), true, false);
    assert_eq!(dir.files(), 1, "no run needs the other request any more");
    j.hold(&[id(3), id(4)]);
    // The jobs of held runs end as cancelled; one that is cancelled for good is over.
    j.ended(&id(3), false, false);
    j.ended(&id(5), false, false);
    assert_eq!(held(&j), [id(3), id(4)]);
    drop(j);

    let j = dir.open();
    assert_eq!(held(&j), [id(2), id(3), id(4)]);
    assert_eq!(j.held(&id(2)).unwrap().seeds["n"], 7);
    let run = &j.all_held()[1];
    assert_eq!(run.batch.as_ref().unwrap().index, 3);
    assert_eq!(
        (run.place.title.as_str(), run.batch.as_ref().unwrap().total),
        ("Portrait", 5)
    );
    j.back(&[(id(2), id(12))]);
    assert_eq!(held(&j), [id(3), id(4)]);
    j.let_go(&[id(4)]);
    drop(j);
    let j = dir.open();
    assert_eq!(held(&j), [id(3), id(12)]);
    j.let_go(&[id(3), id(12)]);
    assert_eq!((dir.files(), held(&j).len()), (0, 0));
}

/// Cut off after any byte, the file gives a state the session was in: no run twice, and none missing that had not ended.
#[test]
fn a_crash_after_any_byte_loses_and_doubles_no_run() {
    let dir = Dir::new("cut");
    let j = dir.open();
    queue(&j, 1, 3);
    j.ended(&id(1), true, true);
    j.hold(&[id(2), id(3)]);
    j.back(&[(id(2), id(12)), (id(3), id(13))]);
    j.ended(&id(12), true, true);
    drop(j);
    let path = dir.0.join("runs.jsonl");
    let whole = std::fs::read(&path).unwrap();
    let states: [&[JobId]; 5] = [
        &[],
        &[id(1), id(2), id(3)],
        &[id(2), id(3)],
        &[id(12), id(13)],
        &[id(13)],
    ];
    let mut seen = 0;
    for cut in 0..=whole.len() {
        std::fs::write(&path, &whole[..cut]).unwrap();
        let j = dir.open();
        let now = held(&j);
        let at = states
            .iter()
            .position(|s| *s == now)
            .unwrap_or_else(|| panic!("{cut}: {now:?}"));
        assert!(at >= seen, "{cut}: it goes back to {now:?}");
        seen = at;
    }
    assert_eq!(seen, 4);
}

#[test]
fn a_run_that_graft_itself_stops_has_not_ended() {
    let dir = Dir::new("close");
    let j = dir.open();
    queue(&j, 1, 3);
    j.close();
    // The worker is stopped under the first, the second made it, the third is cancelled.
    j.ended(&id(1), true, false);
    j.ended(&id(2), true, true);
    j.ended(&id(3), false, false);
    drop(j);
    assert_eq!(held(&dir.open()), [id(1), id(3)]);
}

/// The disk was full for a while: the file is whole again with the next line.
#[test]
fn what_could_not_be_written_is_written_later() {
    let dir = Dir::new("full");
    let j = dir.open();
    queue(&j, 1, 2);
    {
        // A file that takes no more.
        let mut state = lock(&j.state);
        state.file = Some(File::open(dir.0.join("runs.jsonl")).unwrap());
    }
    j.ended(&id(1), true, true);
    assert!(lock(&j.state).behind);
    j.hold(&[id(2)]);
    assert!(!lock(&j.state).behind);
    drop(j);
    assert_eq!(held(&dir.open()), [id(2)]);
}

#[test]
fn a_second_graft_on_the_same_folder_keeps_out() {
    let dir = Dir::new("two");
    let j = dir.open();
    queue(&j, 1, 2);
    let other = dir.open();
    assert!(other.dir().is_none() && other.all_held().is_empty());
    queue(&other, 5, 1);
    drop((j, other));
    assert_eq!(held(&dir.open()), [id(1), id(2)]);
}
